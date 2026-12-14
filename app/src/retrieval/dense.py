"""Local BGE-M3 Dense Encoder and exact FAISS ``IndexFlatIP`` Retriever.

Implements ``docs/RAG_DESIGN.md §3.2`` and ``docs/MODEL_PARAMETER_BUDGET.md §2–§3``:
- Strictly enforces ``local_files_only=True`` (zero HuggingFace Hub calls, ``CON-004``).
- Loads only the Dense backbone of ``BAAI/bge-m3`` (``~0.568B`` already budgeted in Stack B;
  does not load auxiliary ``colbert_linear`` or ``sparse_linear`` heads).
- Applies ``L2`` normalization (``||v||_2 == 1.0 ± 1e-5``) in contiguous ``float32`` so
  FAISS ``IndexFlatIP`` computes exact 100% cosine similarity.
- Supports CUDA FP16 and CPU fallback with automatic ``OutOfMemoryError`` batch halving
  and graceful CPU degradation (``NFR-005``, ``RSK-010``).
- Exposes a clean ``TextEncoder`` Protocol for deterministic offline testing without GPU.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import faiss
import numpy as np

from src.contracts.models import RetrievedDocument
from src.ingestion.chunker import ChildChunk

if TYPE_CHECKING:
    from src.config.loader import AppConfig
    from src.ingestion.docstore import SQLiteDocStore

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_DIM = 1024
FAISS_MAP_FORMAT_VERSION = "1.0.0"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_oom_error(exc: BaseException) -> bool:
    """Detect CUDA or host out-of-memory exceptions without requiring torch at import time."""
    if isinstance(exc, MemoryError):
        return True
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def normalize_l2(vectors: np.ndarray) -> np.ndarray:
    """Return contiguous ``np.float32`` L2-normalized vectors (preserving zero rows safely)."""
    arr = np.ascontiguousarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr

    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            return np.ascontiguousarray(arr / norm, dtype=np.float32)
        return arr

    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D embedding array, got shape {arr.shape}")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return np.ascontiguousarray(arr / safe_norms, dtype=np.float32)


@runtime_checkable
class TextEncoder(Protocol):
    """Dependency-injectable dense text encoder contract returning L2-normalized float32."""

    @property
    def embedding_dim(self) -> int:
        """Dimensionality of output embeddings (e.g., 1024 for ``BAAI/bge-m3``)."""
        ...

    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        """Encode ``texts`` into a contiguous ``(N, dim)`` float32 L2-normalized array."""
        ...


class BGEM3LocalEncoder:
    """Offline local Dense encoder for ``BAAI/bge-m3`` (Dense CLS backbone only).

    Verifies that ``model_path`` exists locally before loading and passes
    ``local_files_only=True`` to all ``transformers`` loaders so no external
    network requests are ever made.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        use_fp16: bool = False,
        max_length: int = 512,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        lazy_load: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self._validate_local_model_dir(self.model_path)

        self.device = device
        self.use_fp16 = bool(use_fp16) and device.startswith("cuda")
        self.max_length = int(max_length)
        self._embedding_dim = int(embedding_dim)
        self._tokenizer: Any = None
        self._model: Any = None
        self._lock = Lock()
        self.oom_fallbacks: int = 0

        if not lazy_load:
            self._ensure_loaded()

    @staticmethod
    def _validate_local_model_dir(model_path: Path) -> None:
        if not model_path.exists() or not model_path.is_dir():
            raise FileNotFoundError(
                f"Local BGE-M3 model directory not found: {model_path}. "
                "Offline policy (CON-004) forbids downloading from HuggingFace Hub."
            )
        config_file = model_path / "config.json"
        if not config_file.is_file():
            raise FileNotFoundError(
                f"Local BGE-M3 directory {model_path} is missing required config.json"
            )

    @property
    def embedding_dim(self) -> int:
        """Output dense embedding dimensionality (1024 for BGE-M3)."""
        return self._embedding_dim

    @classmethod
    def from_app_config(
        cls,
        config: AppConfig,
        *,
        model_path: str | Path | None = None,
        lazy_load: bool = True,
    ) -> BGEM3LocalEncoder:
        """Build a local dense encoder configured from the active hardware profile."""
        hw = config.hardware_profile
        if model_path is not None:
            resolved_path = Path(model_path)
        else:
            models_root = Path(config.paths.models_dir)
            vn_dir = models_root / "Vietnamese_Embedding"
            bge_dir = models_root / "bge-m3"
            if "vietnamese" in config.retrieval.dense_model_id.lower() and vn_dir.is_dir():
                resolved_path = vn_dir
            elif vn_dir.is_dir() and not bge_dir.is_dir():
                resolved_path = vn_dir
            else:
                resolved_path = bge_dir
        device = hw.embedding_device
        use_fp16 = hw.embedding_dtype == "fp16" and device == "cuda"
        return cls(
            model_path=resolved_path,
            device=device,
            use_fp16=use_fp16,
            max_length=config.retrieval.dense_max_length,
            lazy_load=lazy_load,
        )

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        # Enforce offline environment flags defensively before importing transformers
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        import torch
        from transformers import AutoModel, AutoTokenizer

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning(
                "CUDA requested for BGEM3LocalEncoder (%s) but no CUDA device is available; "
                "falling back to CPU fp32.",
                self.device,
            )
            self.device = "cpu"
            self.use_fp16 = False

        tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path),
            local_files_only=True,
        )
        while True:
            fp16 = self.use_fp16 and self.device.startswith("cuda")
            dtype = torch.float16 if fp16 else torch.float32
            try:
                model = AutoModel.from_pretrained(
                    str(self.model_path), local_files_only=True, torch_dtype=dtype,
                )
                model.to(self.device)
                model.eval()
            except Exception as exc:  # noqa: BLE001
                if not self.device.startswith("cuda") or not _is_oom_error(exc):
                    raise
            else:
                break

            # Release the partially moved model before clearing CUDA's cache and
            # loading fresh FP32 weights. Leave the encoder uninitialized on failure.
            model = None
            self._move_to_cpu_fallback()

        self._model = model
        self._tokenizer = tokenizer
        logger.info(
            "BGE-M3 encoder ready on %s (dtype=%s).",
            getattr(self._model, "device", self.device),
            getattr(self._model, "dtype", dtype),
        )
        hidden_size = getattr(self._model.config, "hidden_size", None)
        if isinstance(hidden_size, int) and hidden_size > 0:
            self._embedding_dim = hidden_size

    def _move_to_cpu_fallback(self) -> None:
        """Degrade gracefully from CUDA to CPU fp32 after GPU OOM (RSK-010)."""
        self.oom_fallbacks += 1
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

        if self._model is not None:
            try:
                self._model.to("cpu")
                self._model.float()
            except Exception:  # noqa: BLE001
                pass

        logger.warning(
            "BGEM3LocalEncoder encountered OOM on %s; degraded gracefully to CPU fp32.",
            self.device,
        )
        self.device = "cpu"
        self.use_fp16 = False

    def _encode_batch(self, batch_texts: Sequence[str]) -> np.ndarray:
        """Encode one batch of texts into raw CLS embeddings (float32)."""
        self._ensure_loaded()
        import torch

        encoded = self._tokenizer(
            list(batch_texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.inference_mode():
            outputs = self._model(**encoded)
            cls_embeddings = outputs.last_hidden_state[:, 0]
            cls_embeddings = torch.nn.functional.normalize(cls_embeddings, p=2, dim=-1)
            return np.ascontiguousarray(
                cls_embeddings.detach().to("cpu", dtype=torch.float32).numpy(),
                dtype=np.float32,
            )

    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings (length-sorted, OOM-guarded)."""
        # Include model initialization and device changes in the same critical section.
        with self._lock:
            return self._encode(texts, batch_size)

    def _encode(self, texts: Sequence[str], batch_size: int) -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self._embedding_dim), dtype=np.float32)

        # Sort by character length before batching to minimize padding waste (O(L^2) attention)
        # and prevent long atomic-table chunks from causing OOM on nearby short chunks.
        order = sorted(range(len(text_list)), key=lambda i: len(text_list[i]))
        sorted_texts = [text_list[i] for i in order]

        current_batch_size = max(1, int(batch_size))
        outputs: list[np.ndarray] = []
        cursor = 0

        while cursor < len(sorted_texts):
            batch = sorted_texts[cursor : cursor + current_batch_size]
            try:
                batch_vecs = self._encode_batch(batch)
            except Exception as exc:  # noqa: BLE001
                if not _is_oom_error(exc):
                    raise
                if current_batch_size > 1:
                    next_batch_size = max(1, current_batch_size // 2)
                    logger.warning(
                        "BGEM3LocalEncoder OOM at batch_size=%d on %s; retrying with batch_size=%d",
                        current_batch_size,
                        self.device,
                        next_batch_size,
                    )
                    current_batch_size = next_batch_size
                    try:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:  # noqa: BLE001
                        pass
                    continue
                if self.device != "cpu":
                    self._move_to_cpu_fallback()
                    continue
                raise

            outputs.append(normalize_l2(batch_vecs))
            cursor += len(batch)

        stacked_sorted = np.vstack(outputs)
        restored = np.empty_like(stacked_sorted)
        for sorted_pos, orig_idx in enumerate(order):
            restored[orig_idx] = stacked_sorted[sorted_pos]
        return normalize_l2(restored)

    def encode_normalized(self, text: str) -> np.ndarray:
        """Encode a single text into a 1D L2-normalized ``np.float32`` vector."""
        return self.encode([text], batch_size=1)[0]


def _coerce_doc(item: RetrievedDocument | ChildChunk | dict[str, Any]) -> RetrievedDocument:
    if isinstance(item, RetrievedDocument):
        return item.model_copy(deep=True)
    if isinstance(item, ChildChunk):
        meta = item.metadata.model_dump()
        meta.setdefault("token_count", item.token_count)
        meta.setdefault("global_order", item.global_order)
        meta.setdefault("child_order", item.child_order)
        return RetrievedDocument(
            chunk_id=item.chunk_id,
            parent_id=item.parent_id,
            doc_id=item.doc_id,
            source_title=item.source_title,
            section_path=item.section_path,
            page_start=item.page_start,
            page_end=item.page_end,
            text=item.text,
            metadata=meta,
        )
    if isinstance(item, dict):
        return RetrievedDocument.model_validate(item)
    raise TypeError(f"Unsupported chunk type for FAISS indexing: {type(item).__name__}")


class FAISSDenseRetriever:
    """Exact cosine-similarity dense retriever backed by FAISS ``IndexFlatIP``."""

    def __init__(
        self,
        *,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        encoder: TextEncoder | None = None,
        docstore: SQLiteDocStore | None = None,
        query_cache_size: int = 256,
    ) -> None:
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be > 0, got {embedding_dim}")
        self.embedding_dim = int(embedding_dim)
        self.encoder = encoder
        self.docstore = docstore
        self.query_cache_size = max(0, int(query_cache_size))

        self._index: faiss.Index = faiss.IndexFlatIP(self.embedding_dim)
        self._id_map: list[str] = []
        self._docs_by_id: dict[str, RetrievedDocument] = {}

        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_lock = Lock()
        self._cache_hits = 0
        self._cache_misses = 0

    @property
    def num_documents(self) -> int:
        """Number of indexed vectors currently stored in ``IndexFlatIP``."""
        return int(self._index.ntotal)

    @property
    def id_map(self) -> list[str]:
        """Ordered mapping from FAISS row ID (0..N-1) to ``chunk_id``."""
        return list(self._id_map)

    def cache_info(self) -> dict[str, int]:
        """Return LRU query-embedding cache statistics."""
        with self._cache_lock:
            return {
                "hits": self._cache_hits,
                "misses": self._cache_misses,
                "size": len(self._query_cache),
                "maxsize": self.query_cache_size,
            }

    def clear_cache(self) -> None:
        """Clear the query-embedding LRU cache."""
        with self._cache_lock:
            self._query_cache.clear()
            self._cache_hits = 0
            self._cache_misses = 0

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a query string into a 1D L2-normalized float32 vector with LRU caching."""
        with self._cache_lock:
            return self._encode_query(query)

    def _encode_query(self, query: str) -> np.ndarray:
        if self.query_cache_size > 0 and query in self._query_cache:
            self._cache_hits += 1
            self._query_cache.move_to_end(query)
            return self._query_cache[query]

        if self.encoder is None:
            raise RuntimeError(
                "FAISSDenseRetriever requires an attached TextEncoder to encode string queries"
            )

        self._cache_misses += 1
        vec = normalize_l2(self.encoder.encode([query], batch_size=1)[0])
        if vec.shape != (self.embedding_dim,):
            raise ValueError(
                f"Encoded query shape {vec.shape} does not match index dim ({self.embedding_dim},)"
            )

        if self.query_cache_size > 0:
            self._query_cache[query] = vec
            if len(self._query_cache) > self.query_cache_size:
                self._query_cache.popitem(last=False)
        return vec

    def build(
        self,
        chunks: Sequence[RetrievedDocument | ChildChunk | dict[str, Any]],
        *,
        encoder: TextEncoder | None = None,
        vectors: np.ndarray | None = None,
        batch_size: int = 16,
    ) -> FAISSDenseRetriever:
        """Build an exact FAISS ``IndexFlatIP`` from chunks and normalized embeddings."""
        docs = [_coerce_doc(chunk) for chunk in chunks]
        active_encoder = encoder or self.encoder

        if vectors is None:
            if not docs:
                self._index = faiss.IndexFlatIP(self.embedding_dim)
                self._id_map = []
                self._docs_by_id = {}
                return self
            if active_encoder is None:
                raise ValueError("build() requires either an encoder or precomputed vectors")
            raw_vectors = active_encoder.encode([d.text for d in docs], batch_size=batch_size)
        else:
            raw_vectors = np.asarray(vectors, dtype=np.float32)

        if raw_vectors.ndim != 2 or raw_vectors.shape[0] != len(docs):
            raise ValueError(
                f"Expected vectors of shape ({len(docs)}, dim), got {raw_vectors.shape}"
            )

        dim = int(raw_vectors.shape[1])
        self.embedding_dim = dim
        norm_vectors = normalize_l2(raw_vectors)

        index = faiss.IndexFlatIP(dim)
        if norm_vectors.shape[0] > 0:
            index.add(norm_vectors)

        self._index = index
        self._id_map = [doc.chunk_id for doc in docs]
        self._docs_by_id = {doc.chunk_id: doc for doc in docs}
        if encoder is not None:
            self.encoder = encoder
        self.clear_cache()
        return self

    def search(
        self,
        query: str | np.ndarray,
        *,
        top_k: int = 30,
        docstore: SQLiteDocStore | None = None,
    ) -> list[RetrievedDocument]:
        """Retrieve top-k chunks by exact cosine similarity via ``IndexFlatIP``."""
        if top_k <= 0 or self._index.ntotal == 0:
            return []

        if isinstance(query, str):
            if not query.strip():
                return []
            q_vec = self.encode_query(query)
        else:
            q_arr = np.asarray(query, dtype=np.float32)
            if q_arr.ndim == 2 and q_arr.shape[0] == 1:
                q_arr = q_arr[0]
            if q_arr.ndim != 1 or q_arr.shape[0] != self.embedding_dim:
                raise ValueError(
                    f"Expected query vector of shape ({self.embedding_dim},), got {q_arr.shape}"
                )
            q_vec = normalize_l2(q_arr)

        query_matrix = np.ascontiguousarray(q_vec.reshape(1, self.embedding_dim), dtype=np.float32)
        k = min(int(top_k), int(self._index.ntotal))
        scores, indices = self._index.search(query_matrix, k)

        active_docstore = docstore or self.docstore
        scored_hits: list[tuple[float, str, RetrievedDocument]] = []

        for score, faiss_id in zip(scores[0].tolist(), indices[0].tolist(), strict=True):
            if faiss_id < 0 or faiss_id >= len(self._id_map):
                continue
            chunk_id = self._id_map[faiss_id]
            doc: RetrievedDocument | None = None
            if active_docstore is not None:
                doc = active_docstore.get_child(chunk_id)
            if doc is None:
                doc = self._docs_by_id.get(chunk_id)
            if doc is None:
                continue
            scored_hits.append(
                (
                    float(score),
                    chunk_id,
                    doc.model_copy(update={"dense_score": float(score)}, deep=True),
                )
            )

        # Deterministic sort: score descending, chunk_id ascending on ties
        scored_hits.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored_hits]

    def save(
        self,
        index_dir: str | Path,
        *,
        index_filename: str = "faiss.index",
        id_map_filename: str = "faiss_id_map.json",
        include_documents: bool = True,
    ) -> dict[str, Path]:
        """Persist ``faiss.index`` and ``faiss_id_map.json`` safely (Unicode-path safe)."""
        target_dir = Path(index_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        index_path = target_dir / index_filename
        id_map_path = target_dir / id_map_filename

        raw_index_bytes = faiss.serialize_index(self._index).tobytes()
        index_path.write_bytes(raw_index_bytes)
        index_sha256 = _sha256_bytes(raw_index_bytes)

        payload: dict[str, Any] = {
            "format_version": FAISS_MAP_FORMAT_VERSION,
            "index_type": "IndexFlatIP",
            "embedding_dim": self.embedding_dim,
            "ntotal": int(self._index.ntotal),
            "faiss_index_file": index_filename,
            "faiss_index_sha256": index_sha256,
            "id_map": self._id_map,
        }
        if include_documents:
            payload["documents"] = [
                self._docs_by_id[cid].model_dump(mode="json")
                for cid in self._id_map
                if cid in self._docs_by_id
            ]

        id_map_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return {"faiss_index": index_path, "faiss_id_map": id_map_path}

    @classmethod
    def load(
        cls,
        index_dir: str | Path,
        *,
        encoder: TextEncoder | None = None,
        docstore: SQLiteDocStore | None = None,
        index_filename: str = "faiss.index",
        id_map_filename: str = "faiss_id_map.json",
        verify_sha256: bool = True,
        query_cache_size: int = 256,
    ) -> FAISSDenseRetriever:
        """Load a frozen FAISS ``IndexFlatIP`` and verify its integrity offline."""
        source_dir = Path(index_dir)
        index_path = source_dir / index_filename
        id_map_path = source_dir / id_map_filename

        if not index_path.is_file():
            raise FileNotFoundError(f"FAISS index file not found: {index_path}")
        if not id_map_path.is_file():
            raise FileNotFoundError(f"FAISS ID map file not found: {id_map_path}")

        meta = json.loads(id_map_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("index_type") != "IndexFlatIP":
            raise ValueError(f"Invalid FAISS ID map metadata in {id_map_path}")

        raw_bytes = index_path.read_bytes()
        expected_sha = meta.get("faiss_index_sha256")
        if verify_sha256 and isinstance(expected_sha, str):
            actual_sha = _sha256_bytes(raw_bytes)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"FAISS index SHA-256 mismatch for {index_path}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )

        index = faiss.deserialize_index(np.frombuffer(raw_bytes, dtype=np.uint8))
        id_map = [str(cid) for cid in meta.get("id_map", [])]
        if int(index.ntotal) != len(id_map):
            raise ValueError(
                f"FAISS index ntotal ({index.ntotal}) != id_map length ({len(id_map)})"
            )

        retriever = cls(
            embedding_dim=int(index.d),
            encoder=encoder,
            docstore=docstore,
            query_cache_size=query_cache_size,
        )
        retriever._index = index
        retriever._id_map = id_map

        docs_raw = meta.get("documents", [])
        if isinstance(docs_raw, list):
            retriever._docs_by_id = {
                doc.chunk_id: doc
                for doc in (RetrievedDocument.model_validate(item) for item in docs_raw)
            }
        return retriever
