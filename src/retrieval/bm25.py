"""Okapi BM25 Sparse Retrieval Engine backed by ``rank_bm25.BM25Okapi``.

Implements ``docs/RAG_DESIGN.md §3.2`` (0 neural parameters, 100% offline):
- Wraps ``rank_bm25.BM25Okapi`` with the exact Robertson-Zaragoza positive IDF formula
  ``ln((N - n(t) + 0.5) / (n(t) + 0.5) + 1)`` from ``RAG_DESIGN.md §3.2`` and a sparse
  vectorized postings accelerator achieving ``< 10 ms`` latency on 10,000 chunks CPU.
- Safe frozen persistence via gzipped JSON (no untrusted ``pickle``) with SHA-256
  integrity verification on load.
- Returns validated ``RetrievedDocument`` objects populated with ``sparse_score``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from src.contracts.models import RetrievedDocument
from src.ingestion.chunker import ChildChunk
from src.retrieval.tech_tokenizer import TechnicalTokenizer, normalize_token_sequence

BM25_INDEX_FORMAT_VERSION = "1.0.0"
GZIP_MAGIC = b"\x1f\x8b"


class _PositiveIDFBm25Okapi(BM25Okapi):
    """``rank_bm25.BM25Okapi`` subclass using exact ``RAG_DESIGN.md §3.2`` IDF + postings."""

    def __init__(
        self,
        corpus: list[list[str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._length_norms: np.ndarray = np.zeros(0, dtype=np.float64)
        super().__init__(corpus=corpus, k1=k1, b=b)
        self._build_fast_postings()

    def _calc_idf(self, nd: dict[str, int]) -> None:
        """Compute strictly positive Robertson-Zaragoza IDF: ln((N - n + 0.5)/(n + 0.5) + 1)."""
        self.idf = {}
        if not nd or self.corpus_size == 0:
            self.average_idf = 0.0
            return
        idf_sum = 0.0
        for word, freq in nd.items():
            idf = math.log(((self.corpus_size - freq + 0.5) / (freq + 0.5)) + 1.0)
            self.idf[word] = idf
            idf_sum += idf
        self.average_idf = idf_sum / len(self.idf)

    def _build_fast_postings(self) -> None:
        """Build inverted postings & length norms for <10ms search over 10k+ chunks."""
        if self.corpus_size == 0:
            self._postings = {}
            self._length_norms = np.zeros(0, dtype=np.float64)
            return

        doc_lens = np.asarray(self.doc_len, dtype=np.float64)
        avgdl = self.avgdl if self.avgdl > 0.0 else 1.0
        self._length_norms = self.k1 * (1.0 - self.b + self.b * (doc_lens / avgdl))

        raw_indices: dict[str, list[int]] = {}
        raw_freqs: dict[str, list[int]] = {}
        for doc_idx, freq_map in enumerate(self.doc_freqs):
            for term, freq in freq_map.items():
                raw_indices.setdefault(term, []).append(doc_idx)
                raw_freqs.setdefault(term, []).append(freq)

        self._postings = {
            term: (
                np.asarray(idxs, dtype=np.int32),
                np.asarray(raw_freqs[term], dtype=np.float64),
            )
            for term, idxs in raw_indices.items()
        }

    def get_scores(self, query: Sequence[str]) -> np.ndarray:
        """Compute exact Okapi BM25 scores over the corpus in sparse vectorized form."""
        scores = np.zeros(self.corpus_size, dtype=np.float64)
        if self.corpus_size == 0 or not query:
            return scores

        k1_plus_1 = self.k1 + 1.0
        term_counts = Counter(query)
        for term, q_mult in term_counts.items():
            posting = self._postings.get(term)
            if posting is None:
                continue
            idf = self.idf.get(term, 0.0)
            if idf <= 0.0:
                continue
            doc_idxs, tf = posting
            denom = tf + self._length_norms[doc_idxs]
            scores[doc_idxs] += (q_mult * idf) * ((tf * k1_plus_1) / denom)
        return scores


def _coerce_to_retrieved_document(
    item: RetrievedDocument | ChildChunk | dict[str, Any],
) -> RetrievedDocument:
    """Normalize a ``RetrievedDocument``, ``ChildChunk``, or mapping to ``RetrievedDocument``."""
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
    raise TypeError(f"Unsupported chunk type for BM25 indexing: {type(item).__name__}")


def _compute_payload_sha256(
    documents: Sequence[dict[str, Any]],
    tokenized_corpus: Sequence[Sequence[str]],
) -> str:
    canonical = json.dumps(
        {"documents": documents, "tokenized_corpus": tokenized_corpus},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class BM25Retriever:
    """Offline Okapi BM25 Sparse Retrieval Engine with Technical Hybrid Tokenization."""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: TechnicalTokenizer | None = None,
        expand_query_synonyms: bool = True,
    ) -> None:
        if k1 < 0.0:
            raise ValueError(f"k1 must be >= 0.0, got {k1}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must be in [0.0, 1.0], got {b}")

        self.k1 = float(k1)
        self.b = float(b)
        self.tokenizer = tokenizer or TechnicalTokenizer()
        self.expand_query_synonyms = expand_query_synonyms

        self._documents: list[RetrievedDocument] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: _PositiveIDFBm25Okapi | None = None

    @property
    def num_documents(self) -> int:
        """Number of indexed chunks currently held in memory."""
        return len(self._documents)

    @property
    def chunk_ids(self) -> list[str]:
        """Ordered list of indexed ``chunk_id`` values."""
        return [doc.chunk_id for doc in self._documents]

    def build(
        self,
        chunks: Sequence[RetrievedDocument | ChildChunk | dict[str, Any]],
    ) -> BM25Retriever:
        """Build an in-memory Okapi BM25 index from child chunks."""
        docs = [_coerce_to_retrieved_document(chunk) for chunk in chunks]
        tokenized = [self.tokenizer.tokenize_document(doc.text) for doc in docs]

        self._documents = docs
        self._tokenized_corpus = tokenized
        self._bm25 = (
            _PositiveIDFBm25Okapi(corpus=tokenized, k1=self.k1, b=self.b)
            if docs
            else None
        )
        return self

    def search(
        self,
        query: str | Sequence[str],
        *,
        top_k: int = 30,
        expand_synonyms: bool | None = None,
    ) -> list[RetrievedDocument]:
        """Rank indexed chunks for a text query or pre-tokenized query sequence."""
        if top_k <= 0 or self._bm25 is None or not self._documents:
            return []

        if isinstance(query, str):
            use_expand = (
                self.expand_query_synonyms
                if expand_synonyms is None
                else expand_synonyms
            )
            query_tokens = self.tokenizer.tokenize_query(query, expand_synonyms=use_expand)
        else:
            query_tokens = normalize_token_sequence(query)

        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        positive_indices = np.flatnonzero(scores > 0.0)
        if positive_indices.size == 0:
            return []

        if positive_indices.size > top_k:
            # Deterministic O(N) top-k selection including all ties at the cutoff
            pos_scores = scores[positive_indices]
            cutoff = float(np.partition(pos_scores, -top_k)[-top_k])
            candidate_indices = positive_indices[pos_scores >= cutoff]
        else:
            candidate_indices = positive_indices

        ranked_indices = sorted(
            (int(idx) for idx in candidate_indices),
            key=lambda idx: (-float(scores[idx]), self._documents[idx].chunk_id),
        )[:top_k]

        results: list[RetrievedDocument] = []
        for idx in ranked_indices:
            doc = self._documents[idx]
            results.append(
                doc.model_copy(
                    update={"sparse_score": float(scores[idx])},
                    deep=True,
                )
            )
        return results

    def save(self, path: str | Path, *, compress: bool | None = None) -> Path:
        """Persist the BM25 index in a safe SHA-256-verified JSON / gzipped JSON artifact."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        doc_payloads = [doc.model_dump(mode="json") for doc in self._documents]
        corpus_sha256 = _compute_payload_sha256(doc_payloads, self._tokenized_corpus)
        envelope: dict[str, Any] = {
            "format_version": BM25_INDEX_FORMAT_VERSION,
            "index_type": "okapi_bm25",
            "k1": self.k1,
            "b": self.b,
            "expand_query_synonyms": self.expand_query_synonyms,
            "include_no_diacritic_aux": self.tokenizer.include_no_diacritic_aux,
            "doc_count": len(doc_payloads),
            "corpus_sha256": corpus_sha256,
            "chunk_ids": [doc["chunk_id"] for doc in doc_payloads],
            "documents": doc_payloads,
            "tokenized_corpus": self._tokenized_corpus,
        }
        serialized = json.dumps(envelope, ensure_ascii=False).encode("utf-8")

        use_gzip = out_path.suffix == ".gz" if compress is None else compress
        if use_gzip:
            with gzip.open(out_path, "wb") as fh:
                fh.write(serialized)
        else:
            out_path.write_bytes(serialized)
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        tokenizer: TechnicalTokenizer | None = None,
    ) -> BM25Retriever:
        """Load and integrity-check a frozen BM25 index artifact completely offline."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"BM25 index file not found: {in_path}")

        raw_bytes = in_path.read_bytes()
        if raw_bytes.startswith(GZIP_MAGIC):
            json_bytes = gzip.decompress(raw_bytes)
        else:
            json_bytes = raw_bytes

        envelope = json.loads(json_bytes.decode("utf-8"))
        if not isinstance(envelope, dict) or envelope.get("index_type") != "okapi_bm25":
            raise ValueError(f"Invalid BM25 index envelope in {in_path}")

        doc_payloads = envelope.get("documents", [])
        tokenized_corpus = envelope.get("tokenized_corpus", [])
        expected_sha = envelope.get("corpus_sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise ValueError(f"Missing or malformed corpus_sha256 in {in_path}")

        actual_sha = _compute_payload_sha256(doc_payloads, tokenized_corpus)
        if actual_sha != expected_sha:
            raise ValueError(
                f"BM25 index integrity check failed for {in_path}: "
                f"expected SHA-256 {expected_sha}, got {actual_sha}"
            )

        tok = tokenizer or TechnicalTokenizer(
            include_no_diacritic_aux=bool(envelope.get("include_no_diacritic_aux", True))
        )
        retriever = cls(
            k1=float(envelope.get("k1", 1.5)),
            b=float(envelope.get("b", 0.75)),
            tokenizer=tok,
            expand_query_synonyms=bool(envelope.get("expand_query_synonyms", True)),
        )
        retriever._documents = [RetrievedDocument.model_validate(d) for d in doc_payloads]
        retriever._tokenized_corpus = [list(tokens) for tokens in tokenized_corpus]
        retriever._bm25 = (
            _PositiveIDFBm25Okapi(
                corpus=retriever._tokenized_corpus,
                k1=retriever.k1,
                b=retriever.b,
            )
            if retriever._documents
            else None
        )
        return retriever
