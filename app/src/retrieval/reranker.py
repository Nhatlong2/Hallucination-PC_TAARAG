"""Local Cross-Encoder Reranker (``BAAI/bge-reranker-v2-m3``) with OOM degradation.

Implements ``docs/RAG_DESIGN.md §3.2`` and ``docs/API_CONTRACTS.md §4``:
- Loads ``BAAI/bge-reranker-v2-m3`` (``0.568B``, already budgeted in Stack B) strictly
  offline via ``local_files_only=True`` (zero HuggingFace Hub calls, ``CON-004``).
- Normalizes Cross-Encoder logits to ``(0, 1)`` via numerically stable sigmoid.
- Handles ``CUDA OutOfMemoryError`` gracefully: halves batch size, clears CUDA cache,
  and falls back to CPU ``fp32`` (``RSK-010``, ``TC-STRESS-001``).
- Provides resilient ``rerank_candidates()`` that degrades cleanly to normalized RRF
  scores if the reranker is unavailable or fails, ensuring zero pipeline crashes.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Sequence
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from src.contracts.models import RetrievedDocument
from src.retrieval.rrf import normalize_rrf_scores_to_unit

if TYPE_CHECKING:
    from src.config.loader import AppConfig

logger = logging.getLogger(__name__)


def stable_sigmoid(logit: float) -> float:
    """Compute numerically stable sigmoid ``1 / (1 + exp(-x))`` clamped to ``[0.0, 1.0]``."""
    if not math.isfinite(logit):
        return 1.0 if logit > 0.0 else 0.0
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_x = math.exp(logit)
    return exp_x / (1.0 + exp_x)


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


@runtime_checkable
class CrossEncoderScorer(Protocol):
    """Dependency-injectable Cross-Encoder scoring protocol returning sigmoid probabilities."""

    def score_sigmoid(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return relevance probabilities in ``[0.0, 1.0]`` for each ``(query, passage)`` pair."""
        ...


class BGERerankerLocal:
    """Offline local Cross-Encoder wrapper for ``BAAI/bge-reranker-v2-m3``."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        use_fp16: bool = False,
        max_length: int = 768,
        batch_size: int = 8,
        lazy_load: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self._validate_local_model_dir(self.model_path)

        self.device = device
        self.use_fp16 = bool(use_fp16) and device.startswith("cuda")
        self.max_length = int(max_length)
        self.batch_size = max(1, int(batch_size))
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
                f"Local BGE reranker directory not found: {model_path}. "
                "Offline policy (CON-004) forbids downloading from HuggingFace Hub."
            )
        if not (model_path / "config.json").is_file():
            raise FileNotFoundError(
                f"Local BGE reranker directory {model_path} is missing required config.json"
            )

    @classmethod
    def from_app_config(
        cls,
        config: AppConfig,
        *,
        model_path: str | Path | None = None,
        max_length: int | None = None,
        batch_size: int = 8,
        lazy_load: bool = True,
    ) -> BGERerankerLocal:
        """Instantiate a local reranker matched to the active hardware profile."""
        hw = config.hardware_profile
        if model_path is not None:
            resolved = Path(model_path)
        else:
            models_root = Path(config.paths.models_dir)
            vn_dir = models_root / "Vietnamese_Reranker"
            bge_dir = models_root / "bge-reranker-v2-m3"
            if "vietnamese" in config.retrieval.reranker_model_id.lower() and vn_dir.is_dir():
                resolved = vn_dir
            elif vn_dir.is_dir() and not bge_dir.is_dir():
                resolved = vn_dir
            else:
                resolved = bge_dir
        device = hw.reranker_device
        use_fp16 = hw.reranker_dtype == "fp16" and device == "cuda"
        effective_max_len = (
            int(max_length)
            if max_length is not None
            else int(config.retrieval.reranker_max_length)
        )
        return cls(
            model_path=resolved,
            device=device,
            use_fp16=use_fp16,
            max_length=effective_max_len,
            batch_size=batch_size,
            lazy_load=lazy_load,
        )

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning(
                "CUDA requested for BGERerankerLocal (%s) but unavailable; using CPU fp32.",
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
                model = AutoModelForSequenceClassification.from_pretrained(
                    str(self.model_path), local_files_only=True, torch_dtype=dtype,
                )
                model.to(self.device)
                model.eval()
            except Exception as exc:  # noqa: BLE001
                if not self.device.startswith("cuda") or not _is_oom_error(exc):
                    raise
            else:
                break

            # Dropping the partial model before retry also releases any allocations
            # made by a CUDA transfer that failed partway through.
            model = None
            self._move_to_cpu_fallback()

        self._model = model
        self._tokenizer = tokenizer
        logger.info(
            "BGE reranker ready on %s (dtype=%s).",
            getattr(self._model, "device", self.device),
            getattr(self._model, "dtype", dtype),
        )

    def _move_to_cpu_fallback(self) -> None:
        """Clear CUDA cache and move the Cross-Encoder model to CPU fp32 after GPU OOM."""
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
            "BGERerankerLocal encountered OOM on %s; degraded gracefully to CPU fp32.",
            self.device,
        )
        self.device = "cpu"
        self.use_fp16 = False

    def _score_batch_logits(self, batch_pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Compute raw Cross-Encoder logits for one batch of ``(query, text)`` pairs."""
        self._ensure_loaded()
        import torch

        queries = [q for q, _ in batch_pairs]
        passages = [p for _, p in batch_pairs]
        encoded = self._tokenizer(
            queries,
            passages,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.inference_mode():
            outputs = self._model(**encoded)
            logits = outputs.logits.view(-1).detach().to("cpu", dtype=torch.float32).tolist()
        return [float(x) for x in logits]

    def score_sigmoid(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Score ``(query, text)`` pairs into ``(0, 1)`` with OOM batch-halving & CPU fallback.

        Pairs are length-bucketed before batching (and scattered back to original order) so a
        single long table chunk never pads shorter neighbors in the same batch.
        """
        # Include lazy loading, retries, and CPU fallback under the model lock.
        with self._lock:
            return self._score_sigmoid(pairs)

    def _score_sigmoid(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        pair_list = list(pairs)
        if not pair_list:
            return []

        indexed_pairs = sorted(
            enumerate(pair_list),
            key=lambda item: len(item[1][0]) + len(item[1][1]),
        )
        current_batch_size = self.batch_size
        scores: list[float] = [0.0] * len(pair_list)
        cursor = 0

        while cursor < len(indexed_pairs):
            first_len = max(
                1, len(indexed_pairs[cursor][1][0]) + len(indexed_pairs[cursor][1][1])
            )
            batch_end = cursor + 1
            max_end = min(len(indexed_pairs), cursor + current_batch_size)
            while batch_end < max_end:
                cand_len = (
                    len(indexed_pairs[batch_end][1][0]) + len(indexed_pairs[batch_end][1][1])
                )
                if cand_len > first_len * 2 and cand_len > 1600:
                    break
                batch_end += 1

            batch_items = indexed_pairs[cursor:batch_end]
            batch = [pair for _, pair in batch_items]
            try:
                logits = self._score_batch_logits(batch)
            except Exception as exc:  # noqa: BLE001
                if not _is_oom_error(exc):
                    raise
                if current_batch_size > 1:
                    next_bs = max(1, current_batch_size // 2)
                    logger.warning(
                        "BGERerankerLocal OOM at batch_size=%d on %s; retrying with batch_size=%d",
                        current_batch_size,
                        self.device,
                        next_bs,
                    )
                    current_batch_size = next_bs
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

            for (orig_idx, _), logit in zip(batch_items, logits, strict=True):
                scores[orig_idx] = stable_sigmoid(logit)
            cursor = batch_end

        return scores


def rerank_candidates(
    query: str,
    candidates: Sequence[RetrievedDocument],
    *,
    reranker: CrossEncoderScorer | None,
    top_k: int = 5,
) -> tuple[list[tuple[RetrievedDocument, float]], bool]:
    """Rerank RRF candidates safely, degrading to normalized RRF scores on reranker failure.

    Returns ``(ranked_pairs, degraded)`` where ``ranked_pairs`` contains up to ``top_k``
    ``(RetrievedDocument, score_in_0_1)`` tuples sorted deterministically descending.
    Never raises an unhandled exception on reranker errors (``API_CONTRACTS.md §4``).
    """
    if top_k <= 0 or not candidates:
        return [], False

    cand_list = list(candidates)
    degraded = False
    raw_scores: list[float] | None = None

    if reranker is None:
        degraded = True
    else:
        pairs = [(query, doc.text) for doc in cand_list]
        try:
            scored = reranker.score_sigmoid(pairs)
            if len(scored) != len(cand_list):
                raise ValueError(
                    f"Reranker returned {len(scored)} scores for {len(cand_list)} candidates"
                )
            raw_scores = [
                min(1.0, max(0.0, float(s))) if math.isfinite(float(s)) else 0.0
                for s in scored
            ]
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Cross-Encoder reranker failed (%s: %s); degrading to normalized RRF scores.",
                type(exc).__name__,
                exc,
            )
            degraded = True

    if raw_scores is None:
        raw_scores = normalize_rrf_scores_to_unit(cand_list)

    paired = list(zip(cand_list, raw_scores, strict=True))
    paired.sort(key=lambda item: (-item[1], item[0].chunk_id))
    return paired[:top_k], degraded
