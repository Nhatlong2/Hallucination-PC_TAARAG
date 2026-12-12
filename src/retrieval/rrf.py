"""Deterministic Reciprocal Rank Fusion (RRF) for Hybrid Retrieval (0 neural params).

Implements ``docs/RAG_DESIGN.md §3.2`` (Cormack et al., 2009):
    ``s_RRF(d) = sum_{m in M} w_m / (k_RRF + r_m(d))``
with default ``k_RRF = 60`` and deterministic tie-breaking by ``chunk_id``.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.contracts.models import RetrievedDocument

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: Sequence[tuple[Sequence[RetrievedDocument], float]],
    *,
    k_rrf: int = DEFAULT_RRF_K,
    top_n: int = 20,
) -> list[RetrievedDocument]:
    """Fuse multiple ranked ``RetrievedDocument`` lists using exact weighted RRF.

    Parameters
    ----------
    ranked_lists:
        Sequence of ``(documents, weight)`` tuples where each ``documents`` list is
        already ordered from rank 1 (best) to rank K. Duplicate ``chunk_id`` entries
        within a single list are deduplicated by keeping the best (lowest) rank.
    k_rrf:
        Smoothing constant ``k_RRF`` (default ``60`` per ``RAG_DESIGN.md §3.2``).
    top_n:
        Maximum number of fused candidates to return (default ``20``).
    """
    if k_rrf < 1:
        raise ValueError(f"k_rrf must be >= 1, got {k_rrf}")
    if top_n < 0:
        raise ValueError(f"top_n must be >= 0, got {top_n}")
    if top_n == 0 or not ranked_lists:
        return []

    scores: dict[str, float] = {}
    merged_docs: dict[str, RetrievedDocument] = {}

    for docs, weight in ranked_lists:
        if weight < 0.0:
            raise ValueError(f"RRF channel weight must be >= 0.0, got {weight}")
        if weight == 0.0 or not docs:
            continue

        seen_in_list: set[str] = set()
        rank = 0
        for doc in docs:
            if doc.chunk_id in seen_in_list:
                continue
            seen_in_list.add(doc.chunk_id)
            rank += 1
            scores[doc.chunk_id] = scores.get(doc.chunk_id, 0.0) + (float(weight) / (k_rrf + rank))

            existing = merged_docs.get(doc.chunk_id)
            if existing is None:
                merged_docs[doc.chunk_id] = doc.model_copy(deep=True)
            else:
                updates: dict[str, object] = {}
                if existing.dense_score is None and doc.dense_score is not None:
                    updates["dense_score"] = doc.dense_score
                if existing.sparse_score is None and doc.sparse_score is not None:
                    updates["sparse_score"] = doc.sparse_score
                if doc.metadata:
                    merged_meta = {**doc.metadata, **existing.metadata}
                    if merged_meta != existing.metadata:
                        updates["metadata"] = merged_meta
                if updates:
                    merged_docs[doc.chunk_id] = existing.model_copy(update=updates, deep=True)

    ranked_ids = sorted(
        scores.keys(),
        key=lambda cid: (-scores[cid], cid),
    )[:top_n]

    return [
        merged_docs[cid].model_copy(update={"rrf_score": float(scores[cid])}, deep=True)
        for cid in ranked_ids
    ]


def normalize_rrf_scores_to_unit(
    candidates: Sequence[RetrievedDocument],
) -> list[float]:
    """Normalize candidate RRF scores into ``(0.0, 1.0]`` for reranker degradation fallback."""
    if not candidates:
        return []

    raw_scores = [
        float(doc.rrf_score) if (doc.rrf_score is not None and doc.rrf_score > 0.0) else 0.0
        for doc in candidates
    ]
    max_score = max(raw_scores, default=0.0)
    if max_score <= 0.0:
        # Preserve original candidate order with strictly decreasing positive fallback scores
        total = len(candidates)
        return [max(0.01, (total - idx) / (total + 1.0)) for idx in range(total)]

    return [min(1.0, max(0.0, score / max_score)) for score in raw_scores]
