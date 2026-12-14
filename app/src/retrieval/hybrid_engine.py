"""Unified Hybrid Retrieval Engine & Mandatory Retrieval Gate (FR-003, FR-004, FR-005).

Implements ``docs/RAG_DESIGN.md §3.3, §3.4 & §4`` with full dependency injection and
graceful fault degradation (``docs/API_CONTRACTS.md §4``):
- ``mandatory_retrieve()``: deterministic Step-0 retrieval gate supporting clean toggling
  of Dense, Sparse (BM25), Exact Metadata, Reranker, and Option-Aware query expansion so
  ``E01``, ``E02``, ``E03``, ``E04`` and ``ABL-01..04`` run on one shared codebase.
- ``search_knowledge()``, ``search_by_option()``, ``search_error_code()``, and
  ``get_document_context()`` ready for Agent P0 tools ``TL-001..TL-004`` (``M3-T02``).
- Graceful degradation: FAISS error -> fallback BM25; Reranker error -> fallback RRF;
  empty match -> valid ``RetrievalResponse(mandatory_gate_passed=True, evidences=[])``.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.config.loader import RetrievalConfig
from src.contracts.models import (
    AnswerLabel,
    QuestionInput,
    RetrievalResponse,
    RetrievedDocument,
)
from src.ingestion.chunker import TokenCounter, estimate_token_count
from src.ingestion.docstore import SQLiteDocStore
from src.ingestion.metadata import extract_protocols, normalize_protocol
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import BGEM3LocalEncoder, FAISSDenseRetriever, TextEncoder
from src.retrieval.option_aware import (
    ExtractedEntities,
    OptionAwareQueryBuilder,
    canonicalize_error_code_query,
    extract_technical_entities,
    normalize_query,
)
from src.retrieval.reranker import BGERerankerLocal, CrossEncoderScorer, rerank_candidates
from src.retrieval.rrf import normalize_rrf_scores_to_unit, reciprocal_rank_fusion
from src.retrieval.sanitizer import (
    RetrievalChannel,
    expand_to_parents_and_compress,
    sanitize_retrieved_text,
)

if TYPE_CHECKING:
    from src.config.loader import AppConfig, HardwareProfileConfig

logger = logging.getLogger(__name__)

DEFAULT_W_DENSE = 1.0
DEFAULT_W_BM25 = 1.0
DEFAULT_W_EXACT = 1.5
DEFAULT_EXACT_METADATA_LIMIT = 15


def _infer_linked_options(
    candidates: Sequence[RetrievedDocument],
    entities: ExtractedEntities,
) -> dict[str, list[AnswerLabel]]:
    """Map each candidate chunk_id to option labels whose distinctive entities appear in it."""
    if not entities.option_entities:
        return {}

    linked_map: dict[str, list[AnswerLabel]] = {}
    for doc in candidates:
        haystack = doc.text.lower()
        doc_protos = {
            normalize_protocol(str(p)) for p in doc.metadata.get("protocols", []) if p
        }
        doc_errs = {str(e).lower() for e in doc.metadata.get("error_codes", []) if e}

        matched_labels: list[AnswerLabel] = []
        for label, terms in entities.option_entities.items():
            for term in terms:
                term_lower = term.lower()
                if (
                    term_lower in haystack
                    or normalize_protocol(term) in doc_protos
                    or term_lower in doc_errs
                ):
                    matched_labels.append(label)
                    break
        if matched_labels:
            linked_map[doc.chunk_id] = matched_labels
    return linked_map


def _normalize_single_channel_scores(
    candidates: Sequence[RetrievedDocument],
    *,
    prefer_dense: bool = True,
) -> list[tuple[RetrievedDocument, float]]:
    """Map single-channel dense/sparse/RRF scores cleanly into ``[0.0, 1.0]``."""
    if not candidates:
        return []

    if all(doc.rrf_score is not None for doc in candidates):
        norm = normalize_rrf_scores_to_unit(candidates)
        return list(zip(candidates, norm, strict=True))

    if prefer_dense and all(doc.dense_score is not None for doc in candidates):
        # Cosine similarity in [-1, 1] -> map cleanly to [0, 1] via clamp
        return [
            (doc, min(1.0, max(0.0, float(doc.dense_score or 0.0))))
            for doc in candidates
        ]

    raw = [float(doc.sparse_score or 0.0) for doc in candidates]
    max_raw = max(raw, default=0.0)
    if max_raw > 0.0:
        return [
            (doc, min(1.0, max(0.0, score / max_raw)))
            for doc, score in zip(candidates, raw, strict=True)
        ]

    norm = normalize_rrf_scores_to_unit(candidates)
    return list(zip(candidates, norm, strict=True))


class HybridRetrievalEngine:
    """Deterministic Hybrid RAG orchestrator enforcing the Mandatory Retrieval Gate."""

    def __init__(
        self,
        *,
        dense: FAISSDenseRetriever | None = None,
        bm25: BM25Retriever | None = None,
        docstore: SQLiteDocStore | None = None,
        reranker: CrossEncoderScorer | None = None,
        config: RetrievalConfig | None = None,
        query_builder: OptionAwareQueryBuilder | None = None,
        token_counter: TokenCounter | None = None,
        w_dense: float = DEFAULT_W_DENSE,
        w_bm25: float = DEFAULT_W_BM25,
        w_exact: float = DEFAULT_W_EXACT,
        parallel_channels: bool = True,
    ) -> None:
        self.dense = dense
        self.bm25 = bm25
        self.docstore = docstore
        self.reranker = reranker
        self.config = config or RetrievalConfig()
        self.query_builder = query_builder or OptionAwareQueryBuilder()
        self.token_counter = token_counter or estimate_token_count
        self.w_dense = float(w_dense)
        self.w_bm25 = float(w_bm25)
        self.w_exact = float(w_exact)
        self.parallel_channels = parallel_channels
        self.last_degradation_events: list[str] = []

    @classmethod
    def from_frozen_index(
        cls,
        index_dir: str | Path,
        *,
        encoder: TextEncoder | None = None,
        reranker: CrossEncoderScorer | None = None,
        bge_model_path: str | Path | None = None,
        reranker_model_path: str | Path | None = None,
        app_config: AppConfig | None = None,
        hardware_profile: HardwareProfileConfig | None = None,
        device: str | None = None,
        use_fp16: bool | None = None,
        lazy_load_models: bool = True,
        parallel_channels: bool = True,
    ) -> HybridRetrievalEngine:
        """Load a complete frozen offline retrieval stack from ``index_dir``."""
        root = Path(index_dir)
        docstore_path = root / "docstore.sqlite"
        bm25_path = root / "bm25.json.gz"

        docstore = SQLiteDocStore.open_readonly(docstore_path)
        bm25 = BM25Retriever.load(bm25_path) if bm25_path.is_file() else None
        hw = hardware_profile or (app_config.hardware_profile if app_config is not None else None)

        retrieval_cfg = app_config.retrieval if app_config is not None else RetrievalConfig()

        active_encoder = encoder
        if active_encoder is None and bge_model_path is not None:
            encoder_fp16 = bool(hw and hw.embedding_dtype == "fp16")
            active_encoder = BGEM3LocalEncoder(
                model_path=bge_model_path,
                device=device if device is not None else (hw.embedding_device if hw else "cpu"),
                use_fp16=encoder_fp16 if use_fp16 is None else use_fp16,
                max_length=retrieval_cfg.dense_max_length,
                lazy_load=lazy_load_models,
            )

        dense = (
            FAISSDenseRetriever.load(root, encoder=active_encoder, docstore=docstore)
            if (root / "faiss.index").is_file()
            else None
        )

        active_reranker = reranker
        if active_reranker is None and reranker_model_path is not None:
            reranker_fp16 = bool(hw and hw.reranker_dtype == "fp16")
            active_reranker = BGERerankerLocal(
                model_path=reranker_model_path,
                device=device if device is not None else (hw.reranker_device if hw else "cpu"),
                use_fp16=reranker_fp16 if use_fp16 is None else use_fp16,
                max_length=retrieval_cfg.reranker_max_length,
                lazy_load=lazy_load_models,
            )

        return cls(
            dense=dense,
            bm25=bm25,
            docstore=docstore,
            reranker=active_reranker,
            config=retrieval_cfg,
            parallel_channels=parallel_channels,
        )

    def warmup(self) -> dict[str, Any]:
        """Pre-load and run a 1-item warmup on CUDA/CPU models so Question #1 has zero cold start."""
        t0 = time.perf_counter()
        warmed: dict[str, Any] = {"dense": False, "reranker": False}
        try:
            if self.dense is not None and getattr(self.dense, "encoder", None) is not None:
                self.dense.encoder.encode(["Khởi động mạng truyền thông công nghiệp RS-485"], batch_size=1)
                warmed["dense"] = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Dense encoder warmup skipped: %s", exc)
        try:
            if self.reranker is not None:
                self.reranker.score_sigmoid([("RS-485", "Chuẩn truyền dẫn vi sai RS-485 tối đa 32 tải đơn vị.")])
                warmed["reranker"] = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Reranker warmup skipped: %s", exc)
        warmed["warmup_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return warmed

    def close(self) -> None:
        """Close the read-only SQLiteDocStore handle if owned."""
        if self.docstore is not None:
            self.docstore.close()

    def _safe_dense_search(
        self,
        query: str,
        *,
        top_k: int,
        degradations: list[str],
    ) -> tuple[list[RetrievedDocument], bool]:
        if self.dense is None:
            return [], False
        try:
            hits = self.dense.search(query, top_k=top_k, docstore=self.docstore)
            return hits, False
        except Exception as exc:  # noqa: BLE001
            msg = f"dense_search_failed:{type(exc).__name__}"
            degradations.append(msg)
            logger.warning(
                "FAISS dense search failed (%s: %s); falling back to BM25.",
                type(exc).__name__,
                exc,
            )
            return [], True

    def _safe_bm25_search(
        self,
        query: str,
        *,
        top_k: int,
        degradations: list[str],
    ) -> list[RetrievedDocument]:
        if self.bm25 is None:
            return []
        try:
            return self.bm25.search(query, top_k=top_k)
        except Exception as exc:  # noqa: BLE001
            degradations.append(f"bm25_search_failed:{type(exc).__name__}")
            logger.warning("BM25 search failed (%s: %s).", type(exc).__name__, exc)
            return []

    def _safe_exact_metadata_search(
        self,
        *,
        error_codes: Sequence[str],
        protocols: Sequence[str],
        limit: int,
        degradations: list[str],
    ) -> list[RetrievedDocument]:
        if self.docstore is None or (not error_codes and not protocols):
            return []
        try:
            return self.docstore.filter_by_metadata(
                error_codes=error_codes,
                protocols=protocols,
                limit=limit,
            )
        except Exception as exc:  # noqa: BLE001
            degradations.append(f"exact_metadata_failed:{type(exc).__name__}")
            logger.warning("DocStore metadata filter failed (%s: %s).", type(exc).__name__, exc)
            return []

    def _run_pipeline(
        self,
        *,
        query: str,
        request_id: str,
        channel: RetrievalChannel,
        entities: ExtractedEntities | None,
        enable_dense: bool,
        enable_sparse: bool,
        enable_rerank: bool,
        enable_exact_metadata: bool,
        dense_top_k: int,
        sparse_top_k: int,
        rrf_top_n: int,
        rerank_top_k: int,
        max_context_tokens: int,
        domain_filter: str = "all",
        forced_linked_options: list[AnswerLabel] | None = None,
        deadline_monotonic: float | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> RetrievalResponse:
        t0 = clock()
        degradations: list[str] = []

        def _deadline_expired() -> bool:
            return deadline_monotonic is not None and clock() >= deadline_monotonic

        def _remaining_time() -> float | None:
            if deadline_monotonic is None:
                return None
            return max(0.0, deadline_monotonic - clock())

        parallel = (
            self.parallel_channels and enable_dense and enable_sparse
            and self.dense is not None and self.bm25 is not None and not _deadline_expired()
        )
        executor = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="retrieval") if parallel else None
        )
        sparse_events: list[str] = []
        exact_events: list[str] = []
        try:
            sparse_future = None
            exact_future = None
            if executor is not None and not _deadline_expired():
                sparse_future = executor.submit(
                    self._safe_bm25_search, query, top_k=sparse_top_k, degradations=sparse_events,
                )
                if (
                    enable_exact_metadata and entities is not None
                    and isinstance(self.docstore, SQLiteDocStore)
                    and (entities.error_codes or entities.protocols) and not _deadline_expired()
                ):
                    exact_future = executor.submit(
                        self._safe_exact_metadata_search,
                        error_codes=entities.error_codes,
                        protocols=entities.protocols,
                        limit=DEFAULT_EXACT_METADATA_LIMIT,
                        degradations=exact_events,
                    )

            dense_hits: list[RetrievedDocument] = []
            dense_failed = False
            if enable_dense and not _deadline_expired():
                dense_hits, dense_failed = self._safe_dense_search(
                    query, top_k=dense_top_k, degradations=degradations,
                )
            elif enable_dense:
                degradations.append("step0_deadline_skipped_dense")

            # API_CONTRACTS.md §4: run BM25 on FAISS failure even if sparse is disabled.
            # Admit speculative results and merge their events at the original checkpoints.
            effective_sparse = enable_sparse or dense_failed
            sparse_hits: list[RetrievedDocument] = []
            if effective_sparse and not _deadline_expired():
                if sparse_future is not None:
                    try:
                        sparse_hits = sparse_future.result(timeout=_remaining_time())
                    except TimeoutError:
                        degradations.append("step0_deadline_skipped_sparse")
                    else:
                        degradations.extend(sparse_events)
                else:
                    sparse_hits = self._safe_bm25_search(
                        query, top_k=sparse_top_k, degradations=degradations,
                    )
            elif effective_sparse:
                degradations.append("step0_deadline_skipped_sparse")

            exact_hits: list[RetrievedDocument] = []
            if enable_exact_metadata and entities is not None and not _deadline_expired():
                if exact_future is not None:
                    try:
                        exact_hits = exact_future.result(timeout=_remaining_time())
                    except TimeoutError:
                        pass
                    else:
                        degradations.extend(exact_events)
                else:
                    exact_hits = self._safe_exact_metadata_search(
                        error_codes=entities.error_codes,
                        protocols=entities.protocols,
                        limit=DEFAULT_EXACT_METADATA_LIMIT,
                        degradations=degradations,
                    )
        finally:
            if executor is not None:
                # A branch skipped at a deadline must not delay the caller's fallback.
                executor.shutdown(wait=False, cancel_futures=True)

        # Optional domain filter (for search_knowledge tool)
        if domain_filter and domain_filter.lower() != "all":
            dom_norm = domain_filter.strip().lower()

            def _matches_domain(doc: RetrievedDocument) -> bool:
                tags = {str(t).lower() for t in doc.metadata.get("domain_tags", [])}
                protos = {normalize_protocol(str(p)) for p in doc.metadata.get("protocols", [])}
                return dom_norm in tags or normalize_protocol(dom_norm) in protos

            filtered_dense = [d for d in dense_hits if _matches_domain(d)]
            filtered_sparse = [d for d in sparse_hits if _matches_domain(d)]
            filtered_exact = [d for d in exact_hits if _matches_domain(d)]
            if filtered_dense or filtered_sparse or filtered_exact:
                dense_hits, sparse_hits, exact_hits = (
                    filtered_dense,
                    filtered_sparse,
                    filtered_exact,
                )

        raw_unique_ids = {
            d.chunk_id for d in (*dense_hits, *sparse_hits, *exact_hits)
        }
        raw_candidates_count = len(raw_unique_ids)

        ranked_lists: list[tuple[Sequence[RetrievedDocument], float]] = []
        if dense_hits:
            ranked_lists.append((dense_hits, self.w_dense))
        if sparse_hits:
            ranked_lists.append((sparse_hits, self.w_bm25))
        if exact_hits:
            ranked_lists.append((exact_hits, self.w_exact))

        if len(ranked_lists) > 1:
            candidates = reciprocal_rank_fusion(
                ranked_lists,
                k_rrf=self.config.rrf_k,
                top_n=rrf_top_n,
            )
        elif len(ranked_lists) == 1:
            candidates = list(ranked_lists[0][0])[:rrf_top_n]
        else:
            candidates = []

        if enable_rerank and candidates and not _deadline_expired():
            reranked_pairs, reranker_degraded = rerank_candidates(
                query,
                candidates,
                reranker=self.reranker,
                top_k=rerank_top_k,
            )
            if reranker_degraded:
                degradations.append("reranker_degraded_to_rrf")
        else:
            if enable_rerank and candidates and _deadline_expired():
                degradations.append("step0_deadline_skipped_rerank")
            scored = _normalize_single_channel_scores(
                candidates[:rerank_top_k],
                prefer_dense=(enable_dense and not dense_failed),
            )
            reranked_pairs = scored[:rerank_top_k]

        linked_map: dict[str, list[AnswerLabel]] = {}
        if forced_linked_options:
            linked_map = {doc.chunk_id: list(forced_linked_options) for doc, _ in reranked_pairs}
        elif entities is not None:
            linked_map = _infer_linked_options([doc for doc, _ in reranked_pairs], entities)

        evidences = expand_to_parents_and_compress(
            reranked_pairs,
            self.docstore,
            max_context_tokens=max_context_tokens,
            channel=channel,
            token_counter=self.token_counter,
            linked_options_by_chunk=linked_map,
        )

        self.last_degradation_events = degradations
        elapsed_ms = max(0.0, (clock() - t0) * 1000.0)
        max_score = max((ev.rerank_score for ev in evidences), default=0.0)

        return RetrievalResponse(
            request_id=request_id,
            query_used=query,
            evidences=evidences,
            raw_candidates_count=raw_candidates_count,
            max_rerank_score=max_score,
            mandatory_gate_passed=True,
            latency_ms=round(elapsed_ms, 3),
        )

    # ------------------------------------------------------------------
    # Public Retrieval APIs (Step-0 Mandatory Gate + TL-001..TL-004 hooks)
    # ------------------------------------------------------------------

    def mandatory_retrieve(
        self,
        question: QuestionInput,
        *,
        enable_dense: bool = True,
        enable_sparse: bool = True,
        enable_rerank: bool = True,
        enable_option_aware: bool = True,
        enable_exact_metadata: bool | None = None,
        request_id: str | None = None,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
        rrf_top_n: int | None = None,
        rerank_top_k: int | None = None,
        max_context_tokens: int | None = None,
        deadline_monotonic: float | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> RetrievalResponse:
        """Execute deterministic Step-0 Mandatory Retrieval Gate (CON-003 / FR-003).

        Supports toggling channels cleanly to run ``E01`` (Dense), ``E02`` (Hybrid),
        ``E03`` (Hybrid+Rerank), ``E04`` (Hybrid+Rerank+Option-aware), and ``ABL-01..04``.
        """
        req_id = request_id or f"req-{question.question_id}-{uuid.uuid4().hex[:8]}"

        if enable_option_aware:
            query_used, entities = self.query_builder.build(question)
        else:
            query_used = normalize_query(question.question_text)
            entities = extract_technical_entities(query_used, options=())

        # Exact metadata boost defaults to enabled when hybrid/option-aware is active,
        # and disabled in pure single-channel dense E01 unless explicitly requested.
        effective_exact = (
            enable_exact_metadata
            if enable_exact_metadata is not None
            else (enable_sparse or enable_option_aware)
        )

        return self._run_pipeline(
            query=query_used,
            request_id=req_id,
            channel="mandatory_hybrid",
            entities=entities,
            enable_dense=enable_dense,
            enable_sparse=enable_sparse,
            enable_rerank=enable_rerank,
            enable_exact_metadata=effective_exact,
            dense_top_k=dense_top_k or self.config.dense_top_k,
            sparse_top_k=sparse_top_k or self.config.sparse_top_k,
            rrf_top_n=rrf_top_n or self.config.rrf_top_n,
            rerank_top_k=rerank_top_k or self.config.rerank_top_k,
            max_context_tokens=max_context_tokens or self.config.max_context_tokens,
            deadline_monotonic=deadline_monotonic,
            clock=clock,
        )

    def search_knowledge(
        self,
        query: str,
        *,
        domain_filter: str = "all",
        top_k: int = 4,
        max_context_tokens: int = 1800,
    ) -> RetrievalResponse:
        """Execute targeted hybrid search for Agent tool ``search_knowledge`` (``TL-001``)."""
        norm_q = normalize_query(query)
        entities = extract_technical_entities(norm_q, options=())
        return self._run_pipeline(
            query=norm_q,
            request_id=f"tool-search-{uuid.uuid4().hex[:8]}",
            channel="tool_search",
            entities=entities,
            enable_dense=True,
            enable_sparse=True,
            enable_rerank=True,
            enable_exact_metadata=True,
            dense_top_k=self.config.dense_top_k,
            sparse_top_k=self.config.sparse_top_k,
            rrf_top_n=max(top_k, self.config.rrf_top_n),
            rerank_top_k=max(1, top_k),
            max_context_tokens=max_context_tokens,
            domain_filter=domain_filter,
        )

    def search_by_option(
        self,
        option_label: AnswerLabel | str,
        option_text: str,
        question_focus: str = "",
        *,
        top_k: int = 3,
        max_context_tokens: int = 1200,
    ) -> RetrievalResponse:
        """Retrieve evidence focused on one specific answer option (``TL-002`` / ``FR-005``)."""
        label = (
            option_label
            if isinstance(option_label, AnswerLabel)
            else AnswerLabel(str(option_label).strip().upper())
        )
        clean_opt = normalize_query(option_text)
        clean_focus = normalize_query(question_focus)
        combined = f"{clean_opt} {clean_focus}".strip() if clean_focus else clean_opt
        entities = extract_technical_entities(combined, options=())

        return self._run_pipeline(
            query=combined,
            request_id=f"opt-{label.value}-{uuid.uuid4().hex[:8]}",
            channel="option_search",
            entities=entities,
            enable_dense=True,
            enable_sparse=True,
            enable_rerank=True,
            enable_exact_metadata=True,
            dense_top_k=self.config.dense_top_k,
            sparse_top_k=self.config.sparse_top_k,
            rrf_top_n=max(top_k, self.config.rrf_top_n),
            rerank_top_k=max(1, top_k),
            max_context_tokens=max_context_tokens,
            forced_linked_options=[label],
        )

    def search_error_code(
        self,
        error_code: str,
        protocol_or_vendor: str = "",
        *,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Exact SQLite metadata error-code lookup with BM25 fallback (``TL-003``).

        Normalizes hex notations transparently (e.g., ``02h`` <-> ``0x02``).
        """
        variants = canonicalize_error_code_query(error_code)
        proto_clean = normalize_query(protocol_or_vendor)
        proto_filters = extract_protocols(proto_clean) if proto_clean else []
        if proto_clean and not proto_filters:
            proto_filters = [proto_clean]

        exact_hits: list[RetrievedDocument] = []
        match_source = "none"

        if self.docstore is not None and variants:
            # First query exact error code matches (intersecting protocol when available)
            all_err_hits = self.docstore.filter_by_metadata(
                error_codes=variants,
                limit=max(top_k * 3, 15),
            )
            if all_err_hits:
                match_source = "exact_metadata"
                if proto_filters:
                    norm_targets = {normalize_protocol(p) for p in proto_filters}
                    proto_lower = proto_clean.lower()

                    def _proto_rank(doc: RetrievedDocument) -> tuple[int, str]:
                        doc_protos = {
                            normalize_protocol(str(p))
                            for p in doc.metadata.get("protocols", [])
                        }
                        hit_proto = bool(doc_protos & norm_targets) or (
                            proto_lower in doc.text.lower()
                        )
                        return (0 if hit_proto else 1, doc.chunk_id)

                    all_err_hits.sort(key=_proto_rank)
                exact_hits = all_err_hits[:top_k]

        if not exact_hits and self.bm25 is not None:
            query_terms = " ".join([*variants, proto_clean]).strip() or error_code
            bm25_hits = self.bm25.search(query_terms, top_k=top_k)
            if bm25_hits:
                exact_hits = bm25_hits
                match_source = "bm25_fallback"

        formatted_hits = [
            {
                "chunk_id": doc.chunk_id,
                "parent_id": doc.parent_id,
                "source_title": doc.source_title,
                "section_path": doc.section_path,
                "page_start": doc.page_start,
                "page_end": doc.page_end,
                "error_codes": list(doc.metadata.get("error_codes", [])),
                "protocols": list(doc.metadata.get("protocols", [])),
                "content": sanitize_retrieved_text(doc.text, max_chars=1500),
            }
            for doc in exact_hits
        ]
        return {
            "query_error_code": error_code,
            "normalized_codes": variants,
            "protocol_or_vendor": proto_clean,
            "match_source": match_source,
            "hit_count": len(formatted_hits),
            "hits": formatted_hits,
        }

    def get_document_context(
        self,
        chunk_id: str,
        *,
        window: int = 1,
        max_tokens: int = 1500,
    ) -> dict[str, Any]:
        """Expand chunk to parent + ±window neighbors bounded by ``<= max_tokens`` (``TL-004``)."""
        if self.docstore is None:
            return {
                "found": False,
                "chunk_id": chunk_id,
                "context_text": "",
                "token_count": 0,
                "neighbor_chunk_ids": [],
            }

        child = self.docstore.get_child(chunk_id)
        # Citations can contain a parent ID. A parent already contains the
        # entire section and has no child position for a neighbor window.
        parent = self.docstore.get_parent(child.parent_id if child is not None else chunk_id)
        target = child if child is not None else parent
        if target is None:
            return {
                "found": False,
                "chunk_id": chunk_id,
                "context_text": "",
                "token_count": 0,
                "neighbor_chunk_ids": [],
            }

        neighbors = (
            self.docstore.get_neighbors(chunk_id, window=max(0, window), include_self=True)
            if child is not None else []
        )

        # Assemble parent text first, then any neighboring chunks outside the same parent
        segments: list[str] = []
        if parent is not None:
            segments.append(sanitize_retrieved_text(parent.text))
        else:
            segments.append(sanitize_retrieved_text(target.text))

        for nb in neighbors:
            if nb.parent_id != target.parent_id:
                segments.append(sanitize_retrieved_text(nb.text))

        combined = "\n\n".join(seg for seg in segments if seg).strip()
        # Enforce strict <= max_tokens (default 1500)
        bounded_tokens = min(max(1, max_tokens), 1500)
        if self.token_counter(combined) > bounded_tokens:
            words = combined.split()
            kept: list[str] = []
            for word in words:
                cand = " ".join([*kept, word])
                if self.token_counter(cand) > bounded_tokens - 4:
                    break
                kept.append(word)
            combined = " ".join(kept).strip()

        page_start = parent.page_start if parent and parent.page_start else target.page_start
        page_end = parent.page_end if parent and parent.page_end else target.page_end
        if page_start is None:
            page_range = "unknown"
        elif page_end is None or page_end <= page_start:
            page_range = f"p.{page_start}"
        else:
            page_range = f"p.{page_start}-{page_end}"

        return {
            "found": True,
            "chunk_id": chunk_id,
            "parent_id": target.parent_id,
            "source_title": target.source_title,
            "section_path": parent.section_path if parent else target.section_path,
            "page_range": page_range,
            "neighbor_chunk_ids": [nb.chunk_id for nb in neighbors],
            "context_text": combined,
            "token_count": self.token_counter(combined),
        }
