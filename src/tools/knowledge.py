"""Real P0 Knowledge Retrieval Tools (TL-001..TL-004) wired to HybridRetrievalEngine.

Implements ``docs/TOOL_CALLING_SPEC.md §2`` (0 extra neural parameters — reuses the
budgeted ``BAAI/bge-m3`` + ``BAAI/bge-reranker-v2-m3`` + BM25 + read-only SQLite stack):
- ``TL-001`` ``SearchKnowledgeTool`` (``search_knowledge``, timeout ``5.0s``)
- ``TL-002`` ``SearchByOptionTool`` (``search_by_option``, timeout ``5.0s``)
- ``TL-003`` ``SearchErrorCodeTool`` (``search_error_code``, timeout ``3.0s``)
- ``TL-004`` ``GetDocumentContextTool`` (``get_document_context``, timeout ``2.0s``)
"""

from __future__ import annotations

import re
from typing import Any

from src.contracts.models import Evidence
from src.retrieval.hybrid_engine import HybridRetrievalEngine
from src.retrieval.sanitizer import sanitize_retrieved_text
from src.tools.base import BaseTool, ToolErrorCode, ToolExecutionError
from src.tools.schemas import (
    GetDocumentContextInput,
    GetDocumentContextOutput,
    RetrievedChunkSummary,
    SearchByOptionInput,
    SearchByOptionOutput,
    SearchErrorCodeInput,
    SearchErrorCodeOutput,
    SearchKnowledgeInput,
    SearchKnowledgeOutput,
)

# Allow safe alphanumeric, hex, Cisco %, dash, underscore, dot, colon, slash, space
_SAFE_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9%_.\-:\s/]+$")
_SQL_INJECTION_TOKEN_RE = re.compile(r"(--|/\*|\*/|;|'|\")")

# Map TOOL_CALLING_SPEC domain_filter enum values to internal metadata domain tags
_DOMAIN_FILTER_MAP: dict[str, str] = {
    "all": "all",
    "networking": "industrial_ethernet",
    "industrial_bus": "fieldbus",
    "plc_scada": "modbus",
    "hardware_os": "physical_layer",
    "security": "network_layer",
}


def _parse_page_start(page_range: str) -> int | None:
    match = re.search(r"(\d+)", page_range)
    return int(match.group(1)) if match else None


def _evidence_to_summary(ev: Evidence) -> RetrievedChunkSummary:
    clean_text = sanitize_retrieved_text(ev.content, max_chars=2000) or "[sanitized]"
    return RetrievedChunkSummary(
        chunk_id=ev.chunk_id,
        parent_id=ev.parent_id,
        section_path=ev.section_path,
        page_start=_parse_page_start(ev.page_range),
        rerank_score=round(float(ev.rerank_score), 6),
        text=clean_text,
    )


class SearchKnowledgeTool(BaseTool):
    """Real P0 tool ``TL-001 search_knowledge`` delegating to ``HybridRetrievalEngine``."""

    tool_id = "TL-001"
    name = "search_knowledge"
    priority = "P0"
    description = (
        "Truy xuất kết hợp (Hybrid Dense + BM25 + RRF + Reranker) trong kho tri thức "
        "nội bộ theo truy vấn kỹ thuật bổ sung."
    )
    timeout_s = 5.0
    input_model = SearchKnowledgeInput
    output_model = SearchKnowledgeOutput
    is_stub = False

    def __init__(self, engine: HybridRetrievalEngine | None) -> None:
        self.engine = engine

    def execute(self, validated_input: SearchKnowledgeInput) -> SearchKnowledgeOutput:
        if self.engine is None:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SERVICE_UNAVAILABLE,
                "HybridRetrievalEngine is not initialized.",
            )

        clean_query = sanitize_retrieved_text(validated_input.query, max_chars=400)
        if len(clean_query) < 2:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                "Query became empty after control-character sanitization.",
            )

        mapped_domain = _DOMAIN_FILTER_MAP.get(validated_input.domain_filter, "all")
        resp = self.engine.search_knowledge(
            clean_query,
            domain_filter=mapped_domain,
            top_k=validated_input.top_k,
        )
        chunks = [_evidence_to_summary(ev) for ev in resp.evidences[: validated_input.top_k]]
        return SearchKnowledgeOutput(chunks=chunks, total_returned=len(chunks))


class SearchByOptionTool(BaseTool):
    """Real P0 tool ``TL-002 search_by_option`` for targeted A/B/C/D option verification."""

    tool_id = "TL-002"
    name = "search_by_option"
    priority = "P0"
    description = (
        "Truy xuất tập trung cho một phương án cụ thể (A/B/C/D) để đối chiếu tính đúng/sai "
        "(đặc biệt hữu ích cho câu hỏi phủ định hoặc so sánh 4 chuẩn kỹ thuật)."
    )
    timeout_s = 5.0
    input_model = SearchByOptionInput
    output_model = SearchByOptionOutput
    is_stub = False

    def __init__(self, engine: HybridRetrievalEngine | None) -> None:
        self.engine = engine

    def execute(self, validated_input: SearchByOptionInput) -> SearchByOptionOutput:
        if self.engine is None:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SERVICE_UNAVAILABLE,
                "HybridRetrievalEngine is not initialized.",
            )

        clean_opt = sanitize_retrieved_text(validated_input.option_text, max_chars=250)
        clean_focus = sanitize_retrieved_text(validated_input.question_focus, max_chars=250)
        resp = self.engine.search_by_option(
            option_label=validated_input.option_label,
            option_text=clean_opt,
            question_focus=clean_focus,
            top_k=validated_input.top_k,
        )
        chunks = [_evidence_to_summary(ev) for ev in resp.evidences[: validated_input.top_k]]
        return SearchByOptionOutput(
            option_label=validated_input.option_label,
            chunks=chunks,
            total_returned=len(chunks),
        )


class SearchErrorCodeTool(BaseTool):
    """Real P0 tool ``TL-003 search_error_code`` with injection guard & exact metadata lookup."""

    tool_id = "TL-003"
    name = "search_error_code"
    priority = "P0"
    description = (
        "Tìm kiếm chính xác mã lỗi hệ thống, mã ngoại lệ Modbus/PROFIBUS/CAN, mã lỗi "
        "phần cứng hoặc thông báo syslog trong kho tri thức nội bộ."
    )
    timeout_s = 3.0
    input_model = SearchErrorCodeInput
    output_model = SearchErrorCodeOutput
    is_stub = False

    def __init__(self, engine: HybridRetrievalEngine | None) -> None:
        self.engine = engine

    @staticmethod
    def _validate_safe_input(text: str, field_name: str) -> str:
        cleaned = text.strip()
        if not cleaned:
            return ""
        if _SQL_INJECTION_TOKEN_RE.search(cleaned) or not _SAFE_ERROR_CODE_RE.match(cleaned):
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"Disallowed characters or SQL-injection pattern detected in {field_name!r}.",
            )
        return cleaned

    def execute(self, validated_input: SearchErrorCodeInput) -> SearchErrorCodeOutput:
        if self.engine is None:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SERVICE_UNAVAILABLE,
                "HybridRetrievalEngine is not initialized.",
            )

        safe_code = self._validate_safe_input(validated_input.error_code, "error_code")
        safe_proto = self._validate_safe_input(
            validated_input.protocol_or_vendor,
            "protocol_or_vendor",
        )

        res = self.engine.search_error_code(safe_code, protocol_or_vendor=safe_proto, top_k=5)
        normalized_codes = res.get("normalized_codes", [])
        canonical_code = (
            str(normalized_codes[0]).upper() if normalized_codes else safe_code.upper()
        )
        raw_hits: list[dict[str, Any]] = [
            {
                "chunk_id": str(h["chunk_id"]),
                "parent_id": str(h["parent_id"]),
                "section_path": str(h.get("section_path", "")),
                "page_start": h.get("page_start"),
                "error_codes": list(h.get("error_codes", [])),
                "protocols": list(h.get("protocols", [])),
                "text": sanitize_retrieved_text(str(h.get("content", "")), max_chars=1200),
            }
            for h in res.get("hits", [])
        ]

        match_source = str(res.get("match_source", "none"))
        exact_matches = raw_hits if match_source == "exact_metadata" else []
        fuzzy_matches = raw_hits if match_source == "bm25_fallback" else []

        if not exact_matches and not fuzzy_matches:
            raise ToolExecutionError(
                ToolErrorCode.ERR_NOT_FOUND,
                f"No matching documentation found for error_code={canonical_code!r}.",
            )

        return SearchErrorCodeOutput(
            normalized_code=canonical_code,
            exact_matches=exact_matches,
            fuzzy_matches=fuzzy_matches,
        )


class GetDocumentContextTool(BaseTool):
    """Real P0 tool ``TL-004 get_document_context`` expanding parent + ±window neighbors."""

    tool_id = "TL-004"
    name = "get_document_context"
    priority = "P0"
    description = (
        "Lấy toàn bộ Parent Chunk hoặc các đoạn liền kề (prev/next) xung quanh một "
        "chunk_id đã tìm thấy khi bằng chứng bị cắt cụt bảng hoặc công thức."
    )
    timeout_s = 2.0
    input_model = GetDocumentContextInput
    output_model = GetDocumentContextOutput
    is_stub = False

    def __init__(self, engine: HybridRetrievalEngine | None) -> None:
        self.engine = engine

    def execute(self, validated_input: GetDocumentContextInput) -> GetDocumentContextOutput:
        if self.engine is None:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SERVICE_UNAVAILABLE,
                "HybridRetrievalEngine is not initialized.",
            )

        ctx = self.engine.get_document_context(
            chunk_id=validated_input.chunk_id,
            window=validated_input.window,
            max_tokens=1500,
        )
        if not ctx.get("found"):
            raise ToolExecutionError(
                ToolErrorCode.ERR_NOT_FOUND,
                f"Chunk {validated_input.chunk_id!r} was not found in DocStore.",
            )

        expanded = sanitize_retrieved_text(str(ctx.get("context_text", "")), max_chars=5500)
        if not expanded:
            raise ToolExecutionError(
                ToolErrorCode.ERR_NOT_FOUND,
                f"Expanded context for chunk {validated_input.chunk_id!r} was empty.",
            )

        return GetDocumentContextOutput(
            parent_id=str(ctx["parent_id"]),
            section_path=str(ctx.get("section_path", "")),
            pages=str(ctx.get("page_range", "unknown")),
            expanded_text=expanded,
        )


def create_knowledge_tools(engine: HybridRetrievalEngine | None) -> list[BaseTool]:
    """Instantiate all 4 real P0 knowledge retrieval tools (``TL-001``..``TL-004``)."""
    return [
        SearchKnowledgeTool(engine),
        SearchByOptionTool(engine),
        SearchErrorCodeTool(engine),
        GetDocumentContextTool(engine),
    ]
