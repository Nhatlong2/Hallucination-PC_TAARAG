"""Toggleable Per-Option Binary Decomposition for ``multi_choice`` (0 extra neural params).

Evaluates candidate options independently using ONLY:
  1. Original ``question_text``
  2. Single ``option_text`` (A/B/C/D label mapped strictly in Python code, never leaked in prompt)
  3. Sanitized shared RAG ``Evidence`` + ok ``ToolResult`` context with explicit IDs

Supports three modes (default ``"off"``):
- ``"off"``: Baseline pipeline unchanged (0 extra LLM calls).
- ``"full_independent"``: Evaluates every valid option independently (max 4 calls),
  constructs candidate set from grounded ``SUPPORTED`` verdicts, and falls back to the
  valid baseline set whenever empty, ungrounded, errored, or out of budget.
- ``"additive_only"``: Preserves all baseline labels and evaluates at most
  ``max_additive_checks`` (default 2) unselected options in deterministic order
  (prioritizing direct retrieval links, then lexical evidence overlap, then A-D),
  adding ONLY grounded ``SUPPORTED`` options.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.agents.llm_client import LocalLLMClient
from src.config.loader import LLMConfig, MultiChoiceBinaryDecompositionConfig
from src.contracts.models import (
    AnswerLabel,
    AnswerOption,
    Evidence,
    QuestionInput,
    QuestionType,
    ToolCall,
    ToolResult,
    canonicalize_answer_labels,
)
from src.fusion.decision_fusion import compute_tool_consistency
from src.orchestrator.budget import BudgetController
from src.retrieval.sanitizer import sanitize_retrieved_text

VerdictLabel = Literal["SUPPORTED", "REFUTED", "INSUFFICIENT", "ERROR"]
EvidenceSourceKind = Literal["rag_and_tool", "rag_only", "tool_only", "none"]

PER_OPTION_VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["SUPPORTED", "REFUTED", "INSUFFICIENT"],
        },
        "evidence_ids": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 6,
        },
    },
    "required": ["verdict", "evidence_ids"],
    "additionalProperties": False,
}

PER_OPTION_PROMPT_TEMPLATE = (
    "Đánh giá phương án theo đúng yêu cầu trong câu hỏi gốc.\n"
    "Câu hỏi gốc = {question_text}\n"
    "Căn cứ đã truy xuất hoặc tính được = {evidence_and_tool_results}\n\n"
    "Phương án cần chấm = {option_text}\n\n"
    "Trả SUPPORTED nếu phương án đáp ứng đúng phạm vi/tiêu chí yêu cầu trong câu hỏi gốc "
    "và căn cứ ủng hộ.\n"
    "Trả REFUTED nếu căn cứ cho thấy phương án sai hoặc không thuộc đúng tiêu chí "
    "câu hỏi yêu cầu.\n"
    "Trả INSUFFICIENT nếu căn cứ thiếu hoặc mâu thuẫn.\n"
    "Trả một object JSON gồm verdict và evidence_ids. Dùng ID có trong\n"
    "căn cứ đã cấp, hoặc [] khi không có căn cứ phù hợp."
)

_CALCULATION_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "safe_calculator",
        "unit_converter",
        "calculate_subnet",
        "check_same_subnet",
        "convert_number_base",
        "bitwise_calculator",
        "modbus_decoder",
    }
)

_DEPENDENT_OPTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:cả|ca)\s+(?:hai\s+)?(?:phương\s+án\s+|đáp\s+án\s+|câu\s+|ý\s+)?"
        r"[a-d]\s*(?:,|và|va|and|&|\+)\s*[a-d]\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*[a-d]\s*(?:,|và|va|and|&|\+)\s*[a-d]"
        r"(?:\s*(?:,|và|va|and|&|\+)\s*[a-d])*\s*(?:đều\s+(?:đúng|sai|chính\s+xác))?\.?\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:phương\s+án|đáp\s+án|câu|ý|lựa\s+chọn|options?)\s+"
        r"[a-d]\s*(?:,|và|va|and|&|\+)\s*[a-d]\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b[a-d]\s*(?:,|và|va|and)\s*[a-d]\s+đều\s+(?:đúng|sai|chính\s+xác)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:tất\s+cả|tat\s+ca)\s+(?:các\s+)?(?:phương\s+án|đáp\s+án|ý|câu|nhận\s+định|đều\s+đúng)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:không|khong)\s+có\s+(?:phương\s+án|đáp\s+án|câu)\s+nào",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:all|none)\s+of\s+the\s+above\b", re.IGNORECASE),
    re.compile(r"\bboth\s+[a-d]\s+and\s+[a-d]\b", re.IGNORECASE),
    re.compile(
        r"\b(?:như|trừ|ngoại\s+trừ|giống|khác)\s+(?:phương\s+án|đáp\s+án|câu)\s+[a-d]\b",
        re.IGNORECASE,
    ),
)

_COMPARATIVE_STEM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:phương\s+án|đáp\s+án|giao\s+thức|chuẩn|giải\s+pháp|lựa\s+chọn)\s+nào\s+"
        r"(?:sau\s+đây\s+)?(?:cao|thấp|lớn|nhỏ|nhanh|chậm|tốt|tối\s+ưu|ưu\s+tiên|phù\s+hợp)\s+nhất\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bso\s+với\s+các\s+(?:phương\s+án|đáp\s+án)\s+còn\s+lại\b", re.IGNORECASE),
    re.compile(
        r"\b(?:highest|lowest|fastest|slowest|best|most\s+suitable)\s+among\b",
        re.IGNORECASE,
    ),
)

_NEGATION_DECOMPOSITION_RISK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:ngoại\s+trừ|ngoai\s+tru|loại\s+trừ|loai\s+tru)\b", re.IGNORECASE),
    re.compile(r"\bexcept\b", re.IGNORECASE),
    re.compile(r"\btrừ\s+(?:trường\s+hợp|phương\s+án|đáp\s+án)\b", re.IGNORECASE),
    re.compile(r"\bkhông\s+thuộc\s+nhóm\b", re.IGNORECASE),
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]{2,}|[À-ỹ]{2,}", re.UNICODE)
_MD_FENCE_RE = re.compile(r"^```(?:json|JSON)?\s*\n?(.*?)\n?\s*```$", flags=re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


class OptionBinaryVerdict(BaseModel):
    """Structured per-option binary judgment record."""

    model_config = ConfigDict(extra="forbid")

    label: AnswerLabel
    verdict: VerdictLabel
    evidence_ids: list[str] = Field(default_factory=list)
    matched_evidence_ids: list[str] = Field(default_factory=list)
    invalid_evidence_ids: list[str] = Field(default_factory=list)
    grounded: bool = False
    llm_status: str = "ok"
    error_code: str | None = None
    rejection_reason: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)


class DecompositionResult(BaseModel):
    """Complete auditable outcome of Per-Option Binary Decomposition on one question."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    mode: Literal["off", "full_independent", "additive_only"]
    evaluated: bool = False
    applied: bool = False
    changed: bool = False
    skip_reason: str | None = None
    decision_reason: str = ""
    evidence_source_kind: EvidenceSourceKind = "none"
    available_evidence_ids: list[str] = Field(default_factory=list)
    baseline_labels: list[AnswerLabel] = Field(default_factory=list)
    proposed_labels: list[AnswerLabel] = Field(default_factory=list)
    final_labels: list[AnswerLabel] = Field(default_factory=list)
    checked_labels: list[AnswerLabel] = Field(default_factory=list)
    verdicts: list[OptionBinaryVerdict] = Field(default_factory=list)
    calls_made: int = Field(default=0, ge=0)
    prompt_tokens_added: int = Field(default=0, ge=0)
    completion_tokens_added: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    timed_out: bool = False
    backend_error: bool = False


_WINDOW_TOKEN_RE = re.compile(r"[0-9a-zA-ZÀ-ỹ_-]{2,}")
_WINDOW_STOPWORDS: frozenset[str] = frozenset(
    {
        "các",
        "của",
        "cho",
        "với",
        "trong",
        "theo",
        "một",
        "những",
        "được",
        "không",
        "khi",
        "nào",
        "như",
        "hay",
        "hoặc",
        "sau",
        "đây",
        "này",
        "phương",
        "án",
        "chọn",
        "tất",
        "cả",
        "nhận",
        "định",
        "đúng",
        "sai",
        "mô",
        "tả",
        "câu",
        "hỏi",
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "all",
    }
)


def _extract_focus_keywords(focus_text: str) -> list[str]:
    """Extract informative lowercase keywords for evidence window selection."""
    nfc = unicodedata.normalize("NFC", focus_text).lower()
    seen: set[str] = set()
    keywords: list[str] = []
    for tok in _WINDOW_TOKEN_RE.findall(nfc):
        cleaned = tok.strip("_-")
        if len(cleaned) < 2 or cleaned in _WINDOW_STOPWORDS or cleaned in seen:
            continue
        seen.add(cleaned)
        keywords.append(cleaned)
    return keywords


def _extract_relevant_evidence_text(
    raw_content: str,
    *,
    max_chars: int,
    focus_text: str | None = None,
) -> str:
    """Sanitize evidence and select the most relevant window instead of blind head-cutting."""
    if not raw_content:
        return ""
    # Always run full sanitization (injection/control-token stripping) without premature chop.
    cleaned = sanitize_retrieved_text(raw_content, max_chars=0)
    if not cleaned:
        return ""
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    if not focus_text or not focus_text.strip():
        return sanitize_retrieved_text(cleaned, max_chars=max_chars)

    keywords = _extract_focus_keywords(focus_text)
    if not keywords:
        return sanitize_retrieved_text(cleaned, max_chars=max_chars)

    # Preserve leading section breadcrumb (e.g. "[Chương 4: ...]") when present.
    header = ""
    body = cleaned
    first_nl = cleaned.find("\n")
    if first_nl > 0:
        first_line = cleaned[:first_nl].strip()
        if first_line.startswith("[") and first_line.endswith("]") and len(first_line) <= 180:
            header = first_line
            body = cleaned[first_nl + 1 :].lstrip()

    prefix_marker = "[...]\n"
    suffix_marker = "\n[...truncated]"
    header_overhead = (len(header) + 1) if header else 0
    body_budget = max_chars - header_overhead - len(prefix_marker) - len(suffix_marker)
    if body_budget < 200 or len(body) <= max_chars - header_overhead:
        return sanitize_retrieved_text(cleaned, max_chars=max_chars)

    body_lower = unicodedata.normalize("NFC", body).lower()
    # Collect exact keyword hit offsets (position, keyword_index, weight)
    hits: list[tuple[int, int, float]] = []
    for kw_idx, kw in enumerate(keywords):
        # Slightly boost alphanumeric/technical tokens (e.g. "ddl", "sd2", "4.1.8", "llc")
        weight = 1.5 if (any(ch.isdigit() for ch in kw) or kw.isascii()) else 1.0
        start_pos = 0
        while True:
            pos = body_lower.find(kw, start_pos)
            if pos == -1:
                break
            hits.append((pos, kw_idx, weight))
            start_pos = pos + len(kw)

    if not hits:
        return sanitize_retrieved_text(cleaned, max_chars=max_chars)

    # Candidate window starts: head (0), tail, and windows anchored around hit clusters.
    max_start = max(0, len(body) - body_budget)
    cand_starts: set[int] = {0, max_start}
    for pos, _, _ in hits:
        cand_starts.add(max(0, min(max_start, pos - body_budget // 4)))
        cand_starts.add(max(0, min(max_start, pos - body_budget // 2)))

    best_start = 0
    best_score: tuple[int, float, int] = (-1, -1.0, 0)
    for win_start in sorted(cand_starts):
        win_end = win_start + body_budget
        seen_kw: set[int] = set()
        total_weight = 0.0
        for pos, kw_idx, weight in hits:
            if win_start <= pos < win_end:
                seen_kw.add(kw_idx)
                total_weight += weight
        # Prefer maximum distinct matched keywords, then weighted hit density, then earlier offset.
        score = (len(seen_kw), total_weight, -win_start)
        if score > best_score:
            best_score = score
            best_start = win_start

    win_start = best_start
    win_end = min(len(body), win_start + body_budget)

    # Snap slice boundaries cleanly to paragraph/word boundaries when trimming.
    if win_start > 0:
        nl_pos = body.find("\n", win_start, min(len(body), win_start + 80))
        sp_pos = body.find(" ", win_start, min(len(body), win_start + 40))
        if nl_pos != -1 and nl_pos < win_end - 80:
            win_start = nl_pos + 1
        elif sp_pos != -1 and sp_pos < win_end - 40:
            win_start = sp_pos + 1

    if win_end < len(body):
        sp_end = body.rfind(" ", win_start + (win_end - win_start) // 2, win_end)
        if sp_end != -1:
            win_end = sp_end

    snippet = body[win_start:win_end].strip()
    if not snippet:
        return sanitize_retrieved_text(cleaned, max_chars=max_chars)

    parts: list[str] = []
    if header:
        parts.append(header)
    if win_start > 0:
        snippet = f"{prefix_marker}{snippet}"
    if win_end < len(body):
        snippet = f"{snippet}{suffix_marker}"
    parts.append(snippet)
    out = "\n".join(parts)
    if len(out) > max_chars:
        return sanitize_retrieved_text(out, max_chars=max_chars)
    return out


def build_shared_context_block(
    evidences: Sequence[Evidence],
    tool_history: Sequence[tuple[ToolCall, ToolResult]],
    *,
    max_evidence_items: int = 5,
    max_chars_per_evidence: int = 1200,
    max_chars_per_tool: int = 500,
    focus_text: str | None = None,
) -> tuple[str, list[str], EvidenceSourceKind]:
    """Build sanitized shared evidence + tool context with explicit groundable IDs."""
    blocks: list[str] = []
    valid_ids: list[str] = []
    seen_ids: set[str] = set()
    has_rag = False
    has_tool = False

    def _register_id(eid: str) -> None:
        clean = eid.strip()
        if clean and clean not in seen_ids:
            seen_ids.add(clean)
            valid_ids.append(clean)

    for ev in list(evidences)[:max_evidence_items]:
        text = _extract_relevant_evidence_text(
            ev.content,
            max_chars=max_chars_per_evidence,
            focus_text=focus_text,
        )
        if not text:
            continue
        has_rag = True
        primary_id = ev.evidence_id.strip() or ev.chunk_id.strip()
        _register_id(primary_id)
        if ev.chunk_id.strip():
            _register_id(ev.chunk_id.strip())
        header = f"[{primary_id}] ({ev.source_title}, {ev.page_range})"
        blocks.append(f"{header}\n{text}")

    tool_idx = 0
    for call, res in tool_history:
        if call.tool_name in {"submit_answer", "__malformed__"}:
            continue
        if res.status != "ok" or not isinstance(res.data, dict):
            continue
        tool_idx += 1
        has_tool = True
        tid = f"TOOL-{tool_idx:02d}"
        _register_id(tid)
        if call.call_id.strip():
            _register_id(call.call_id.strip())
        rendered = sanitize_retrieved_text(
            json.dumps(res.data, ensure_ascii=False),
            max_chars=max_chars_per_tool,
        )
        blocks.append(f"[{tid}] (tool={call.tool_name}, status=ok)\n{rendered}")

    if has_rag and has_tool:
        kind: EvidenceSourceKind = "rag_and_tool"
    elif has_rag:
        kind = "rag_only"
    elif has_tool:
        kind = "tool_only"
    else:
        kind = "none"

    if not blocks:
        return "(Không có bằng chứng truy xuất hoặc kết quả công cụ)", valid_ids, kind
    return "\n\n".join(blocks), valid_ids, kind


def check_decomposition_eligibility(
    question: QuestionInput,
    baseline_candidates: Sequence[AnswerLabel],
    evidences: Sequence[Evidence],
    tool_history: Sequence[tuple[ToolCall, ToolResult]],
    *,
    mode: Literal["off", "full_independent", "additive_only"],
    valid_context_ids: Sequence[str],
    require_valid_evidence_id: bool = True,
) -> tuple[bool, str | None]:
    """Gate whether Per-Option Binary Decomposition may safely run on ``question``."""
    if mode == "off":
        return False, "mode_off"
    if question.question_type != QuestionType.MULTI_CHOICE:
        return False, "not_multi_choice"
    baseline = canonicalize_answer_labels(baseline_candidates)
    if not baseline:
        return False, "no_baseline_candidate"

    # Reject cross-option dependent or meta-options ("A và C", "Tất cả các phương án", ...)
    for opt in question.options:
        for pat in _DEPENDENT_OPTION_PATTERNS:
            if pat.search(opt.text):
                return False, "dependent_or_meta_options"

    # Reject comparative stems requiring pairwise option comparison
    for pat in _COMPARATIVE_STEM_PATTERNS:
        if pat.search(question.question_text):
            return False, "comparative_question"

    # Skip exception / exclusion negation stems whose meaning breaks under decomposition
    for pat in _NEGATION_DECOMPOSITION_RISK_PATTERNS:
        if pat.search(question.question_text):
            return False, "negation_decomposition_risk"

    # Skip if a deterministic calculation tool already decisively resolved options
    has_ok_calc_tool = any(
        call.tool_name in _CALCULATION_TOOL_NAMES and res.status == "ok"
        for call, res in tool_history
    )
    if has_ok_calc_tool:
        tool_scores = compute_tool_consistency(question, tool_history)
        if tool_scores and max(tool_scores.values(), default=0.0) >= 0.99:
            return False, "tool_decided_calculation"

    if mode == "additive_only":
        valid_set = {opt.label for opt in question.options}
        if set(baseline) >= valid_set:
            return False, "all_options_already_selected"

    if require_valid_evidence_id and not valid_context_ids:
        return False, "no_grounded_evidence"

    return True, None


def rank_unselected_options_deterministic(
    question: QuestionInput,
    baseline_set: set[AnswerLabel],
    evidences: Sequence[Evidence],
) -> list[AnswerOption]:
    """Deterministically rank unselected options by direct retrieval link, overlap, then A-D."""
    unselected = [
        opt
        for opt in sorted(question.options, key=lambda o: o.label.value)
        if opt.label not in baseline_set
    ]
    if not unselected:
        return []

    ev_corpus_tokens: set[str] = set()
    for ev in evidences:
        ev_corpus_tokens.update(tok.lower() for tok in _TOKEN_RE.findall(ev.content))

    def _priority_key(opt: AnswerOption) -> tuple[int, float, float, str]:
        linked_scores = [ev.rerank_score for ev in evidences if opt.label in ev.linked_options]
        has_direct_link = 1 if linked_scores else 0
        max_linked_score = max(linked_scores, default=0.0)
        opt_tokens = {tok.lower() for tok in _TOKEN_RE.findall(opt.text)}
        overlap = (
            len(opt_tokens & ev_corpus_tokens) / max(1, len(opt_tokens))
            if opt_tokens and ev_corpus_tokens
            else 0.0
        )
        # Higher priority first -> negate numeric metrics; tie-break alphabetically A < B < C < D
        return (-has_direct_link, -round(max_linked_score, 6), -round(overlap, 6), opt.label.value)

    return sorted(unselected, key=_priority_key)


def build_option_evaluation_prompt(
    *,
    question_text: str,
    option_text: str,
    evidence_and_tool_results: str,
) -> list[dict[str, str]]:
    """Build the strictly 3-input prompt for one independent option evaluation."""
    content = PER_OPTION_PROMPT_TEMPLATE.format(
        question_text=question_text.strip(),
        option_text=option_text.strip(),
        evidence_and_tool_results=evidence_and_tool_results,
    )
    return [{"role": "user", "content": content}]


def parse_and_validate_option_verdict(
    raw_content: str | None,
    *,
    label: AnswerLabel,
    valid_ids: set[str],
    require_valid_evidence_id: bool = True,
    latency_ms: float = 0.0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> OptionBinaryVerdict:
    """Parse and strictly validate ``{"verdict": ..., "evidence_ids": [...]}`` against valid IDs."""
    if raw_content is None or not raw_content.strip():
        return OptionBinaryVerdict(
            label=label,
            verdict="ERROR",
            grounded=False,
            llm_status="ok",
            rejection_reason="empty_response",
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    cleaned = _THINK_BLOCK_RE.sub("", raw_content).strip()
    fence = _MD_FENCE_RE.match(cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        return OptionBinaryVerdict(
            label=label,
            verdict="ERROR",
            grounded=False,
            llm_status="ok",
            rejection_reason="malformed_json",
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    if not isinstance(obj, dict):
        return OptionBinaryVerdict(
            label=label,
            verdict="ERROR",
            grounded=False,
            llm_status="ok",
            rejection_reason="non_object_json",
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    allowed_keys = {"verdict", "evidence_ids"}
    if set(obj.keys()) != allowed_keys:
        return OptionBinaryVerdict(
            label=label,
            verdict="ERROR",
            grounded=False,
            llm_status="ok",
            rejection_reason="invalid_schema_keys",
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    raw_verdict = obj.get("verdict")
    raw_eids = obj.get("evidence_ids")
    if raw_verdict not in {"SUPPORTED", "REFUTED", "INSUFFICIENT"}:
        return OptionBinaryVerdict(
            label=label,
            verdict="ERROR",
            grounded=False,
            llm_status="ok",
            rejection_reason="invalid_verdict_enum",
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    if not isinstance(raw_eids, list) or not all(isinstance(item, str) for item in raw_eids):
        return OptionBinaryVerdict(
            label=label,
            verdict="ERROR",
            grounded=False,
            llm_status="ok",
            rejection_reason="invalid_evidence_ids_type",
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    norm_eids = list(dict.fromkeys(item.strip() for item in raw_eids if item.strip()))
    matched = [eid for eid in norm_eids if eid in valid_ids]
    invalid = [eid for eid in norm_eids if eid not in valid_ids]

    verdict_typed: VerdictLabel = raw_verdict
    grounded = False
    rejection_reason: str | None = None

    if verdict_typed == "SUPPORTED":
        if not require_valid_evidence_id:
            grounded = len(invalid) == 0
            if not grounded:
                rejection_reason = "hallucinated_evidence_id"
        elif matched and not invalid:
            grounded = True
        elif invalid:
            rejection_reason = "hallucinated_evidence_id"
        else:
            rejection_reason = "missing_evidence_id_for_supported"
    else:
        grounded = len(invalid) == 0
        if invalid:
            rejection_reason = "hallucinated_evidence_id"

    return OptionBinaryVerdict(
        label=label,
        verdict=verdict_typed,
        evidence_ids=norm_eids,
        matched_evidence_ids=matched,
        invalid_evidence_ids=invalid,
        grounded=grounded,
        llm_status="ok",
        rejection_reason=rejection_reason,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


class PerOptionBinaryDecomposer:
    """Budget-aware per-option evaluator for ``multi_choice`` refinement."""

    def __init__(
        self,
        llm_client: LocalLLMClient,
        *,
        config: MultiChoiceBinaryDecompositionConfig,
        llm_config: LLMConfig | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.llm_client = llm_client
        self.config = config
        self.llm_config = llm_config or LLMConfig()
        self._clock = clock

    def _compute_per_attempt_timeout(self, budget: BudgetController) -> float | None:
        """Reserve validation margin + retry/backoff time before issuing one option call."""
        avail_s = budget.remaining_hard_s() - self.config.reserve_validation_margin_s
        if avail_s < self.config.min_budget_per_option_s:
            return None
        max_retries = max(0, int(getattr(self.llm_client, "max_retries", 0) or 0))
        backoff_s = max(0.0, float(getattr(self.llm_client, "retry_backoff_s", 0.0) or 0.0))
        worst_backoff = max_retries * backoff_s
        attempts = max_retries + 1
        budgeted = (avail_s - worst_backoff) / attempts
        if budgeted < 0.5:
            return None
        return min(float(self.config.request_timeout_s), budgeted)

    def _can_run_in_parallel(
        self, targets: Sequence[AnswerOption], budget: BudgetController
    ) -> bool:
        # Keep ordered admission when the breaker is recovering or the budget is
        # already tight even for the serial path without retries.
        breaker = getattr(self.llm_client, "circuit_breaker", None)
        serial_window_s = len(targets) * self.config.request_timeout_s
        return (
            self.config.parallel_options
            and len(targets) > 1
            and self.llm_config.temperature == 0.0
            and getattr(breaker, "state", "closed") == "closed"
            and budget.remaining_hard_s()
            >= self.config.reserve_validation_margin_s + serial_window_s
        )

    def _evaluate_option(
        self,
        option: AnswerOption,
        *,
        question_text: str,
        context_text: str,
        valid_ids: set[str],
        budget: BudgetController,
    ) -> OptionBinaryVerdict | None:
        per_attempt_timeout = self._compute_per_attempt_timeout(budget)
        if per_attempt_timeout is None:
            return None
        messages = build_option_evaluation_prompt(
            question_text=question_text,
            option_text=option.text,
            evidence_and_tool_results=context_text,
        )
        t_call = self._clock()
        resp = self.llm_client.generate_safe(
            messages=messages,
            tools=None,
            max_tokens=self.config.max_tokens_per_option,
            temperature=self.llm_config.temperature,
            seed=self.llm_config.seed,
            logprobs=False,
            guided_json=PER_OPTION_VERDICT_SCHEMA,
            timeout=per_attempt_timeout,
        )
        call_ms = round(max(resp.latency_ms, (self._clock() - t_call) * 1000.0), 3)
        if resp.status != "ok":
            return OptionBinaryVerdict(
                label=option.label,
                verdict="ERROR",
                grounded=False,
                llm_status=resp.status,
                error_code=resp.error_code,
                rejection_reason=f"llm_{resp.status}",
                latency_ms=call_ms,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
            )
        return parse_and_validate_option_verdict(
            resp.content,
            label=option.label,
            valid_ids=valid_ids,
            require_valid_evidence_id=self.config.require_valid_evidence_id,
            latency_ms=call_ms,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        )

    def refine(
        self,
        *,
        question: QuestionInput,
        baseline_candidates: Sequence[AnswerLabel],
        evidences: Sequence[Evidence],
        tool_history: Sequence[tuple[ToolCall, ToolResult]],
        budget: BudgetController,
    ) -> DecompositionResult:
        """Evaluate eligible ``multi_choice`` options within remaining ``budget``."""
        mode = self.config.mode
        baseline = canonicalize_answer_labels(baseline_candidates)
        focus_text = "\n".join(
            [question.question_text, *(opt.text for opt in question.options)]
        )
        context_text, valid_ids_list, source_kind = build_shared_context_block(
            evidences,
            tool_history,
            focus_text=focus_text,
        )
        valid_ids_set = set(valid_ids_list)

        eligible, skip_reason = check_decomposition_eligibility(
            question,
            baseline,
            evidences,
            tool_history,
            mode=mode,
            valid_context_ids=valid_ids_list,
            require_valid_evidence_id=self.config.require_valid_evidence_id,
        )
        if not eligible:
            return DecompositionResult(
                question_id=question.question_id,
                mode=mode,
                evaluated=False,
                applied=False,
                changed=False,
                skip_reason=skip_reason,
                decision_reason=f"skipped:{skip_reason}",
                evidence_source_kind=source_kind,
                available_evidence_ids=valid_ids_list,
                baseline_labels=baseline,
                proposed_labels=baseline,
                final_labels=baseline,
            )

        if mode == "full_independent":
            targets = sorted(question.options, key=lambda o: o.label.value)
        else:
            targets = rank_unselected_options_deterministic(
                question, set(baseline), evidences
            )[: self.config.max_additive_checks]

        if not targets:
            return DecompositionResult(
                question_id=question.question_id,
                mode=mode,
                evaluated=False,
                applied=False,
                changed=False,
                skip_reason="no_target_options",
                decision_reason="skipped:no_target_options",
                evidence_source_kind=source_kind,
                available_evidence_ids=valid_ids_list,
                baseline_labels=baseline,
                proposed_labels=baseline,
                final_labels=baseline,
            )

        t0 = self._clock()
        verdicts: list[OptionBinaryVerdict] = []
        checked_labels: list[AnswerLabel] = []
        timed_out = False
        backend_error = False
        schema_error = False

        evaluate = partial(
            self._evaluate_option,
            question_text=question.question_text,
            context_text=context_text,
            valid_ids=valid_ids_set,
            budget=budget,
        )
        futures: list[Future[OptionBinaryVerdict | None]] = []
        with ExitStack() as resources:
            if self._can_run_in_parallel(targets, budget):
                executor = ThreadPoolExecutor(max_workers=len(targets))
                resources.callback(executor.shutdown, wait=False, cancel_futures=True)
                futures = [executor.submit(evaluate, opt) for opt in targets]

            for idx, opt in enumerate(targets):
                if futures:
                    remaining = budget.remaining_hard_s() - self.config.reserve_validation_margin_s
                    if remaining <= 0.0:
                        timed_out = True
                        break
                    try:
                        parsed = futures[idx].result(timeout=remaining)
                    except TimeoutError:
                        timed_out = True
                        break
                    if budget.remaining_hard_s() <= self.config.reserve_validation_margin_s:
                        timed_out = True
                        break
                else:
                    parsed = evaluate(opt)
                if parsed is None:
                    timed_out = True
                    break
                checked_labels.append(opt.label)
                verdicts.append(parsed)
                if parsed.verdict == "ERROR":
                    timed_out = parsed.llm_status == "timeout"
                    backend_error = parsed.llm_status not in {"ok", "timeout"}
                    schema_error = parsed.llm_status == "ok"
                    break

        calls_made = len(verdicts)
        prompt_tokens_added = sum(verdict.prompt_tokens for verdict in verdicts)
        completion_tokens_added = sum(verdict.completion_tokens for verdict in verdicts)
        # Keep only the ordered prefix through the first error in the decision.
        # Account for calls that also started in parallel and any known usage.
        for future in futures[len(verdicts) :]:
            if future.cancelled():
                continue
            if not future.done() or future.exception() is not None:
                calls_made += 1
            elif (extra := future.result()) is not None:
                calls_made += 1
                prompt_tokens_added += extra.prompt_tokens
                completion_tokens_added += extra.completion_tokens

        total_ms = round(max(0.0, (self._clock() - t0) * 1000.0), 3)
        supported_grounded = [
            v.label for v in verdicts if v.verdict == "SUPPORTED" and v.grounded
        ]

        # Decide final label set with strict fail-closed preservation of baseline
        if timed_out or backend_error or schema_error:
            reason = (
                "timeout_preserved_baseline"
                if timed_out
                else (
                    "backend_error_preserved_baseline"
                    if backend_error
                    else "invalid_output_preserved_baseline"
                )
            )
            return DecompositionResult(
                question_id=question.question_id,
                mode=mode,
                evaluated=calls_made > 0,
                applied=False,
                changed=False,
                skip_reason="insufficient_budget" if (timed_out and calls_made == 0) else None,
                decision_reason=reason,
                evidence_source_kind=source_kind,
                available_evidence_ids=valid_ids_list,
                baseline_labels=baseline,
                proposed_labels=baseline,
                final_labels=baseline,
                checked_labels=checked_labels,
                verdicts=verdicts,
                calls_made=calls_made,
                prompt_tokens_added=prompt_tokens_added,
                completion_tokens_added=completion_tokens_added,
                latency_ms=total_ms,
                timed_out=timed_out,
                backend_error=backend_error,
            )

        if mode == "full_independent":
            if len(verdicts) < len(targets):
                proposed = baseline
                final_labels = baseline
                applied = False
                reason = "incomplete_verdicts_preserved_baseline"
            elif not supported_grounded:
                proposed = []
                final_labels = baseline
                applied = False
                reason = "empty_grounded_supported_preserved_baseline"
            else:
                proposed = canonicalize_answer_labels(supported_grounded)
                final_labels = proposed
                applied = True
                reason = (
                    "full_independent_updated"
                    if final_labels != baseline
                    else "full_independent_matched_baseline"
                )
        else:
            # additive_only: keep every baseline label and add ONLY grounded SUPPORTED labels
            proposed = canonicalize_answer_labels([*baseline, *supported_grounded])
            final_labels = proposed
            applied = True
            reason = (
                "additive_only_added_labels"
                if final_labels != baseline
                else "additive_only_kept_baseline"
            )

        return DecompositionResult(
            question_id=question.question_id,
            mode=mode,
            evaluated=True,
            applied=applied,
            changed=(final_labels != baseline),
            decision_reason=reason,
            evidence_source_kind=source_kind,
            available_evidence_ids=valid_ids_list,
            baseline_labels=baseline,
            proposed_labels=proposed,
            final_labels=final_labels,
            checked_labels=checked_labels,
            verdicts=verdicts,
            calls_made=calls_made,
            prompt_tokens_added=prompt_tokens_added,
            completion_tokens_added=completion_tokens_added,
            latency_ms=total_ms,
            timed_out=False,
            backend_error=False,
        )
