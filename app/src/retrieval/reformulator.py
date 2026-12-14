"""Conditional Adaptive Query Reformulator (M5-T01, FR-016, RAG_DESIGN.md §3.3).

Generates up to 2 concise bilingual (Vietnamese technical + English standard/entity)
search queries using the already-budgeted Main LLM (0 additional neural parameters)
strictly when initial Mandatory Retrieval returns weak evidence
(``max_rerank_score < 0.45``) and elapsed time allows (``elapsed < 8.0s``).

Design invariants:
- Exact prompt specification from ``docs/SYSTEM_PROMPT_SPEC.md §5``.
- Hard bounds: ``max_tokens = 96``, ``temperature = 0.0``, ``timeout_s = 4.0``, max 2 queries.
- Exception-safe: any timeout, HTTP/circuit failure, or malformed JSON degrades cleanly to
  an empty query list without crashing or raising exceptions.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.agents.llm_client import LocalLLMClient
from src.contracts.models import QuestionInput

DEFAULT_REFORMULATE_TIMEOUT_S = 4.0
DEFAULT_REFORMULATE_MAX_TOKENS = 96
DEFAULT_REFORMULATE_MAX_QUERIES = 2
DEFAULT_REFORMULATE_MAX_ENTITIES = 3
DEFAULT_REFORMULATE_QUERY_MAX_CHARS = 96
DEFAULT_REFORMULATE_ENTITY_MAX_CHARS = 32

# Verbatim prompt from docs/SYSTEM_PROMPT_SPEC.md §5
QUERY_REFORMULATION_SYSTEM_PROMPT = (
    "Truy xuất ban đầu chưa tìm được tài liệu đạt độ liên quan cao cho câu hỏi kỹ thuật sau.\n"
    "Hãy viết lại tối đa 02 truy vấn tìm kiếm ngắn gọn (1 truy vấn tiếng Việt kỹ thuật chuẩn, "
    "1 truy vấn tập trung thuật ngữ/chuẩn tiếng Anh hoặc mã thiết bị/giao thức) để tìm trong "
    "giáo trình Mạng truyền thông công nghiệp và tài liệu sửa chữa hệ thống.\n"
    "KHÔNG trả lời câu hỏi. Chỉ xuất JSON:\n"
    '{"queries": ["truy vấn 1", "truy vấn 2"], "target_entities": ["thực thể 1"]}'
)

QUERY_REFORMULATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "queries": {
            "type": "array",
            "items": {
                "type": "string",
                "minLength": 1,
                "maxLength": DEFAULT_REFORMULATE_QUERY_MAX_CHARS,
            },
            "minItems": 0,
            "maxItems": DEFAULT_REFORMULATE_MAX_QUERIES,
        },
        "target_entities": {
            "type": "array",
            "items": {
                "type": "string",
                "minLength": 1,
                "maxLength": DEFAULT_REFORMULATE_ENTITY_MAX_CHARS,
            },
            "minItems": 0,
            "maxItems": DEFAULT_REFORMULATE_MAX_ENTITIES,
        },
    },
    "required": ["queries", "target_entities"],
    "additionalProperties": False,
}

_MD_FENCE_RE = re.compile(r"^```(?:json|JSON)?\s*\n?(.*?)\n?\s*```$", flags=re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_WHITESPACE_RE = re.compile(r"\s+")
_QUERIES_ARRAY_START_RE = re.compile(r'"queries"\s*:\s*\[')
_ENTITIES_ARRAY_START_RE = re.compile(r'"target_entities"\s*:\s*\[')


class ReformulationResult(BaseModel):
    """Structured, exception-safe output returned by ``QueryReformulator``."""

    model_config = ConfigDict(extra="forbid")

    queries: list[str] = Field(default_factory=list)
    target_entities: list[str] = Field(default_factory=list)
    status: Literal["ok", "timeout", "error", "malformed", "skipped"] = "ok"
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    error_code: str | None = None


def build_reformulation_messages(question: QuestionInput) -> list[dict[str, str]]:
    """Build deterministic messages for conditional Query Reformulation (Spec §5)."""
    options_block = "\n".join(f"{opt.label.value}. {opt.text}" for opt in question.options)
    user_content = (
        f"Câu hỏi: {question.question_text}\n"
        f"Các phương án:\n{options_block}"
    )
    return [
        {"role": "system", "content": QUERY_REFORMULATION_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _clean_string_list(
    raw_items: Any,
    *,
    max_items: int,
    max_chars: int,
) -> list[str]:
    """Normalize, strip, length-cap, and case-insensitively deduplicate string lists."""
    if isinstance(raw_items, str):
        candidates: Sequence[Any] = [raw_items]
    elif isinstance(raw_items, list):
        candidates = raw_items
    else:
        return []

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        if not isinstance(item, str):
            continue
        text = _WHITESPACE_RE.sub(" ", item).strip()
        if not text:
            continue
        if len(text) > max_chars:
            text = text[:max_chars].rstrip()
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
        if len(cleaned) >= max_items:
            break
    return cleaned


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Safely parse a JSON object from raw, fenced, or slightly noisy LLM text."""
    text = raw_text.strip()
    if not text:
        return None

    fence_match = _MD_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()

    candidates: list[str] = [text]
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        sliced = text[first_brace : last_brace + 1]
        if sliced != text:
            candidates.append(sliced)

    for candidate in candidates:
        for attempt in (candidate, _TRAILING_COMMA_RE.sub(r"\1", candidate)):
            try:
                loaded = json.loads(attempt)
            except json.JSONDecodeError:
                continue
            if isinstance(loaded, dict):
                return loaded
    return None


def _decode_json_string_array_prefix(
    text: str,
    start_pos: int,
    *,
    require_closed: bool = False,
) -> tuple[list[str], bool]:
    """Decode complete JSON strings from an array starting right after '['.

    Returns ``(decoded_items, array_closed)``. Rejects non-string JSON elements.
    """
    decoder = json.JSONDecoder()
    items: list[str] = []
    idx = start_pos
    length = len(text)
    while idx < length:
        while idx < length and text[idx] in " \t\r\n,":
            idx += 1
        if idx >= length:
            break
        if text[idx] == "]":
            return items, True
        if text[idx] != '"':
            return [], False
        try:
            value, next_idx = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            # Truncated mid-string at max_tokens: keep already-completed strings if allowed.
            break
        if not isinstance(value, str):
            return [], False
        items.append(value)
        idx = next_idx
    if require_closed:
        return [], False
    return items, False


def _recover_truncated_reformulation(raw_text: str) -> tuple[list[str], list[str]] | None:
    """Recover completed ``queries`` when ``max_tokens`` truncates trailing JSON fields."""
    text = raw_text.strip()
    if not text:
        return None
    fence_match = _MD_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()
    if "{" not in text:
        return None
    q_match = _QUERIES_ARRAY_START_RE.search(text)
    if q_match is None:
        return None
    raw_queries, _ = _decode_json_string_array_prefix(text, q_match.end(), require_closed=False)
    if not raw_queries:
        return None
    raw_entities: list[str] = []
    e_match = _ENTITIES_ARRAY_START_RE.search(text, q_match.end())
    if e_match is not None:
        raw_entities, _ = _decode_json_string_array_prefix(
            text, e_match.end(), require_closed=False
        )
    return raw_queries, raw_entities


def parse_reformulation_response(
    raw_text: str,
    *,
    max_queries: int = DEFAULT_REFORMULATE_MAX_QUERIES,
    max_entities: int = DEFAULT_REFORMULATE_MAX_ENTITIES,
) -> tuple[list[str], list[str], bool]:
    """Parse ``{"queries": [...], "target_entities": [...]}`` safely without exceptions.

    Returns ``(queries, target_entities, parsed_ok)``.
    """
    obj = _extract_json_object(raw_text)
    if obj is not None:
        if "queries" not in obj:
            return [], [], False

        raw_queries = obj.get("queries")
        if not isinstance(raw_queries, list):
            return [], [], False

        queries = _clean_string_list(raw_queries, max_items=max(1, max_queries), max_chars=200)
        entities = _clean_string_list(
            obj.get("target_entities", []),
            max_items=max(1, max_entities),
            max_chars=100,
        )
        return queries, entities, True

    recovered = _recover_truncated_reformulation(raw_text)
    if recovered is None:
        return [], [], False
    rec_queries, rec_entities = recovered
    queries = _clean_string_list(rec_queries, max_items=max(1, max_queries), max_chars=200)
    if not queries:
        return [], [], False
    entities = _clean_string_list(rec_entities, max_items=max(1, max_entities), max_chars=100)
    return queries, entities, True


class QueryReformulator:
    """Conditional bilingual query reformulator reusing the local Main LLM (0 extra params)."""

    def __init__(
        self,
        llm_client: LocalLLMClient,
        *,
        timeout_s: float = DEFAULT_REFORMULATE_TIMEOUT_S,
        max_tokens: int = DEFAULT_REFORMULATE_MAX_TOKENS,
        temperature: float = 0.0,
        seed: int = 42,
        max_queries: int = DEFAULT_REFORMULATE_MAX_QUERIES,
    ) -> None:
        if timeout_s <= 0.0:
            raise ValueError("timeout_s must be > 0.0")
        if max_tokens < 16:
            raise ValueError("max_tokens must be >= 16")
        if max_queries < 1:
            raise ValueError("max_queries must be >= 1")

        self.llm_client = llm_client
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.max_queries = int(max_queries)

    def reformulate_safe(
        self,
        question: QuestionInput,
        *,
        timeout: float | None = None,
        max_queries: int | None = None,
    ) -> ReformulationResult:
        """Generate up to 2 supplemental search queries safely under a hard time cap."""
        t0 = time.perf_counter()
        effective_timeout = (
            min(self.timeout_s, float(timeout)) if timeout is not None else self.timeout_s
        )
        requested_max = (
            min(self.max_queries, int(max_queries))
            if max_queries is not None
            else self.max_queries
        )
        effective_max_queries = max(1, requested_max)

        if effective_timeout <= 0.0:
            return ReformulationResult(
                queries=[],
                target_entities=[],
                status="skipped",
                latency_ms=0.0,
                error_code="ERR_REFORMULATE_NO_BUDGET",
            )

        messages = build_reformulation_messages(question)
        try:
            response = self.llm_client.generate_safe(
                messages=messages,
                tools=None,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                seed=self.seed,
                logprobs=False,
                guided_json=QUERY_REFORMULATION_SCHEMA,
                timeout=effective_timeout,
            )
        except Exception:  # noqa: BLE001
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return ReformulationResult(
                queries=[],
                target_entities=[],
                status="error",
                latency_ms=elapsed_ms,
                error_code="ERR_REFORMULATE_EXCEPTION",
            )

        elapsed_ms = round(max(response.latency_ms, (time.perf_counter() - t0) * 1000.0), 3)
        if response.status != "ok":
            err_status: Literal["timeout", "error"] = (
                "timeout" if response.status == "timeout" else "error"
            )
            return ReformulationResult(
                queries=[],
                target_entities=[],
                status=err_status,
                latency_ms=elapsed_ms,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                error_code=response.error_code or f"ERR_REFORMULATE_{response.status.upper()}",
            )

        queries, target_entities, parsed_ok = parse_reformulation_response(
            response.content,
            max_queries=effective_max_queries,
        )
        if not parsed_ok:
            return ReformulationResult(
                queries=[],
                target_entities=[],
                status="malformed",
                latency_ms=elapsed_ms,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                error_code="ERR_REFORMULATE_MALFORMED_JSON",
            )

        return ReformulationResult(
            queries=queries,
            target_entities=target_entities,
            status="ok",
            latency_ms=elapsed_ms,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
        )
