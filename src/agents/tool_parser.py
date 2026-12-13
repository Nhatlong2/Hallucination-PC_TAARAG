"""4-Tier Deterministic Tool-Call & Final-Answer Fallback Parser (M3-T03, ADR-005).

Implements ``docs/SYSTEM_PROMPT_SPEC.md §6.1`` using pure Python stdlib ``json`` and
``re`` (zero ``eval`` / ``ast.literal_eval`` on untrusted LLM outputs):
- **Tier 1**: Native OpenAI-compatible ``response.tool_calls[0]`` (vLLM Hermes / llama-server).
- **Tier 2**: Manual ``<tool_call>...</tool_call>`` block extraction with conservative JSON repair.
- **Tier 3**: Last valid JSON object (raw or fenced) containing ``{"name":..., "arguments":...}``
  or ``{"answer": "A|B|C|D"}``.
- **Tier 4**: Structured ``MALFORMED_OUTPUT`` signal for bounded retry / Force Finalize.

Strips echoed ``<retrieved_evidence>...</retrieved_evidence>`` blocks before parsing
so passive retrieved content can never trigger a spurious tool call.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Set as AbstractSet
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.adapters.btc_io import normalize_answer_labels
from src.agents.llm_client import LLMResponse
from src.agents.prompt_builder import MALFORMED_PLACEHOLDER_TOOL_NAME
from src.contracts.models import AnswerLabel, QuestionType, ToolCall
from src.tools.base import ToolErrorCode
from src.tools.executor import compute_args_hash
from src.tools.schemas import SubmitAnswerInput

_EVIDENCE_BLOCK_RE = re.compile(
    r"<\s*retrieved_evidence\b[^>]*>.*?<\s*/\s*retrieved_evidence\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_TOOL_CALL_CLOSED_RE = re.compile(
    r"<\s*tool_call\s*>\s*(.*?)\s*<\s*/\s*tool_call\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_TOOL_CALL_UNCLOSED_RE = re.compile(
    r"<\s*tool_call\s*>\s*(\{.*)",
    flags=re.IGNORECASE | re.DOTALL,
)
_MD_FENCE_RE = re.compile(
    r"^```(?:json|JSON)?\s*\n?(.*?)\n?\s*```$",
    flags=re.DOTALL,
)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_TRAILING_COMMA_END_RE = re.compile(r",\s*$")
_SINGLE_QUOTED_STR_RE = re.compile(r"'([^'\"\\]*)'")
_VALID_ANSWER_SET: frozenset[str] = frozenset({"A", "B", "C", "D"})


class ParsedAction(BaseModel):
    """Normalized action parsed from one Main Agent ``LLMResponse``."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["TOOL_CALL", "FINAL_SUBMISSION", "BLOCKED_TOOL", "MALFORMED_OUTPUT"]
    tier_used: int = Field(default=4, ge=1, le=4)
    tool_call: ToolCall | None = None
    tool_name: str | None = None
    answer: AnswerLabel | None = None
    answers: list[AnswerLabel] = Field(default_factory=list)
    rationale: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    raw_text: str = ""

    def to_placeholder_call(self, step_index: int) -> ToolCall:
        """Build an audit-safe placeholder ``ToolCall`` for error/blocked history logging."""
        if self.tool_call is not None:
            return self.tool_call
        name = (
            self.tool_name
            if self.kind == "BLOCKED_TOOL" and self.tool_name
            else MALFORMED_PLACEHOLDER_TOOL_NAME
        )
        args = {"raw_snippet": self.raw_text[:200]} if self.raw_text else {}
        return ToolCall(
            call_id=f"err_{step_index}_{uuid.uuid4().hex[:6]}",
            tool_id="BLOCKED" if self.kind == "BLOCKED_TOOL" else "MALFORMED",
            tool_name=name,
            arguments=args,
            args_hash=compute_args_hash(name, args),
            step_index=step_index,
        )


def _strip_markdown_fence(raw: str) -> str:
    text = raw.strip()
    match = _MD_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def _count_unquoted_braces(text: str) -> tuple[int, int]:
    opens = 0
    closes = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            opens += 1
        elif ch == "}":
            closes += 1
    return opens, closes


def _try_json_dict(text: str) -> dict[str, Any] | None:
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        return None
    return loaded if isinstance(loaded, dict) else None


def safe_json_repair_and_load(raw_json: str) -> dict[str, Any] | None:
    """Deterministically repair minor SLM 4B JSON defects and parse into a ``dict``.

    Handles:
    - Markdown code fences (```` ```json ... ``` ````)
    - Trailing commas before ``}`` or ``]``
    - Up to 2 missing closing ``}`` braces (e.g. ``{"name":"x","arguments":{"a":1,}``)
    - Simple single-quoted JSON keys/values when strict JSON fails
    Never uses ``eval`` or ``ast.literal_eval``, and never invents missing values.
    """
    if not raw_json or not raw_json.strip():
        return None

    candidate = _strip_markdown_fence(raw_json)
    if not candidate:
        return None

    # 1. Exact strict JSON
    parsed = _try_json_dict(candidate)
    if parsed is not None:
        return parsed

    # 2. Trailing comma removal + bounded missing closing-brace balancing
    repaired = _TRAILING_COMMA_RE.sub(r"\1", candidate)
    repaired = _TRAILING_COMMA_END_RE.sub("", repaired).strip()
    parsed = _try_json_dict(repaired)
    if parsed is not None:
        return parsed

    opens, closes = _count_unquoted_braces(repaired)
    if 0 < (opens - closes) <= 2:
        balanced = repaired + ("}" * (opens - closes))
        balanced = _TRAILING_COMMA_RE.sub(r"\1", balanced)
        parsed = _try_json_dict(balanced)
        if parsed is not None:
            return parsed

    # 3. Light single-quote normalization when no double-quote conflict exists
    if "'" in repaired:
        dq_candidate = _SINGLE_QUOTED_STR_RE.sub(r'"\1"', repaired)
        dq_candidate = _TRAILING_COMMA_RE.sub(r"\1", dq_candidate)
        parsed = _try_json_dict(dq_candidate)
        if parsed is not None:
            return parsed
        opens2, closes2 = _count_unquoted_braces(dq_candidate)
        if 0 < (opens2 - closes2) <= 2:
            balanced2 = _TRAILING_COMMA_RE.sub(r"\1", dq_candidate + ("}" * (opens2 - closes2)))
            parsed = _try_json_dict(balanced2)
            if parsed is not None:
                return parsed

    return None


def _strip_echoed_evidence(raw: str) -> str:
    """Remove echoed ``<retrieved_evidence>`` blocks so passive evidence is never parsed."""
    return _EVIDENCE_BLOCK_RE.sub(" ", raw)


def extract_last_json_object(raw: str) -> dict[str, Any] | None:
    """Extract and parse the last valid JSON object from ``raw`` text (including fenced blocks)."""
    cleaned = _strip_echoed_evidence(raw)
    if not cleaned.strip():
        return None

    candidates: list[str] = []

    # Check fenced JSON blocks first (last block wins if multiple)
    fence_pat = re.compile(r"```(?:json|JSON)?\s*(\{.*?\})\s*```", flags=re.DOTALL)
    for fence_match in fence_pat.finditer(cleaned):
        candidates.append(fence_match.group(1))

    # Scan top-level balanced {...} spans (also capture final unclosed '{...' for minor repair)
    stack_starts: list[int] = []
    in_string = False
    escaped = False
    for idx, ch in enumerate(cleaned):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            stack_starts.append(idx)
        elif ch == "}":
            if stack_starts:
                start_idx = stack_starts.pop()
                if not stack_starts:
                    candidates.append(cleaned[start_idx : idx + 1])

    if stack_starts:
        # Unclosed outer brace (e.g., missing single trailing '}')
        candidates.append(cleaned[stack_starts[0] :])

    for snippet in reversed(candidates):
        obj = safe_json_repair_and_load(snippet)
        if obj is not None:
            return obj
    return None


def _validate_and_wrap_tool_call(
    raw_name: Any,
    raw_args: Any,
    allowlist: AbstractSet[str],
    *,
    step_index: int,
    tier_used: int,
    call_id: str | None = None,
    raw_text: str = "",
) -> ParsedAction:
    name = str(raw_name or "").strip()
    if not name:
        return ParsedAction(
            kind="MALFORMED_OUTPUT",
            tier_used=tier_used,
            error_code="MALFORMED_OUTPUT",
            error_message="Tool call missing function name.",
            raw_text=raw_text,
        )

    # Allowlist check MUST run before argument/tool execution (CON-011 / TC-INT-003)
    if name not in allowlist:
        return ParsedAction(
            kind="BLOCKED_TOOL",
            tier_used=tier_used,
            tool_name=name,
            error_code=ToolErrorCode.ERR_SECURITY_BLOCKED.value,
            error_message=f"Tool {name!r} is outside the active allowlist (CON-011).",
            raw_text=raw_text,
        )

    parsed_args: dict[str, Any] | None
    if isinstance(raw_args, dict):
        parsed_args = raw_args
    elif raw_args is None or (isinstance(raw_args, str) and not raw_args.strip()):
        parsed_args = {}
    elif isinstance(raw_args, str):
        parsed_args = safe_json_repair_and_load(raw_args)
    else:
        parsed_args = None

    if parsed_args is None:
        return ParsedAction(
            kind="MALFORMED_OUTPUT",
            tier_used=tier_used,
            tool_name=name,
            error_code=ToolErrorCode.ERR_INVALID_ARGS.value,
            error_message=f"Could not parse valid JSON arguments for tool {name!r}.",
            raw_text=raw_text,
        )

    resolved_call_id = call_id or f"call_{step_index}_{uuid.uuid4().hex[:8]}"
    tool_call = ToolCall(
        call_id=resolved_call_id,
        tool_id="ALLOWLISTED",
        tool_name=name,
        arguments=parsed_args,
        args_hash=compute_args_hash(name, parsed_args),
        step_index=step_index,
    )

    # Terminal submission tool: MUST pass full SubmitAnswerInput validation (TL-021)
    if name == "submit_answer":
        try:
            validated_sub = SubmitAnswerInput.model_validate(parsed_args)
        except ValidationError as exc:
            first_err = exc.errors()[0] if exc.errors() else {"msg": str(exc)}
            loc = ".".join(str(part) for part in first_err.get("loc", ()))
            detail = f"{loc}: {first_err.get('msg')}" if loc else str(first_err.get("msg"))
            return ParsedAction(
                kind="MALFORMED_OUTPUT",
                tier_used=tier_used,
                tool_name=name,
                error_code=ToolErrorCode.ERR_INVALID_ARGS.value,
                error_message=f"submit_answer failed schema validation: {detail}",
                raw_text=raw_text,
            )

        normalized_payload = validated_sub.model_dump(exclude_none=True)
        validated_call = ToolCall(
            call_id=resolved_call_id,
            tool_id="TL-021",
            tool_name=name,
            arguments=normalized_payload,
            args_hash=compute_args_hash(name, normalized_payload),
            step_index=step_index,
        )
        assert validated_sub.answer is not None
        sub_answers = [
            AnswerLabel(lbl) for lbl in (validated_sub.answers or [validated_sub.answer])
        ]
        return ParsedAction(
            kind="FINAL_SUBMISSION",
            tier_used=tier_used,
            tool_call=validated_call,
            tool_name=name,
            answer=AnswerLabel(validated_sub.answer),
            answers=sub_answers,
            rationale=validated_sub.rationale,
            payload=normalized_payload,
            raw_text=raw_text,
        )

    return ParsedAction(
        kind="TOOL_CALL",
        tier_used=tier_used,
        tool_call=tool_call,
        tool_name=name,
        payload=parsed_args,
        raw_text=raw_text,
    )


def parse_agent_output(
    response: LLMResponse,
    allowlist: AbstractSet[str],
    *,
    step_index: int = 0,
    question_type: QuestionType = QuestionType.SINGLE_CHOICE,
) -> ParsedAction:
    """Parse an ``LLMResponse`` via the 4-Tier Deterministic Fallback Parser (ADR-005)."""
    # ------------------------------------------------------------------
    # Tier 1: Native structured tool_calls from vLLM Hermes / llama-server
    # ------------------------------------------------------------------
    if response.tool_calls:
        first_tc = response.tool_calls[0]
        tc_name = first_tc.get("name", "")
        tc_id = str(first_tc.get("id") or f"call_{step_index}_0")
        tc_args = first_tc.get("arguments")
        if tc_args is None and "raw_arguments" in first_tc:
            tc_args = first_tc["raw_arguments"]
        return _validate_and_wrap_tool_call(
            tc_name,
            tc_args,
            allowlist,
            step_index=step_index,
            tier_used=1,
            call_id=tc_id,
            raw_text=response.content,
        )

    raw_full = (response.content or "").strip()
    raw = _strip_echoed_evidence(raw_full).strip()
    if not raw:
        return ParsedAction(
            kind="MALFORMED_OUTPUT",
            tier_used=4,
            error_code="MALFORMED_OUTPUT",
            error_message="Empty LLM response with no tool_calls or JSON content.",
            raw_text=raw_full,
        )

    # ------------------------------------------------------------------
    # Tier 2: Manual <tool_call>...</tool_call> extraction + JSON repair
    # ------------------------------------------------------------------
    tc_matches = list(_TOOL_CALL_CLOSED_RE.finditer(raw))
    inner_candidate: str | None = tc_matches[-1].group(1) if tc_matches else None
    if inner_candidate is None:
        unclosed = _TOOL_CALL_UNCLOSED_RE.search(raw)
        if unclosed:
            inner_candidate = unclosed.group(1)

    if inner_candidate is not None:
        obj = safe_json_repair_and_load(inner_candidate)
        if isinstance(obj, dict) and "name" in obj:
            raw_args = obj.get("arguments", obj.get("parameters", {}))
            return _validate_and_wrap_tool_call(
                obj["name"],
                raw_args,
                allowlist,
                step_index=step_index,
                tier_used=2,
                raw_text=raw_full,
            )

    # ------------------------------------------------------------------
    # Tier 3: Last valid JSON object containing tool call or final answer
    # ------------------------------------------------------------------
    json_obj = extract_last_json_object(raw)
    if isinstance(json_obj, dict):
        if "name" in json_obj and ("arguments" in json_obj or "parameters" in json_obj):
            raw_args = json_obj.get("arguments", json_obj.get("parameters", {}))
            return _validate_and_wrap_tool_call(
                json_obj["name"],
                raw_args,
                allowlist,
                step_index=step_index,
                tier_used=3,
                raw_text=raw_full,
            )
        if "answers" in json_obj:
            try:
                parsed_multi = normalize_answer_labels(json_obj["answers"])
            except ValueError:
                parsed_multi = []
            if parsed_multi and (
                question_type == QuestionType.MULTI_CHOICE or len(parsed_multi) == 1
            ):
                return ParsedAction(
                    kind="FINAL_SUBMISSION",
                    tier_used=3,
                    answer=parsed_multi[0],
                    answers=parsed_multi,
                    rationale=str(json_obj.get("rationale") or "").strip(),
                    payload=json_obj,
                    raw_text=raw_full,
                )
        if "answer" in json_obj:
            raw_ans = json_obj["answer"]
            norm_ans = str(raw_ans).strip().upper() if isinstance(raw_ans, str) else ""
            if norm_ans in _VALID_ANSWER_SET:
                lbl = AnswerLabel(norm_ans)
                return ParsedAction(
                    kind="FINAL_SUBMISSION",
                    tier_used=3,
                    answer=lbl,
                    answers=[lbl],
                    rationale=str(json_obj.get("rationale") or "").strip(),
                    payload=json_obj,
                    raw_text=raw_full,
                )
            if question_type == QuestionType.MULTI_CHOICE:
                try:
                    parsed_multi = normalize_answer_labels(raw_ans)
                except ValueError:
                    parsed_multi = []
                if parsed_multi:
                    return ParsedAction(
                        kind="FINAL_SUBMISSION",
                        tier_used=3,
                        answer=parsed_multi[0],
                        answers=parsed_multi,
                        rationale=str(json_obj.get("rationale") or "").strip(),
                        payload=json_obj,
                        raw_text=raw_full,
                    )

    # ------------------------------------------------------------------
    # Tier 4: Unrecoverable / malformed output -> notify Orchestrator
    # ------------------------------------------------------------------
    return ParsedAction(
        kind="MALFORMED_OUTPUT",
        tier_used=4,
        error_code="MALFORMED_OUTPUT",
        error_message="Output did not contain a valid tool call or {A,B,C,D} JSON answer.",
        raw_text=raw_full,
    )


def parse_terminal_output(
    response: LLMResponse,
    *,
    question_type: QuestionType,
    valid_labels: AbstractSet[AnswerLabel],
    max_rationale_chars: int,
) -> ParsedAction:
    """Accept only a complete decision object on a turn with no tool schemas."""
    raw = response.content.strip()
    label_key = "answers" if question_type == QuestionType.MULTI_CHOICE else "answer"

    def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Repeated decision field.")
        return obj

    try:
        if response.tool_calls:
            raise ValueError("Tool calls are disabled on this turn.")
        obj = json.loads(raw, object_pairs_hook=unique_fields)
        if not isinstance(obj, dict) or set(obj) != {"rationale", label_key}:
            raise ValueError("Unexpected decision fields.")
        if not isinstance(obj["rationale"], str) or len(obj["rationale"]) > max_rationale_chars:
            raise ValueError("Decision rationale does not match the schema.")
        raw_labels = obj[label_key] if label_key == "answers" else [obj[label_key]]
        if (
            not isinstance(raw_labels, list)
            or not raw_labels
            or any(not isinstance(lbl, str) or lbl not in valid_labels for lbl in raw_labels)
            or len(set(raw_labels)) != len(raw_labels)
        ):
            raise ValueError("Decision labels must be distinct labels from the question.")
        decision = SubmitAnswerInput.model_validate(obj, strict=True)
    except (ValueError, RecursionError):
        return ParsedAction(
            kind="MALFORMED_OUTPUT",
            error_code=ToolErrorCode.ERR_INVALID_ARGS.value,
            error_message="Terminal output did not match the question's JSON decision schema.",
            raw_text=raw,
        )

    labels = [AnswerLabel(lbl) for lbl in decision.answers or [decision.answer]]
    return ParsedAction(
        kind="FINAL_SUBMISSION",
        tier_used=3,
        answer=labels[0],
        answers=labels,
        rationale=decision.rationale,
        payload=obj,
        raw_text=raw,
    )
