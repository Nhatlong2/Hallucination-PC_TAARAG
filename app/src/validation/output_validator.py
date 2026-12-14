"""Strict multiple-choice output validator enforcing 100% Output Validity (FR-010, AC-004).

Validates candidate answers against ``{A, B, C, D}`` (and the question's option set),
enforces the Mandatory Retrieval Gate (CON-003/FR-003), and falls back deterministically
to ``DeterministicFallbackSelector`` on any invalid, empty, or malformed model output.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator, Sequence
from collections.abc import Set as AbstractSet
from datetime import UTC, datetime

from src.adapters.btc_io import normalize_answer_labels
from src.contracts.models import (
    AgentState,
    AnswerLabel,
    FinalAnswer,
    InferenceMetrics,
    QuestionInput,
    QuestionType,
    VerificationResult,
    canonicalize_answer_labels,
    format_answer_labels,
)
from src.validation.fallback import DeterministicFallbackSelector

STANDALONE_LABEL_RE = re.compile(r"^\s*[\(\[]?([A-Za-z])[\)\].:\s]*$")
STANDALONE_MULTI_LABELS_RE = re.compile(
    r"^\s*[\[\(]?\s*[A-Za-z][\)\.]?"
    r"(?:\s*(?:,|;|\||/|&|\+|\bvà\b|\bva\b|\band\b|\s+)\s*[\(\[]?[A-Za-z][\)\.]?)*"
    r"\s*[\]\)]?\s*$",
    flags=re.IGNORECASE,
)
EXPLICIT_ANSWER_CUE_RE = re.compile(
    r"(?:đáp\s*án(?:\s+(?:đúng|chính\s*xác|cuối\s*cùng))?"
    r"|chọn(?:\s+đáp\s*án|\s+phương\s*án)?"
    r"|kết\s*luận|final\s+answer|answer)"
    r"\s*(?:là|:|=|->|→)?\s*[\(\[\*\"']?([A-Za-z])[\)\]\*\"']?(?![A-Za-z0-9_])",
    flags=re.IGNORECASE,
)
EXPLICIT_MULTI_ANSWER_CUE_RE = re.compile(
    r"(?:(?:các\s+)?đáp\s*án(?:\s+(?:đúng|chính\s*xác|cuối\s*cùng))?"
    r"|chọn(?:\s+(?:tất\s+cả\s+)?(?:các\s+)?(?:đáp\s*án|phương\s*án))?"
    r"|kết\s*luận|final\s+answers?|answers?)"
    r"\s*(?:là|:|=|->|→)?\s*[\(\[\*\"']?"
    r"([A-Za-z](?:\s*(?:,|;|\||/|&|\+|\bvà\b|\bva\b|\band\b)\s*[A-Za-z])*)"
    r"[\)\]\*\"']?(?![A-Za-z0-9_])",
    flags=re.IGNORECASE,
)
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.IGNORECASE | re.DOTALL)
JSON_OBJECT_RE = re.compile(r"\{[^{}]*\"answers?\"[^{}]*\}", flags=re.DOTALL)
_JSON_OBJECT_START_RE = re.compile(r"\s*(?:```(?:json)?\s*)?\{", flags=re.IGNORECASE)
_JSON_WHITESPACE_RE = re.compile(r"[ \t\r\n]*")
_JSON_DECODER = json.JSONDecoder()
TRUNCATED_JSON_ANSWER_RE = re.compile(
    r'"answer"\s*:\s*"\s*([A-Za-z]+)\s*"',
    flags=re.IGNORECASE,
)
TRUNCATED_JSON_ANSWERS_ARRAY_RE = re.compile(
    r'"answers?"\s*:\s*\[([^\]]*)\]',
    flags=re.IGNORECASE,
)
TRUNCATED_JSON_ANSWERS_STR_RE = re.compile(
    r'"answers?"\s*:\s*"([^"]+)"',
    flags=re.IGNORECASE,
)


class ComplianceViolationError(RuntimeError):
    """Raised when a hard competition invariant (such as Mandatory Retrieval) is violated."""


def _parse_strict_label(token: str) -> AnswerLabel | None:
    upper = token.strip().upper()
    if upper in {"A", "B", "C", "D"}:
        return AnswerLabel(upper)
    return None


def iter_response_json_fields(
    raw_text: str,
) -> Iterator[tuple[str, object, int, int]] | None:
    """Yield completed top-level fields and value offsets from a JSON response prefix."""
    start = _JSON_OBJECT_START_RE.match(raw_text)
    return None if start is None else _iter_json_fields(raw_text, start.end())


def _skip_json_whitespace(raw_text: str, offset: int) -> int:
    return _JSON_WHITESPACE_RE.match(raw_text, offset).end()


def _iter_json_fields(raw_text: str, offset: int) -> Iterator[tuple[str, object, int, int]]:
    while offset < len(raw_text):
        try:
            key_start = _skip_json_whitespace(raw_text, offset)
            if raw_text[key_start : key_start + 1] != '"':
                return
            key, key_end = _JSON_DECODER.raw_decode(raw_text, key_start)
            colon = _skip_json_whitespace(raw_text, key_end)
            if raw_text[colon : colon + 1] != ":":
                return
            value_start = _skip_json_whitespace(raw_text, colon + 1)
            value, value_end = _JSON_DECODER.raw_decode(raw_text, value_start)
        except json.JSONDecodeError:
            return
        yield key, value, value_start, value_end
        separator = _skip_json_whitespace(raw_text, value_end)
        if raw_text[separator : separator + 1] != ",":
            return
        offset = separator + 1


def _read_answer_fields(raw_text: str, *keys: str) -> dict[str, object] | None:
    fields = iter_response_json_fields(raw_text)
    if fields is not None:
        return {key: value for key, value, _, _ in fields if key in keys}

    candidates = [match.group(1) for match in JSON_FENCE_RE.finditer(raw_text)]
    candidates.extend(match.group(0) for match in JSON_OBJECT_RE.finditer(raw_text))
    for snippet in candidates:
        try:
            obj = json.loads(snippet)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and any(key in obj for key in keys):
            return obj
    return None


def _try_extract_json_answer(raw_text: str) -> tuple[bool, AnswerLabel | None]:
    """Return whether a structured response was found and its optional valid label."""
    fields = _read_answer_fields(raw_text, "answer")
    if fields is not None:
        val = fields.get("answer")
        match = STANDALONE_LABEL_RE.match(val) if isinstance(val, str) else None
        return True, _parse_strict_label(match.group(1)) if match else None
    return False, None


def extract_valid_label(raw_text: str | None) -> AnswerLabel | None:
    """Extract a strict ``{A, B, C, D}`` label from raw LLM output, or return ``None``."""
    if raw_text is None:
        return None
    stripped = raw_text.strip()
    if not stripped:
        return None

    found_json, json_label = _try_extract_json_answer(stripped)
    if found_json:
        return json_label

    # Recover a completed label from a partially emitted JSON snippet after leading prose.
    trunc_matches = list(TRUNCATED_JSON_ANSWER_RE.finditer(stripped))
    if trunc_matches:
        return _parse_strict_label(trunc_matches[-1].group(1))

    standalone = STANDALONE_LABEL_RE.match(stripped)
    if standalone:
        return _parse_strict_label(standalone.group(1))

    cue_matches = list(EXPLICIT_ANSWER_CUE_RE.finditer(stripped))
    if cue_matches:
        return _parse_strict_label(cue_matches[-1].group(1))

    return None


def _try_extract_json_multi_answers(
    raw_text: str,
    allowed: AbstractSet[AnswerLabel],
) -> tuple[bool, list[AnswerLabel] | None]:
    """Return whether a structured response was found and its optional valid labels."""
    fields = _read_answer_fields(raw_text, "answer", "answers")
    if fields is None:
        return False, None
    val = fields["answers"] if "answers" in fields else fields.get("answer")
    try:
        labels = normalize_answer_labels(val)
    except ValueError:
        return True, None
    if not labels or not all(lbl in allowed for lbl in labels):
        return True, None
    return True, labels


def extract_valid_labels(
    raw_text: str | None,
    *,
    question_type: QuestionType = QuestionType.SINGLE_CHOICE,
    valid_labels: AbstractSet[AnswerLabel] | None = None,
) -> list[AnswerLabel] | None:
    """Extract canonical sorted valid labels matching ``question_type`` and ``valid_labels``.

    - For ``SINGLE_CHOICE`` / ``TRUE_FALSE``: requires exactly 1 valid label; rejects
      multi-label responses (e.g., ``["A", "B"]`` or ``"A, B"``).
    - For ``MULTI_CHOICE``: accepts JSON arrays/strings, truncated JSON arrays,
      standalone delimited labels, or explicit Vietnamese/English cues, returning a
      canonical sorted unique list of labels all contained in ``valid_labels``.
    """
    if raw_text is None:
        return None
    stripped = raw_text.strip()
    if not stripped:
        return None

    allowed: set[AnswerLabel] = (
        set(valid_labels) if valid_labels is not None else set(AnswerLabel)
    )

    if question_type != QuestionType.MULTI_CHOICE:
        found_json, json_labels = _try_extract_json_multi_answers(stripped, allowed)
        if found_json:
            if json_labels is not None and len(json_labels) == 1:
                return json_labels
            return None
        single = extract_valid_label(stripped)
        if single is not None and single in allowed:
            return [single]
        return None

    # MULTI_CHOICE extraction chain
    found_json, json_labels = _try_extract_json_multi_answers(stripped, allowed)
    if found_json:
        return json_labels

    # Recover truncated JSON array: {"answers": ["A", "C", "D"], "rationale": "...
    arr_matches = list(TRUNCATED_JSON_ANSWERS_ARRAY_RE.finditer(stripped))
    if arr_matches:
        inner = arr_matches[-1].group(1)
        try:
            loaded = json.loads(f"[{inner}]")
            labels = normalize_answer_labels(loaded)
        except (json.JSONDecodeError, ValueError):
            labels = []
        if labels and all(lbl in allowed for lbl in labels):
            return labels
        return None

    # Recover truncated JSON string: {"answer": "A, C", "rationale": "...
    str_matches = list(TRUNCATED_JSON_ANSWERS_STR_RE.finditer(stripped))
    if str_matches:
        try:
            labels = normalize_answer_labels(str_matches[-1].group(1))
        except ValueError:
            return None
        if labels and all(lbl in allowed for lbl in labels):
            return labels
        return None

    if STANDALONE_MULTI_LABELS_RE.match(stripped):
        try:
            labels = normalize_answer_labels(stripped)
        except ValueError:
            return None
        if labels and all(lbl in allowed for lbl in labels):
            return labels
        return None

    cue_matches = list(EXPLICIT_MULTI_ANSWER_CUE_RE.finditer(stripped))
    if cue_matches:
        try:
            labels = normalize_answer_labels(cue_matches[-1].group(1))
        except ValueError:
            return None
        if labels and all(lbl in allowed for lbl in labels):
            return labels
        return None

    return None


def _conservative_scores(
    chosen: AnswerLabel,
    valid_labels: list[AnswerLabel],
) -> dict[AnswerLabel, float]:
    """Assign conservative probability mass (0.70 chosen, rest split evenly) per TDD §10.2."""
    if len(valid_labels) == 1:
        return {chosen: 1.0}
    other_weight = round(0.30 / (len(valid_labels) - 1), 6)
    return {
        lbl: (0.70 if lbl == chosen else other_weight)
        for lbl in sorted(valid_labels, key=lambda item: item.value)
    }


def _conservative_multi_scores(
    chosen: Sequence[AnswerLabel],
    valid_labels: list[AnswerLabel],
) -> dict[AnswerLabel, float]:
    """Assign conservative probability mass across one or more chosen multi-choice labels."""
    chosen_set = set(chosen)
    ordered = sorted(valid_labels, key=lambda item: item.value)
    if len(chosen_set) == 1:
        return _conservative_scores(next(iter(chosen_set)), ordered)
    if len(chosen_set) >= len(ordered):
        uniform = round(1.0 / max(1, len(ordered)), 6)
        return {lbl: uniform for lbl in ordered}
    chosen_weight = round(0.80 / len(chosen_set), 6)
    other_weight = round(0.20 / (len(ordered) - len(chosen_set)), 6)
    return {
        lbl: (chosen_weight if lbl in chosen_set else other_weight)
        for lbl in ordered
    }


def _select_from_fusion_scores(
    fusion_scores: dict[AnswerLabel, float] | None,
    valid_labels: set[AnswerLabel],
) -> tuple[AnswerLabel, dict[AnswerLabel, float]] | None:
    if not fusion_scores:
        return None
    normalized: dict[AnswerLabel, float] = {}
    for raw_key, raw_val in fusion_scores.items():
        try:
            label = raw_key if isinstance(raw_key, AnswerLabel) else AnswerLabel(str(raw_key))
        except ValueError:
            return None
        if label not in valid_labels:
            return None
        val = float(raw_val)
        if not math.isfinite(val):
            return None
        normalized[label] = val

    if not normalized:
        return None
    best = min(normalized.keys(), key=lambda lbl: (-normalized[lbl], lbl.value))
    return best, normalized


class OutputValidator:
    """Final validation gate guaranteeing 100% ``{A, B, C, D}`` validity & RAG compliance."""

    def __init__(
        self,
        fallback_selector: DeterministicFallbackSelector | None = None,
    ) -> None:
        self.fallback_selector = fallback_selector or DeterministicFallbackSelector()

    def validate_or_fallback(
        self,
        question: QuestionInput,
        state: AgentState,
        fusion_scores: dict[AnswerLabel, float] | None = None,
        fused_answers: Sequence[AnswerLabel] | None = None,
        ver_result: VerificationResult | None = None,
        total_latency_ms: float = 0.0,
        *,
        require_mandatory_retrieval: bool = True,
        raw_response_text: str | None = None,
        metrics: InferenceMetrics | None = None,
    ) -> FinalAnswer:
        """Validate model/fusion output or invoke deterministic fallback to guarantee {A,B,C,D}."""
        if require_mandatory_retrieval and not state.mandatory_retrieval_executed:
            raise ComplianceViolationError(
                f"Mandatory Retrieval Gate was not executed for question {question.question_id!r} "
                "(CON-003/FR-003). Set require_mandatory_retrieval=False only for internal E00."
            )

        valid_labels_list = sorted((opt.label for opt in question.options), key=lambda x: x.value)
        valid_labels = set(valid_labels_list)
        is_multi = question.question_type == QuestionType.MULTI_CHOICE

        fallback_used = False
        rationale = state.main_rationale.strip()
        selected_answers: list[AnswerLabel] | None = None
        final_scores: dict[AnswerLabel, float] = {}

        if not is_multi:
            fusion_pick = _select_from_fusion_scores(fusion_scores, valid_labels)
            if fusion_pick is not None:
                selected_answers = [fusion_pick[0]]
                final_scores = fusion_pick[1]
                if not rationale:
                    rationale = f"Selected {selected_answers[0].value} from decision fusion scores."
            else:
                extracted_list = extract_valid_labels(
                    raw_response_text,
                    question_type=question.question_type,
                    valid_labels=valid_labels,
                )
                if extracted_list is not None and len(extracted_list) == 1:
                    selected_answers = extracted_list
                    final_scores = _conservative_scores(selected_answers[0], valid_labels_list)
                    if not rationale:
                        rationale = (
                            f"Validated explicit answer label {selected_answers[0].value}."
                        )
                elif (
                    raw_response_text is None
                    and state.main_candidate is not None
                    and state.main_candidate in valid_labels
                ):
                    selected_answers = [state.main_candidate]
                    state_pick = _select_from_fusion_scores(state.main_option_probs, valid_labels)
                    final_scores = (
                        state_pick[1]
                        if state_pick is not None
                        else _conservative_scores(selected_answers[0], valid_labels_list)
                    )
                    if not rationale:
                        rationale = (
                            f"Validated main agent candidate {selected_answers[0].value}."
                        )
        else:
            if fused_answers and all(lbl in valid_labels for lbl in fused_answers):
                selected_answers = canonicalize_answer_labels(fused_answers)
                fused_pick = _select_from_fusion_scores(fusion_scores, valid_labels)
                final_scores = (
                    fused_pick[1]
                    if fused_pick is not None
                    else _conservative_multi_scores(selected_answers, valid_labels_list)
                )
                if not rationale:
                    rationale = (
                        "Selected multi-choice labels "
                        f"{format_answer_labels(selected_answers)} from label-set decision fusion."
                    )
            elif raw_response_text is not None:
                extracted_list = extract_valid_labels(
                    raw_response_text,
                    question_type=QuestionType.MULTI_CHOICE,
                    valid_labels=valid_labels,
                )
                if extracted_list is not None:
                    selected_answers = extracted_list
                    final_scores = _conservative_multi_scores(selected_answers, valid_labels_list)
                    if not rationale:
                        rationale = (
                            "Validated explicit multi-choice labels "
                            f"{format_answer_labels(selected_answers)}."
                        )
            elif state.main_candidates and all(
                lbl in valid_labels for lbl in state.main_candidates
            ):
                selected_answers = canonicalize_answer_labels(state.main_candidates)
                state_pick = _select_from_fusion_scores(state.main_option_probs, valid_labels)
                final_scores = (
                    state_pick[1]
                    if state_pick is not None
                    else _conservative_multi_scores(selected_answers, valid_labels_list)
                )
                if not rationale:
                    rationale = (
                        "Validated main agent multi-choice candidates "
                        f"{format_answer_labels(selected_answers)}."
                    )
            elif fusion_scores:
                fusion_pick = _select_from_fusion_scores(fusion_scores, valid_labels)
                if fusion_pick is not None:
                    norm_f = fusion_pick[1]
                    max_v = max(norm_f.values())
                    min_v = min(norm_f.values())
                    if max_v > min_v:
                        mean_v = sum(norm_f.values()) / len(norm_f)
                        thr = max(mean_v, 0.60 * max_v)
                        selected_answers = canonicalize_answer_labels(
                            [lbl for lbl, sc in norm_f.items() if sc >= thr]
                        ) or [fusion_pick[0]]
                    else:
                        selected_answers = [fusion_pick[0]]
                    final_scores = norm_f
                    if not rationale:
                        rationale = (
                            "Selected multi-choice labels "
                            f"{format_answer_labels(selected_answers)} from decision fusion scores."
                        )

        if not selected_answers:
            selected_answers, final_scores, fallback_rationale = (
                self.fallback_selector.select_answers(
                    question=question,
                    evidences=state.evidences,
                    tool_history=state.tool_history,
                )
            )
            fallback_used = True
            rationale = fallback_rationale

        selected_answer = selected_answers[0]

        effective_ver = ver_result or VerificationResult(
            triggered=False,
            trigger_reason="not_executed",
            verdict="SKIPPED",
            latency_ms=0.0,
        )

        if metrics is not None:
            effective_metrics = metrics.model_copy(
                update={"fallback_triggered": metrics.fallback_triggered or fallback_used}
            )
        else:
            tool_latency = sum(res.latency_ms for _, res in state.tool_history)
            tool_succeeded = sum(1 for _, res in state.tool_history if res.status == "ok")
            effective_metrics = InferenceMetrics(
                question_id=question.question_id,
                total_latency_ms=max(0.0, float(total_latency_ms)),
                retrieval_latency_ms=0.0,
                main_llm_latency_ms=0.0,
                tool_latency_ms=round(tool_latency, 3),
                verifier_latency_ms=effective_ver.latency_ms,
                steps_executed=state.step_count,
                tool_calls_executed=state.tool_call_count,
                tool_calls_succeeded=tool_succeeded,
                prompt_tokens=state.tokens_used_prompt,
                completion_tokens=state.tokens_used_completion,
                fallback_triggered=fallback_used,
            )

        cited_ids = [ev.evidence_id for ev in state.evidences]
        used_tools = list(dict.fromkeys(call.tool_name for call, _ in state.tool_history))

        return FinalAnswer(
            question_id=question.question_id,
            answer=selected_answer,
            answers=selected_answers,
            question_type=question.question_type,
            fusion_scores=final_scores,
            mandatory_retrieval_executed=state.mandatory_retrieval_executed,
            cited_evidence_ids=cited_ids,
            used_tools=used_tools,
            verification=effective_ver,
            rationale=rationale,
            fallback_used=fallback_used,
            metrics=effective_metrics,
            timestamp_utc=datetime.now(UTC),
        )
