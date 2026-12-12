"""Conditional Dual-LLM Verification Agent (M5-T03, Stack C / Stack D Strict Only).

Implements ``docs/SYSTEM_PROMPT_SPEC.md §3``, ``docs/MODEL_PARAMETER_BUDGET.md §3.2``,
and ``ADR-004`` / ``ADR-008``:
- Calls a dedicated second ``LocalLLMClient`` pointing STRICTLY to an eligible <= 7B
  Dual-LLM stack:
  - ``stack_c``: ``Qwen/Qwen3-0.6B`` (~5.910B raw stored tensors; +1.090B headroom)
  - ``stack_d``: ``Qwen/Qwen3-1.7B`` + ``intfloat/multilingual-e5-base`` (~6.900B raw; +0.100B)
- Strictly FORBIDS ``stack_a`` (~7.190B raw > 7B, ``RSK-001``) under ``strict_raw_mode=True``.
- Optionally runs ``scripts/count_parameters.py`` pre-flight audit when a manifest path is
  supplied before accepting any verification request.
- Uses verbatim Verification Agent System Prompt (``SYSTEM_PROMPT_SPEC.md §3``),
  ``timeout <= 15.0s``, ``temperature=0.0``, ``seed=42``, and extracts
  ``verifier_option_probs`` STRICTLY from calibrated ``token_logprobs`` via
  ``LogprobCalibrator`` (NEVER LLM self-reported JSON ``option_support``).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from src.adapters.btc_io import normalize_answer_labels
from src.agents.llm_client import LocalLLMClient
from src.agents.self_verifier import (
    VERIFICATION_AGENT_SYSTEM_PROMPT,
    _extract_json_dict,
    build_self_verification_messages,
    build_verification_schema,
)
from src.contracts.models import (
    AnswerLabel,
    Evidence,
    ParameterManifest,
    QuestionInput,
    QuestionType,
    ToolCall,
    ToolResult,
    VerificationResult,
    canonicalize_answer_labels,
    format_answer_labels,
)
from src.fusion.calibration import LogprobCalibrator

DEFAULT_VERIFIER_TIMEOUT_S = 15.0
MAX_VERIFIER_TIMEOUT_S = 15.0
DEFAULT_VERIFIER_MAX_TOKENS = 256

STRICT_ELIGIBLE_DUAL_LLM_STACKS: frozenset[str] = frozenset({"stack_c", "stack_d"})
FORBIDDEN_STRICT_STACKS: frozenset[str] = frozenset({"stack_a"})
STACK_DEFAULT_VERIFIER_MODELS: dict[str, str] = {
    "stack_c": "Qwen/Qwen3-0.6B",
    "stack_d": "Qwen/Qwen3-1.7B",
}

_VALID_VERDICTS = frozenset({"AGREE", "DISAGREE", "INSUFFICIENT_EVIDENCE"})


def verify_parameter_manifest_gate(
    manifest_path: str | Path,
    *,
    strict_raw_mode: bool = True,
    expected_stack: str | None = None,
    expected_verifier_model: str | None = None,
    index_dir: str | Path | None = None,
    loaded_models: dict[str, str] | None = None,
) -> ParameterManifest:
    """Run ``scripts/count_parameters.py`` full pre-inference stack & index alignment audit."""
    from scripts.count_parameters import verify_runtime_manifest_alignment

    return verify_runtime_manifest_alignment(
        manifest_path,
        expected_stack=expected_stack,
        expected_verifier_model=expected_verifier_model,
        index_dir=index_dir,
        loaded_models=loaded_models,
        strict_raw_mode=strict_raw_mode,
    )


def validate_dual_llm_stack_compliance(
    stack_profile: str,
    *,
    model_id: str | None = None,
    strict_raw_mode: bool = True,
) -> tuple[str, str]:
    """Validate Dual-LLM stack eligibility and return ``(normalized_stack, resolved_model_id)``."""
    normalized_stack = stack_profile.strip().lower()
    if strict_raw_mode:
        if normalized_stack in FORBIDDEN_STRICT_STACKS:
            raise ValueError(
                "COMPLIANCE VIOLATION (RSK-001 / ADR-004): stack_profile='stack_a' "
                "(~7.190B raw stored tensors > 7B) is FORBIDDEN under strict_raw_mode=True. "
                "Use 'stack_c' (Qwen/Qwen3-0.6B, ~5.910B raw) or 'stack_d' "
                "(Qwen/Qwen3-1.7B + multilingual-e5-base, ~6.900B raw)."
            )
        if normalized_stack not in STRICT_ELIGIBLE_DUAL_LLM_STACKS:
            raise ValueError(
                f"stack_profile={stack_profile!r} is not an eligible Dual-LLM stack under "
                f"strict_raw_mode=True (allowed: {sorted(STRICT_ELIGIBLE_DUAL_LLM_STACKS)}). "
                "Single-LLM Stack B/E must use SelfVerificationStrategy (0 extra neural params)."
            )

    resolved_model = (
        model_id.strip()
        if isinstance(model_id, str) and model_id.strip()
        else STACK_DEFAULT_VERIFIER_MODELS.get(normalized_stack, "Qwen/Qwen3-0.6B")
    )

    if strict_raw_mode and normalized_stack == "stack_c" and "1.7b" in resolved_model.lower():
        raise ValueError(
            "COMPLIANCE VIOLATION (RSK-001): Qwen3-1.7B cannot be paired with BGE-M3 in "
            "stack_c (~7.190B raw > 7B = forbidden Stack A). Use 'Qwen/Qwen3-0.6B' for "
            "stack_c or switch to stack_d with 'intfloat/multilingual-e5-base'."
        )

    return normalized_stack, resolved_model


def build_verification_messages(
    *,
    question: QuestionInput,
    evidences: Sequence[Evidence],
    tool_history: Sequence[tuple[ToolCall, ToolResult]],
    main_candidate: AnswerLabel,
    main_candidates: Sequence[AnswerLabel] | None = None,
    key_reasoning: str | None = None,
    cited_chunk_ids: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    """Build Verification Agent messages using verbatim ``SYSTEM_PROMPT_SPEC.md §3`` prompt."""
    messages = build_self_verification_messages(
        question=question,
        evidences=evidences,
        tool_history=tool_history,
        main_candidate=main_candidate,
        main_candidates=main_candidates,
    )
    extra_lines: list[str] = []
    if key_reasoning and key_reasoning.strip():
        extra_lines.append(f"Lập luận đề xuất của Main Agent: {key_reasoning.strip()[:600]}")
    if cited_chunk_ids:
        clean_ids = [cid.strip() for cid in cited_chunk_ids if cid and cid.strip()][:8]
        if clean_ids:
            extra_lines.append(f"Chunk ID được Main Agent trích dẫn: {', '.join(clean_ids)}")
    if extra_lines:
        messages[1]["content"] = messages[1]["content"] + "\n\n" + "\n".join(extra_lines)
    return messages


class VerificationAgent:
    """Independent Dual-LLM Verification Agent strictly bounded to Stack C / Stack D."""

    def __init__(
        self,
        llm_client: LocalLLMClient,
        *,
        stack_profile: str = "stack_c",
        model_id: str | None = None,
        strict_raw_mode: bool = True,
        parameter_manifest_path: str | Path | None = None,
        index_dir: str | Path | None = None,
        loaded_models: dict[str, str] | None = None,
        calibrator: LogprobCalibrator | None = None,
        timeout_s: float = DEFAULT_VERIFIER_TIMEOUT_S,
        max_tokens: int = DEFAULT_VERIFIER_MAX_TOKENS,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> None:
        normalized_stack, resolved_model = validate_dual_llm_stack_compliance(
            stack_profile,
            model_id=model_id,
            strict_raw_mode=strict_raw_mode,
        )
        if timeout_s <= 0.0 or timeout_s > MAX_VERIFIER_TIMEOUT_S:
            raise ValueError(
                f"timeout_s must be in (0.0, {MAX_VERIFIER_TIMEOUT_S}], got {timeout_s!r}"
            )
        if max_tokens < 32:
            raise ValueError(f"max_tokens must be >= 32, got {max_tokens!r}")

        self.manifest_audit_report: ParameterManifest | None = None
        if parameter_manifest_path is not None:
            self.manifest_audit_report = verify_parameter_manifest_gate(
                parameter_manifest_path,
                strict_raw_mode=strict_raw_mode,
                expected_stack=normalized_stack,
                expected_verifier_model=resolved_model,
                index_dir=index_dir,
                loaded_models=loaded_models,
            )

        self.llm_client = llm_client
        self.stack_profile = normalized_stack
        self.model_id = resolved_model
        self.strict_raw_mode = bool(strict_raw_mode)
        self.calibrator = calibrator or LogprobCalibrator()
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.seed = int(seed)

    @property
    def system_prompt(self) -> str:
        """Return verbatim Verification Agent System Prompt (``SYSTEM_PROMPT_SPEC.md §3``)."""
        return VERIFICATION_AGENT_SYSTEM_PROMPT

    def verify_safe(
        self,
        *,
        question: QuestionInput,
        evidences: Sequence[Evidence],
        tool_history: Sequence[tuple[ToolCall, ToolResult]],
        main_candidate: AnswerLabel,
        main_candidates: Sequence[AnswerLabel] | None = None,
        trigger_reason: str = "selective_trigger",
        key_reasoning: str | None = None,
        cited_chunk_ids: Sequence[str] | None = None,
        timeout: float | None = None,
    ) -> VerificationResult:
        """Run independent evidence- and tool-grounded verification without raising exceptions."""
        t0 = time.perf_counter()
        effective_timeout = (
            min(self.timeout_s, max(0.1, float(timeout)))
            if timeout is not None
            else self.timeout_s
        )
        valid_labels = sorted((opt.label for opt in question.options), key=lambda lbl: lbl.value)
        valid_label_set = set(valid_labels)
        proposed_set = canonicalize_answer_labels(main_candidates or [main_candidate])

        messages = build_verification_messages(
            question=question,
            evidences=evidences,
            tool_history=tool_history,
            main_candidate=main_candidate,
            main_candidates=proposed_set,
            key_reasoning=key_reasoning,
            cited_chunk_ids=cited_chunk_ids,
        )

        try:
            response = self.llm_client.generate_safe(
                messages=messages,
                tools=None,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                seed=self.seed,
                logprobs=True,
                guided_json=build_verification_schema(question),
                chat_template_kwargs={"enable_thinking": False},
                timeout=effective_timeout,
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return VerificationResult(
                triggered=True,
                trigger_reason=trigger_reason,
                verdict="ERROR",
                audit_note=f"Verifier exception: {type(exc).__name__}: {exc}",
                latency_ms=elapsed_ms,
            )

        elapsed_ms = round(max(response.latency_ms, (time.perf_counter() - t0) * 1000.0), 3)
        if response.status != "ok":
            return VerificationResult(
                triggered=True,
                trigger_reason=trigger_reason,
                verdict="ERROR",
                audit_note=f"Verifier LLM failure: {response.error_code or response.status}",
                latency_ms=elapsed_ms,
            )

        parsed = _extract_json_dict(response.content)
        if parsed is None:
            return VerificationResult(
                triggered=True,
                trigger_reason=trigger_reason,
                verdict="ERROR",
                audit_note="Verifier returned malformed JSON.",
                latency_ms=elapsed_ms,
            )

        ind_answers: list[AnswerLabel] = []
        raw_multi = parsed.get("independent_answers")
        raw_single = parsed.get("independent_answer")
        raw_source = (
            raw_multi
            if (question.question_type == QuestionType.MULTI_CHOICE and raw_multi)
            else raw_single
        )
        if raw_source is not None:
            try:
                normed = normalize_answer_labels(raw_source)
                if all(lbl in valid_label_set for lbl in normed):
                    if question.question_type == QuestionType.MULTI_CHOICE or len(normed) == 1:
                        ind_answers = normed
            except ValueError:
                ind_answers = []

        if not ind_answers:
            return VerificationResult(
                triggered=True,
                trigger_reason=trigger_reason,
                verdict="ERROR",
                audit_note="Verifier omitted valid independent_answer label.",
                latency_ms=elapsed_ms,
            )

        ind_primary = ind_answers[0]
        raw_verdict = str(parsed.get("verdict", "")).strip().upper()
        if raw_verdict not in _VALID_VERDICTS:
            verdict: Literal["AGREE", "DISAGREE", "INSUFFICIENT_EVIDENCE"] = (
                "AGREE" if ind_answers == proposed_set else "DISAGREE"
            )
        else:
            verdict = raw_verdict  # type: ignore[assignment]

        contradiction = bool(parsed.get("contradiction_found", ind_answers != proposed_set))
        raw_keys = parsed.get("key_evidence_ids", [])
        key_ev_ids = (
            [str(k).strip() for k in raw_keys if isinstance(k, str) and k.strip()][:8]
            if isinstance(raw_keys, list)
            else []
        )
        audit_note = str(parsed.get("audit_note") or "").strip()[:500]

        # Extract probabilities STRICTLY from token_logprobs (NEVER self-reported JSON)
        ver_probs, _ = self.calibrator.calibrate_response(
            response,
            fallback_choice=ind_primary,
            valid_labels=valid_labels,
        )

        fallback_note = (
            f"Verifier ({self.stack_profile}/{self.model_id}) selected "
            f"{format_answer_labels(ind_answers)}."
        )
        return VerificationResult(
            triggered=True,
            trigger_reason=trigger_reason,
            independent_answer=ind_primary,
            independent_answers=ind_answers,
            verdict=verdict,
            contradiction_found=contradiction,
            verifier_option_probs=ver_probs,
            key_evidence_ids=key_ev_ids,
            audit_note=audit_note or fallback_note,
            latency_ms=elapsed_ms,
        )
