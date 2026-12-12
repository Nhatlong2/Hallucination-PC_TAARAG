"""Reasoning & Control Tools: ``TL-020 verify_answer`` (P1) and ``TL-021 submit_answer`` (P0).

Implements ``docs/TOOL_CALLING_SPEC.md §6`` (0 additional neural parameters):
- ``TL-020 verify_answer`` (P1): conditional cross-verification hook, disabled by default
  (returns ``ERR_SERVICE_UNAVAILABLE`` when ``verifier.enabled=False``), max 1 call/question,
  requires >= 20.0s remaining budget, timeout ``15.0s``.
- ``TL-021 submit_answer`` (P0): terminal tool validating and normalizing final
  multiple-choice labels ``a/b/c/d`` -> ``A/B/C/D`` (and ``answers: [...]`` for multi-choice).
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.contracts.models import (
    AnswerLabel,
    AnswerOption,
    Evidence,
    QuestionInput,
    ToolCall,
    ToolResult,
    VerificationResult,
)
from src.tools.base import BaseTool, ToolErrorCode, ToolExecutionError
from src.tools.schemas import SubmitAnswerInput, SubmitAnswerOutput

DEFAULT_VERIFY_MIN_REMAINING_S = 20.0


class VerifyAnswerInput(BaseModel):
    """Input schema for ``TL-020 verify_answer`` (``docs/TOOL_CALLING_SPEC.md §6``)."""

    model_config = ConfigDict(extra="forbid")

    proposed_answer: Literal["A", "B", "C", "D"]
    key_reasoning: str = Field(..., min_length=5, max_length=600)
    cited_chunk_ids: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("proposed_answer", mode="before")
    @classmethod
    def normalize_proposed_answer(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip().upper()
            if stripped in {"A", "B", "C", "D"}:
                return stripped
        return value

    @field_validator("key_reasoning")
    @classmethod
    def strip_key_reasoning(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 5:
            raise ValueError("key_reasoning must contain at least 5 non-whitespace characters")
        return stripped


class VerifyAnswerTool(BaseTool):
    """Conditional P1 cross-verification tool ``TL-020 verify_answer`` (disabled by default)."""

    tool_id = "TL-020"
    name = "verify_answer"
    priority = "P1"
    description = (
        "Kích hoạt kiểm chứng chéo có điều kiện bởi Verification Agent (chỉ khả dụng khi "
        "cấu hình Dual-LLM được bật, tối đa 01 lần/câu hỏi và khi còn >= 20s)."
    )
    timeout_s = 15.0
    input_model = VerifyAnswerInput
    output_model = VerificationResult
    is_terminal = False
    is_stub = False

    def __init__(
        self,
        *,
        verifier_enabled: bool = False,
        verifier_agent: Any | None = None,
        max_calls_per_question: int = 1,
        min_remaining_time_s: float = DEFAULT_VERIFY_MIN_REMAINING_S,
    ) -> None:
        if max_calls_per_question < 1:
            raise ValueError("max_calls_per_question must be >= 1")
        self.verifier_enabled = bool(verifier_enabled)
        self.verifier_agent = verifier_agent
        self.max_calls_per_question = int(max_calls_per_question)
        self.min_remaining_time_s = float(min_remaining_time_s)

        self._lock = threading.Lock()
        self._question: QuestionInput | None = None
        self._evidences: list[Evidence] = []
        self._tool_history: list[tuple[ToolCall, ToolResult]] = []
        self._remaining_time_s: float | None = None
        self._calls_by_question: dict[str, int] = {}

    def bind_question_context(
        self,
        *,
        question: QuestionInput,
        evidences: Sequence[Evidence] = (),
        tool_history: Sequence[tuple[ToolCall, ToolResult]] = (),
        remaining_time_s: float | None = None,
        reset_counter: bool = False,
    ) -> None:
        """Bind active orchestrator state prior to executing ``TL-020 verify_answer``."""
        with self._lock:
            self._question = question
            self._evidences = list(evidences)
            self._tool_history = list(tool_history)
            self._remaining_time_s = remaining_time_s
            if reset_counter:
                self._calls_by_question.pop(question.question_id, None)

    def reset_question_context(self, question_id: str | None = None) -> None:
        """Clear bound runtime context and optionally reset per-question call count."""
        with self._lock:
            self._question = None
            self._evidences = []
            self._tool_history = []
            self._remaining_time_s = None
            if question_id is not None:
                self._calls_by_question.pop(question_id, None)
            else:
                self._calls_by_question.clear()

    def execute(self, validated_input: VerifyAnswerInput) -> VerificationResult:
        if not self.verifier_enabled or self.verifier_agent is None:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SERVICE_UNAVAILABLE,
                "Verification Agent is disabled in runtime configuration (verifier.enabled=false). "
                "Proceed to finalize with submit_answer.",
            )

        with self._lock:
            question = self._question
            evidences = list(self._evidences)
            tool_history = list(self._tool_history)
            remaining_s = self._remaining_time_s

            if remaining_s is not None and remaining_s < self.min_remaining_time_s:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_SERVICE_UNAVAILABLE,
                    f"Insufficient remaining time budget ({remaining_s:.1f}s < "
                    f"{self.min_remaining_time_s:.1f}s) to invoke verify_answer.",
                )

            q_key = question.question_id if question is not None else "__unbound__"
            prior_calls = self._calls_by_question.get(q_key, 0)
            if prior_calls >= self.max_calls_per_question:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_SERVICE_UNAVAILABLE,
                    f"verify_answer call limit ({self.max_calls_per_question}/question) "
                    "already reached.",
                )
            self._calls_by_question[q_key] = prior_calls + 1

        if question is None:
            # Direct standalone invocation fallback (e.g., isolated unit test without orchestrator)
            question = QuestionInput(
                question_id="TL020-DIRECT",
                question_text=validated_input.key_reasoning,
                options=[
                    AnswerOption(label=AnswerLabel.A, text="Option A"),
                    AnswerOption(label=AnswerLabel.B, text="Option B"),
                    AnswerOption(label=AnswerLabel.C, text="Option C"),
                    AnswerOption(label=AnswerLabel.D, text="Option D"),
                ],
            )

        eff_timeout = (
            min(self.timeout_s, max(1.0, remaining_s))
            if remaining_s is not None
            else self.timeout_s
        )
        result = self.verifier_agent.verify_safe(
            question=question,
            evidences=evidences,
            tool_history=tool_history,
            main_candidate=AnswerLabel(validated_input.proposed_answer),
            trigger_reason="tool_tl020_verify_answer",
            key_reasoning=validated_input.key_reasoning,
            cited_chunk_ids=validated_input.cited_chunk_ids,
            timeout=eff_timeout,
        )
        return VerificationResult.model_validate(result)


class SubmitAnswerTool(BaseTool):
    """Real P0 terminal tool ``TL-021 submit_answer``."""

    tool_id = "TL-021"
    name = "submit_answer"
    priority = "P0"
    description = (
        "Công cụ kết thúc vòng lặp (Terminal Tool) xác nhận đáp án cuối cùng tuân thủ "
        "hợp đồng đầu ra A/B/C/D (dùng 'answer' cho câu chọn 1 đáp án hoặc Đúng/Sai; "
        "dùng 'answers': [...] cho câu chọn nhiều đáp án) kèm giải thích và trích dẫn bằng chứng."
    )
    timeout_s = 1.0
    input_model = SubmitAnswerInput
    output_model = SubmitAnswerOutput
    is_terminal = True
    is_stub = False

    def execute(self, validated_input: SubmitAnswerInput) -> SubmitAnswerOutput:
        canonical_answers = list(validated_input.answers or [validated_input.answer])
        return SubmitAnswerOutput(
            accepted=True,
            normalized_answer=validated_input.answer,
            normalized_answers=canonical_answers if len(canonical_answers) > 1 else None,
        )
