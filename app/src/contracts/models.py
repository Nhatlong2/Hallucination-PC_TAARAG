"""Core Pydantic v2 data contracts for inter-module communication in PC-TAARAG.

Implements the 13 internal data contracts defined in ``docs/API_CONTRACTS.md §2``
and ``docs/TECHNICAL_DESIGN_DOCUMENT.md §12.1``. This module has zero imports
from other ``src.*`` packages to remain a clean, dependency-free contract layer.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_ALLOWED_PARAMETERS = 7_000_000_000
JSON_SCHEMA_DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"


class AnswerLabel(StrEnum):
    """Canonical multiple-choice answer labels."""

    A = "A"
    B = "B"
    C = "C"
    D = "D"


def canonicalize_answer_labels(labels: Sequence[AnswerLabel]) -> list[AnswerLabel]:
    """Return deduplicated answer labels sorted in canonical A < B < C < D order."""
    return sorted(set(labels), key=lambda lbl: lbl.value)


def format_answer_labels(
    labels: Sequence[AnswerLabel],
    *,
    delimiter: str = ",",
    lowercase: bool = False,
) -> str:
    """Format one or more ``AnswerLabel`` items canonically (e.g. ``'A'`` or ``'A,B,D'``)."""
    canonical = canonicalize_answer_labels(labels)
    rendered = delimiter.join(lbl.value for lbl in canonical)
    return rendered.lower() if lowercase else rendered


class QuestionType(StrEnum):
    """Supported question formats (default single_choice; future-proofed per OQ-12)."""

    SINGLE_CHOICE = "single_choice"
    MULTI_CHOICE = "multi_choice"
    TRUE_FALSE = "true_false"


class AnswerOption(BaseModel):
    """1. A single answer option in a multiple-choice question."""

    model_config = ConfigDict(extra="forbid")

    label: AnswerLabel
    text: str = Field(..., min_length=1, max_length=2000)


class QuestionInput(BaseModel):
    """2. Normalized input contract for a technical troubleshooting question."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=1, max_length=128)
    question_text: str = Field(..., min_length=3, max_length=8000)
    options: list[AnswerOption] = Field(..., min_length=2, max_length=4)
    question_type: QuestionType = QuestionType.SINGLE_CHOICE
    domain_hint: str | None = None
    time_budget_seconds: float = Field(default=60.0, gt=5.0, le=90.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("options")
    @classmethod
    def validate_unique_labels(cls, v: list[AnswerOption]) -> list[AnswerOption]:
        labels = [opt.label for opt in v]
        if len(labels) != len(set(labels)):
            raise ValueError("Duplicate answer option labels detected")
        return v


class RetrievedDocument(BaseModel):
    """3. Raw retrieved document/chunk from a single retrieval channel (Dense/BM25/Metadata)."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    parent_id: str
    doc_id: str
    source_title: str
    section_path: str = ""
    page_start: int | None = None
    page_end: int | None = None
    text: str
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Evidence(BaseModel):
    """4. Sanitized, reranked, and expanded evidence snippet passed to the agent."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    chunk_id: str
    parent_id: str
    source_title: str
    section_path: str
    page_range: str
    rerank_score: float = Field(..., ge=0.0, le=1.0)
    retrieval_channel: Literal[
        "mandatory_hybrid",
        "tool_search",
        "option_search",
        "error_code_exact",
    ]
    content: str = Field(..., min_length=1, max_length=6000)
    linked_options: list[AnswerLabel] = Field(default_factory=list)
    figure_id: str | None = None
    figure_path: str | None = None
    book_page: int | None = None


class RetrievalRequest(BaseModel):
    """5. Structured retrieval request dispatched to the Hybrid Retrieval Engine."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    query: str = Field(..., min_length=1, max_length=1000)
    options: list[AnswerOption] = Field(default_factory=list)
    mode: Literal[
        "mandatory_hybrid",
        "option_aware",
        "error_code_exact",
        "parent_expand",
    ] = "mandatory_hybrid"
    domain_filter: str = "all"
    dense_top_k: int = Field(default=30, ge=1, le=100)
    sparse_top_k: int = Field(default=30, ge=1, le=100)
    rrf_top_n: int = Field(default=20, ge=1, le=60)
    rerank_top_k: int = Field(default=5, ge=1, le=15)
    max_context_tokens: int = Field(default=2500, ge=256, le=8192)


class RetrievalResponse(BaseModel):
    """6. Structured response returned by the Hybrid Retrieval Engine."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    query_used: str
    evidences: list[Evidence] = Field(default_factory=list)
    raw_candidates_count: int = Field(..., ge=0)
    max_rerank_score: float = Field(default=0.0, ge=0.0, le=1.0)
    mandatory_gate_passed: bool = True
    latency_ms: float = Field(..., ge=0.0)


class ToolCall(BaseModel):
    """7. Normalized tool invocation produced by the Main Agent parser."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    tool_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    args_hash: str
    step_index: int = Field(..., ge=0)


class ToolResult(BaseModel):
    """8. Standardized tool execution envelope returned by the Tool Executor."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    tool_name: str
    status: Literal["ok", "error", "timeout", "duplicate_skipped", "blocked"]
    data: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    latency_ms: float = Field(..., ge=0.0)
    truncated: bool = False


class AgentState(BaseModel):
    """9. Full explicit FSM state for a single bounded ReAct inference run."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    current_phase: Literal[
        "INIT",
        "MANDATORY_RETRIEVAL",
        "PLAN_ACT",
        "TOOL_EXECUTION",
        "VERIFICATION",
        "DECISION_FUSION",
        "OUTPUT_VALIDATION",
        "COMPLETED",
        "FAILED_FALLBACK",
    ] = "INIT"
    mandatory_retrieval_executed: bool = False
    step_count: int = Field(default=0, ge=0)
    tool_call_count: int = Field(default=0, ge=0)
    parse_error_count: int = Field(default=0, ge=0)
    tokens_used_prompt: int = Field(default=0, ge=0)
    tokens_used_completion: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    max_steps: int = Field(default=4, ge=1)
    max_tool_calls: int = Field(default=3, ge=0)
    time_budget_seconds: float = Field(default=60.0, gt=0.0, le=90.0)
    evidences: list[Evidence] = Field(default_factory=list)
    tool_history: list[tuple[ToolCall, ToolResult]] = Field(default_factory=list)
    seen_call_hashes: set[str] = Field(default_factory=set)
    main_candidate: AnswerLabel | None = None
    main_candidates: list[AnswerLabel] = Field(default_factory=list)
    main_option_probs: dict[AnswerLabel, float] = Field(default_factory=dict)
    main_rationale: str = ""
    stop_reason: str | None = None

    @model_validator(mode="after")
    def sync_main_candidates(self) -> AgentState:
        if self.main_candidates:
            self.main_candidates = canonicalize_answer_labels(self.main_candidates)
            if self.main_candidate is None or self.main_candidate not in self.main_candidates:
                self.main_candidate = self.main_candidates[0]
        elif self.main_candidate is not None:
            self.main_candidates = [self.main_candidate]
        return self


class VerificationResult(BaseModel):
    """10. Evidence-grounded audit result from the conditional Verification Agent."""

    model_config = ConfigDict(extra="forbid")

    triggered: bool
    trigger_reason: str = ""
    independent_answer: AnswerLabel | None = None
    independent_answers: list[AnswerLabel] = Field(default_factory=list)
    verdict: Literal[
        "AGREE",
        "DISAGREE",
        "INSUFFICIENT_EVIDENCE",
        "SKIPPED",
        "ERROR",
    ] = "SKIPPED"
    contradiction_found: bool = False
    verifier_option_probs: dict[AnswerLabel, float] = Field(default_factory=dict)
    key_evidence_ids: list[str] = Field(default_factory=list)
    audit_note: str = ""
    latency_ms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def sync_independent_answers(self) -> VerificationResult:
        if self.independent_answers:
            self.independent_answers = canonicalize_answer_labels(self.independent_answers)
            if (
                self.independent_answer is None
                or self.independent_answer not in self.independent_answers
            ):
                self.independent_answer = self.independent_answers[0]
        elif self.independent_answer is not None:
            self.independent_answers = [self.independent_answer]
        return self


class InferenceMetrics(BaseModel):
    """11. Operational latency, token usage, and resource metrics per question."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    total_latency_ms: float = Field(..., ge=0.0)
    retrieval_latency_ms: float = Field(..., ge=0.0)
    main_llm_latency_ms: float = Field(..., ge=0.0)
    tool_latency_ms: float = Field(..., ge=0.0)
    verifier_latency_ms: float = Field(default=0.0, ge=0.0)
    steps_executed: int = Field(..., ge=0)
    tool_calls_executed: int = Field(..., ge=0)
    tool_calls_succeeded: int = Field(..., ge=0)
    prompt_tokens: int = Field(..., ge=0)
    completion_tokens: int = Field(..., ge=0)
    peak_ram_mb: float | None = None
    peak_vram_mb: float | None = None
    fallback_triggered: bool = False


class FinalAnswer(BaseModel):
    """12. Complete internal output after Decision Fusion and Output Validation."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    answer: AnswerLabel
    answers: list[AnswerLabel] = Field(default_factory=list)
    question_type: QuestionType = QuestionType.SINGLE_CHOICE
    fusion_scores: dict[AnswerLabel, float]
    mandatory_retrieval_executed: bool
    cited_evidence_ids: list[str] = Field(default_factory=list)
    used_tools: list[str] = Field(default_factory=list)
    verification: VerificationResult
    rationale: str
    fallback_used: bool = False
    metrics: InferenceMetrics
    timestamp_utc: datetime

    @field_validator("mandatory_retrieval_executed", mode="before")
    @classmethod
    def validate_mandatory_retrieval_flag_is_explicit_bool(cls, v: Any) -> bool:
        if not isinstance(v, bool):
            raise ValueError(
                "mandatory_retrieval_executed must be an explicit boolean (True/False)"
            )
        return v

    @model_validator(mode="after")
    def validate_final_answer_consistency(self) -> FinalAnswer:
        if self.metrics.question_id != self.question_id:
            raise ValueError(
                f"metrics.question_id ({self.metrics.question_id!r}) must match "
                f"FinalAnswer.question_id ({self.question_id!r})"
            )
        if not self.answers:
            self.answers = [self.answer]
        else:
            self.answers = canonicalize_answer_labels(self.answers)
            if self.answer not in self.answers:
                raise ValueError(
                    f"FinalAnswer.answer ({self.answer.value!r}) must be present in "
                    f"FinalAnswer.answers ({[lbl.value for lbl in self.answers]!r})"
                )
        if self.question_type != QuestionType.MULTI_CHOICE and len(self.answers) > 1:
            raise ValueError(
                f"FinalAnswer with question_type={self.question_type.value!r} "
                f"cannot contain multiple answers: {[lbl.value for lbl in self.answers]!r}"
            )
        if not self.mandatory_retrieval_executed:
            warnings.warn(
                "FinalAnswer created with mandatory_retrieval_executed=False; "
                "Mandatory Retrieval Gate (CON-003/FR-003) is required for competition runs.",
                UserWarning,
                stacklevel=2,
            )
        return self

    def formatted_answer(
        self,
        *,
        delimiter: str = ",",
        lowercase: bool = False,
    ) -> str:
        """Render canonical answer string (``'A'`` for single, ``'A,B,D'`` for multi-choice)."""
        return format_answer_labels(
            self.answers or [self.answer],
            delimiter=delimiter,
            lowercase=lowercase,
        )


class ParameterComponentEntry(BaseModel):
    """Individual model or non-neural component entry inside ``ParameterManifest``."""

    model_config = ConfigDict(extra="forbid")

    component: str
    model_name: str
    revision: str
    local_path: str
    is_neural: bool = True
    unique_parameters: int = Field(..., ge=0)
    raw_stored_parameters: int = Field(..., ge=0)
    trainable_parameters: int = Field(default=0, ge=0)
    adapter_state: Literal["none", "merged", "unmerged"] = "none"
    quantization_runtime: str = "none"
    license: str
    verification_status: Literal[
        "VERIFIED_LOCAL",
        "METADATA_CHECKED",
        "PENDING_LOCAL_COUNT",
        "NON_NEURAL_VERIFIED",
    ]

    @model_validator(mode="after")
    def validate_component_counts(self) -> ParameterComponentEntry:
        if self.unique_parameters > self.raw_stored_parameters:
            raise ValueError(
                f"Component {self.component!r} unique_parameters ({self.unique_parameters}) "
                f"cannot exceed raw_stored_parameters ({self.raw_stored_parameters})"
            )
        if not self.is_neural and (
            self.unique_parameters > 0 or self.raw_stored_parameters > 0
        ):
            raise ValueError(
                f"Non-neural component {self.component!r} must report 0 parameters"
            )
        return self


class ParameterManifest(BaseModel):
    """13. Audit manifest enforcing the hard <= 7,000,000,000 neural parameter budget."""

    model_config = ConfigDict(extra="forbid")

    manifest_version: str
    generated_at_utc: datetime
    max_allowed_parameters: int = Field(
        default=MAX_ALLOWED_PARAMETERS,
        gt=0,
        le=MAX_ALLOWED_PARAMETERS,
    )
    total_unique_parameters: int = Field(..., ge=0)
    total_raw_stored_parameters: int = Field(..., ge=0)
    compliant_unique: bool
    compliant_raw: bool
    components: list[ParameterComponentEntry]

    @model_validator(mode="after")
    def validate_compliance_flags(self) -> ParameterManifest:
        if self.total_unique_parameters > self.total_raw_stored_parameters:
            raise ValueError(
                f"total_unique_parameters ({self.total_unique_parameters}) cannot exceed "
                f"total_raw_stored_parameters ({self.total_raw_stored_parameters})"
            )
        if self.compliant_unique and self.total_unique_parameters > self.max_allowed_parameters:
            raise ValueError(
                f"compliant_unique cannot be True when total_unique_parameters "
                f"({self.total_unique_parameters}) exceeds {self.max_allowed_parameters}"
            )
        if self.compliant_raw and self.total_raw_stored_parameters > self.max_allowed_parameters:
            raise ValueError(
                f"compliant_raw cannot be True when total_raw_stored_parameters "
                f"({self.total_raw_stored_parameters}) exceeds {self.max_allowed_parameters}"
            )
        return self


CORE_CONTRACT_MODELS: tuple[type[BaseModel], ...] = (
    AnswerOption,
    QuestionInput,
    RetrievedDocument,
    Evidence,
    RetrievalRequest,
    RetrievalResponse,
    ToolCall,
    ToolResult,
    AgentState,
    VerificationResult,
    InferenceMetrics,
    FinalAnswer,
    ParameterManifest,
)


def export_json_schemas(output_dir: Path) -> dict[str, Path]:
    """Export JSON Schemas (Draft 2020-12) for all 13 core data contracts."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    exported: dict[str, Path] = {}
    for model_cls in CORE_CONTRACT_MODELS:
        schema = model_cls.model_json_schema()
        schema_with_meta = {"$schema": JSON_SCHEMA_DRAFT_2020_12, **schema}
        schema_path = target_dir / f"{model_cls.__name__}.schema.json"
        schema_path.write_text(
            json.dumps(schema_with_meta, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        exported[model_cls.__name__] = schema_path
    return exported
