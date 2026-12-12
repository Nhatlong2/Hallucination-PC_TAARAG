"""Selectable Stack B Demo Pipeline Profiles & Thread-Safe Runtime Router.

Exposes the usable Single-LLM Stack B offline configurations for ``demo/server.py``,
explicitly prioritizing the 4 highest-scoring configurations from the Colab OCR v3
evaluation (``notebooks/colab_e04_mc_and_fast_path_t4.ipynb``, index
``idx-hms2006-remediation-c47da4de``, 100 questions), alongside additional usable
Single-LLM Stack B agentic configurations (``E06`` and the legacy ``E05`` MVP).

Design guarantees:
- Adds **0 neural parameters**: all profiles share the single preloaded
  ``HybridRetrievalEngine`` and single ``LocalLLMClient`` (Stack B ``<= 7B`` strict raw).
- Strictly preserves ``mandatory_retrieval_executed=True`` (``CON-003``): ``E00`` (No-RAG)
  and Dual-LLM / Fine-Tuned modes (``E07``/``E08``/``E09``) are never exposed.
- Atomic per-request snapshotting ensures switching the active profile via
  ``POST /api/demo/config`` never mutates or corrupts an in-flight inference call.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from src.config.loader import (
    AppConfig,
    FastPathConfig,
    MultiChoiceBinaryMode,
)
from src.contracts.models import AgentState, FinalAnswer, QuestionInput

PipelineCallable = Callable[[QuestionInput], tuple[FinalAnswer, AgentState]]
ProfileGroup = Literal["priority_colab_top4", "additional_stack_b"]
ExperimentMode = Literal["E06", "E04", "E05"]
FastPathSetting = Literal["auto", "off"]

DEFAULT_DEMO_PIPELINE_PROFILE_ID = "adaptive_fast_path_off"
DEFAULT_FAST_PATH_RERANK_THRESHOLD = 0.45
DEFAULT_MAX_META_ENTRIES = 64
DEMO_EXEC_TOKEN_META_KEY = "_demo_exec_token"
DEMO_PROFILE_META_KEY = "_demo_profile_id"

_FORBIDDEN_PROFILE_REASONS: dict[str, str] = {
    "e00": "E00 (No-RAG) bị cấm vì vi phạm cổng truy xuất bắt buộc CON-003.",
    "e07": (
        "E07 yêu cầu máy chủ Verifier Dual-LLM thứ hai "
        "(không thuộc cấu hình demo Stack B hiện tại)."
    ),
    "e08": (
        "E08 yêu cầu máy chủ Verifier Dual-LLM thứ hai "
        "(không thuộc cấu hình demo Stack B hiện tại)."
    ),
    "e09": "E09 yêu cầu checkpoint fine-tune đã hợp nhất và phê duyệt cổng FT.",
}


@dataclass(frozen=True)
class ColabBenchmarkMetrics:
    """Verified metrics from Colab OCR v3 evaluation (100 questions, never fabricated)."""

    eval_suite: str
    index_id: str
    total_questions: int
    overall_exact_match: str
    accuracy_pct: float
    macro_f1: float
    sc: str
    tf: str
    mc: str
    p99_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_suite": self.eval_suite,
            "index_id": self.index_id,
            "total_questions": self.total_questions,
            "overall_exact_match": self.overall_exact_match,
            "accuracy_pct": self.accuracy_pct,
            "macro_f1": self.macro_f1,
            "sc": self.sc,
            "tf": self.tf,
            "mc": self.mc,
            "p99_s": self.p99_s,
        }


@dataclass(frozen=True)
class DemoPipelineProfile:
    """Immutable metadata describing one usable Stack B localhost demo pipeline profile."""

    profile_id: str
    label: str
    short_label: str
    group: ProfileGroup
    priority_rank: int | None
    experiment_id: ExperimentMode
    fast_path_mode: FastPathSetting
    mc_binary_mode: MultiChoiceBinaryMode
    supports_tools: bool
    adaptive_retrieval: bool
    adaptive_tools: bool
    description: str
    colab_metrics: ColabBenchmarkMetrics | None = None

    def to_dict(self, *, fast_path_rerank_threshold: float | None = None) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "label": self.label,
            "short_label": self.short_label,
            "group": self.group,
            "priority_rank": self.priority_rank,
            "recommended": self.group == "priority_colab_top4",
            "is_default": self.profile_id == DEFAULT_DEMO_PIPELINE_PROFILE_ID,
            "experiment_id": self.experiment_id,
            "fast_path_mode": self.fast_path_mode,
            "fast_path_rerank_threshold": (
                round(float(fast_path_rerank_threshold), 4)
                if (self.fast_path_mode == "auto" and fast_path_rerank_threshold is not None)
                else None
            ),
            "mc_binary_mode": self.mc_binary_mode,
            "supports_tools": self.supports_tools,
            "adaptive_retrieval": self.adaptive_retrieval,
            "adaptive_tools": self.adaptive_tools,
            "description": self.description,
            "colab_metrics": self.colab_metrics.to_dict() if self.colab_metrics else None,
        }


DEMO_PIPELINE_PROFILES: tuple[DemoPipelineProfile, ...] = (
    # ---- Priority Group: Top 4 highest-scoring Colab OCR v3 configurations ----
    DemoPipelineProfile(
        profile_id="adaptive_fast_path_off",
        label="Adaptive Fast-Path (E06 · fast_path=auto · mc=off)",
        short_label="Adaptive Fast-Path",
        group="priority_colab_top4",
        priority_rank=1,
        experiment_id="E06",
        fast_path_mode="auto",
        mc_binary_mode="off",
        supports_tools=True,
        adaptive_retrieval=True,
        adaptive_tools=True,
        description=(
            "Ưu tiên #1 Colab OCR v3: Câu lý thuyết có bằng chứng mạnh đi nhánh nhanh E04 "
            "(0 tool schema); câu tính toán, IPv4/CIDR, Modbus/hex, mã lỗi hoặc bằng chứng "
            "yếu tự chuyển sang E06 ReAct + công cụ P0."
        ),
        colab_metrics=ColabBenchmarkMetrics(
            eval_suite="Colab OCR v3 (100Q)",
            index_id="idx-hms2006-remediation-c47da4de",
            total_questions=100,
            overall_exact_match="86/100 (86.0%)",
            accuracy_pct=86.0,
            macro_f1=0.9071,
            sc="61/70",
            tf="12/13",
            mc="13/17",
            p99_s=46.05,
        ),
    ),
    DemoPipelineProfile(
        profile_id="adaptive_fast_path_additive",
        label="Adaptive Fast-Path + additive_only (E06 · fast_path=auto)",
        short_label="Adaptive Fast-Path + add",
        group="priority_colab_top4",
        priority_rank=2,
        experiment_id="E06",
        fast_path_mode="auto",
        mc_binary_mode="additive_only",
        supports_tools=True,
        adaptive_retrieval=True,
        adaptive_tools=True,
        description=(
            "Ưu tiên #2 Colab OCR v3 (Macro F1 cao nhất 0.9078): Định tuyến nhanh E04 / "
            "Agentic E06 có công cụ P0, kết hợp kiểm tra bổ sung phương án MC có bằng chứng "
            "(additive_only, tối đa 2 lượt kiểm độc lập)."
        ),
        colab_metrics=ColabBenchmarkMetrics(
            eval_suite="Colab OCR v3 (100Q)",
            index_id="idx-hms2006-remediation-c47da4de",
            total_questions=100,
            overall_exact_match="86/100 (86.0%)",
            accuracy_pct=86.0,
            macro_f1=0.9078,
            sc="61/70",
            tf="12/13",
            mc="13/17",
            p99_s=45.15,
        ),
    ),
    DemoPipelineProfile(
        profile_id="e04_off",
        label="E04 One-Shot RAG (mc=off)",
        short_label="E04 (mc=off)",
        group="priority_colab_top4",
        priority_rank=3,
        experiment_id="E04",
        fast_path_mode="off",
        mc_binary_mode="off",
        supports_tools=False,
        adaptive_retrieval=False,
        adaptive_tools=False,
        description=(
            "Ưu tiên #3 Colab OCR v3 (P99 thấp nhất 41.15s): Truy xuất Hybrid + Reranker + "
            "Option-Aware một lượt gọn nhẹ (0 tool schema, không gọi công cụ tính toán P0)."
        ),
        colab_metrics=ColabBenchmarkMetrics(
            eval_suite="Colab OCR v3 (100Q)",
            index_id="idx-hms2006-remediation-c47da4de",
            total_questions=100,
            overall_exact_match="86/100 (86.0%)",
            accuracy_pct=86.0,
            macro_f1=0.9060,
            sc="61/70",
            tf="12/13",
            mc="13/17",
            p99_s=41.15,
        ),
    ),
    DemoPipelineProfile(
        profile_id="e04_additive_only",
        label="E04 + additive_only (One-Shot RAG)",
        short_label="E04 + additive",
        group="priority_colab_top4",
        priority_rank=4,
        experiment_id="E04",
        fast_path_mode="off",
        mc_binary_mode="additive_only",
        supports_tools=False,
        adaptive_retrieval=False,
        adaptive_tools=False,
        description=(
            "Ưu tiên #4 Colab OCR v3: E04 One-Shot Hybrid+Reranker+Option-Aware (0 tool schema) "
            "kết hợp bước additive_only cho câu nhiều đáp án để bổ sung phương án có căn cứ."
        ),
        colab_metrics=ColabBenchmarkMetrics(
            eval_suite="Colab OCR v3 (100Q)",
            index_id="idx-hms2006-remediation-c47da4de",
            total_questions=100,
            overall_exact_match="86/100 (86.0%)",
            accuracy_pct=86.0,
            macro_f1=0.9067,
            sc="61/70",
            tf="12/13",
            mc="13/17",
            p99_s=41.23,
        ),
    ),
    # ---- Additional Usable Single-LLM Stack B Configurations ----
    DemoPipelineProfile(
        profile_id="e06_off",
        label="E06 Agentic + Adaptive (fast_path=off · mc=off)",
        short_label="E06 Adaptive",
        group="additional_stack_b",
        priority_rank=None,
        experiment_id="E06",
        fast_path_mode="off",
        mc_binary_mode="off",
        supports_tools=True,
        adaptive_retrieval=True,
        adaptive_tools=True,
        description=(
            "Cấu hình bổ sung: Luôn chạy vòng ReAct có lọc công cụ thích ứng (≤10 P0 tools) "
            "và viết lại truy vấn FR-016 khi bằng chứng yếu (tắt Fast-Path)."
        ),
        colab_metrics=None,
    ),
    DemoPipelineProfile(
        profile_id="e06_additive_only",
        label="E06 + additive_only (fast_path=off)",
        short_label="E06 + additive",
        group="additional_stack_b",
        priority_rank=None,
        experiment_id="E06",
        fast_path_mode="off",
        mc_binary_mode="additive_only",
        supports_tools=True,
        adaptive_retrieval=True,
        adaptive_tools=True,
        description=(
            "Cấu hình bổ sung: Luôn chạy E06 ReAct + lọc công cụ thích ứng và bổ sung bước "
            "kiểm tra độc lập additive_only cho câu nhiều đáp án."
        ),
        colab_metrics=None,
    ),
    DemoPipelineProfile(
        profile_id="e05_mvp",
        label="E05 Agentic MVP (14 P0 Tools tĩnh)",
        short_label="E05 MVP",
        group="additional_stack_b",
        priority_rank=None,
        experiment_id="E05",
        fast_path_mode="off",
        mc_binary_mode="off",
        supports_tools=True,
        adaptive_retrieval=False,
        adaptive_tools=False,
        description=(
            "Cấu hình mặc định trước đây của demo: Vòng ReAct chuẩn với toàn bộ 14 công cụ "
            "P0 tĩnh (tắt Fast-Path, tắt lọc công cụ động và tắt additive_only)."
        ),
        colab_metrics=None,
    ),
)

DEMO_PIPELINE_PROFILES_BY_ID: dict[str, DemoPipelineProfile] = {
    spec.profile_id: spec for spec in DEMO_PIPELINE_PROFILES
}
DEMO_PIPELINE_PROFILE_IDS: tuple[str, ...] = tuple(
    spec.profile_id for spec in DEMO_PIPELINE_PROFILES
)
PRIORITY_COLAB_PROFILE_IDS: tuple[str, ...] = tuple(
    spec.profile_id
    for spec in DEMO_PIPELINE_PROFILES
    if spec.group == "priority_colab_top4"
)


def validate_fast_path_threshold(raw: Any) -> float:
    """Validate Step-0 rerank score threshold in ``[0.0, 1.0]``."""
    if isinstance(raw, bool):
        raise ValueError("fast_path_rerank_threshold must be a finite float in [0.0, 1.0].")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid fast_path_rerank_threshold {raw!r}: expected float in [0.0, 1.0]."
        ) from exc
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(
            f"fast_path_rerank_threshold ({value}) must be finite and within [0.0, 1.0]."
        )
    return value


def resolve_demo_profile_id(
    raw: Any,
    *,
    allow_default_on_empty: bool = False,
) -> str:
    """Validate and normalize a demo pipeline profile identifier against the allowlist."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if allow_default_on_empty:
            return DEFAULT_DEMO_PIPELINE_PROFILE_ID
        raise ValueError(
            "Thiếu mã cấu hình (profile_id). Các cấu hình hợp lệ: "
            + ", ".join(DEMO_PIPELINE_PROFILE_IDS)
        )
    if not isinstance(raw, str):
        raise ValueError("profile_id phải là chuỗi ký tự hợp lệ.")
    cleaned = raw.strip().lower()
    if cleaned in DEMO_PIPELINE_PROFILES_BY_ID:
        return cleaned
    if cleaned in _FORBIDDEN_PROFILE_REASONS:
        raise ValueError(
            f"Cấu hình {raw!r} không được hỗ trợ trong demo Stack B: "
            f"{_FORBIDDEN_PROFILE_REASONS[cleaned]}"
        )
    raise ValueError(
        f"Cấu hình không hợp lệ: {raw!r}. Các cấu hình có thể sử dụng: "
        + ", ".join(DEMO_PIPELINE_PROFILE_IDS)
    )


def _summarize_fast_path_decision(decision: Any, question_id: str) -> dict[str, Any] | None:
    if decision is None or getattr(decision, "question_id", None) != question_id:
        return None
    return {
        "mode": str(getattr(decision, "mode", "off")),
        "route": str(getattr(decision, "route", "")),
        "reasons": [str(r) for r in (getattr(decision, "reasons", None) or [])][:6],
        "max_rerank_score": round(float(getattr(decision, "max_rerank_score", 0.0) or 0.0), 4),
        "evidence_count": int(getattr(decision, "evidence_count", 0) or 0),
        "weak_evidence_threshold": round(
            float(getattr(decision, "weak_evidence_threshold", 0.45) or 0.45), 4
        ),
    }


def _summarize_mc_decomposition(result: Any, question_id: str) -> dict[str, Any] | None:
    if result is None or getattr(result, "question_id", None) != question_id:
        return None
    return {
        "mode": str(getattr(result, "mode", "off")),
        "evaluated": bool(getattr(result, "evaluated", False)),
        "applied": bool(getattr(result, "applied", False)),
        "changed": bool(getattr(result, "changed", False)),
        "skip_reason": getattr(result, "skip_reason", None),
        "decision_reason": str(getattr(result, "decision_reason", "") or ""),
        "baseline_labels": [
            lbl.value if hasattr(lbl, "value") else str(lbl)
            for lbl in (getattr(result, "baseline_labels", None) or [])
        ],
        "final_labels": [
            lbl.value if hasattr(lbl, "value") else str(lbl)
            for lbl in (getattr(result, "final_labels", None) or [])
        ],
        "checked_labels": [
            lbl.value if hasattr(lbl, "value") else str(lbl)
            for lbl in (getattr(result, "checked_labels", None) or [])
        ],
        "calls_made": int(getattr(result, "calls_made", 0) or 0),
        "timed_out": bool(getattr(result, "timed_out", False)),
        "backend_error": bool(getattr(result, "backend_error", False)),
    }


def _summarize_tool_alignment(result: Any) -> dict[str, Any] | None:
    if result is None or not bool(getattr(result, "applied", False)):
        return None
    orig = getattr(result, "original_label", None)
    aligned = getattr(result, "aligned_label", None)
    return {
        "applied": True,
        "original_label": orig.value if hasattr(orig, "value") else (str(orig) if orig else None),
        "aligned_label": (
            aligned.value if hasattr(aligned, "value") else (str(aligned) if aligned else None)
        ),
        "matched_tool": getattr(result, "matched_tool", None),
        "matched_target": getattr(result, "matched_target", None),
        "corroborated_by_rationale": bool(getattr(result, "corroborated_by_rationale", False)),
        "reason": str(getattr(result, "reason", "") or ""),
    }


class DemoPipelineRouter:
    """Thread-safe runtime dispatcher across usable Stack B demo pipeline profiles."""

    def __init__(
        self,
        *,
        pipelines_by_id: Mapping[str, PipelineCallable],
        default_profile_id: str = DEFAULT_DEMO_PIPELINE_PROFILE_ID,
        fast_path_rerank_threshold: float = DEFAULT_FAST_PATH_RERANK_THRESHOLD,
        max_trace_records: int = DEFAULT_MAX_META_ENTRIES,
    ) -> None:
        self._fast_path_rerank_threshold = validate_fast_path_threshold(
            fast_path_rerank_threshold
        )
        canonical_default = resolve_demo_profile_id(
            default_profile_id, allow_default_on_empty=True
        )
        missing = [pid for pid in DEMO_PIPELINE_PROFILE_IDS if pid not in pipelines_by_id]
        if missing:
            raise ValueError(
                f"DemoPipelineRouter missing required pipeline builders for: {missing}"
            )
        self._pipelines: dict[str, PipelineCallable] = {
            pid: pipelines_by_id[pid] for pid in DEMO_PIPELINE_PROFILE_IDS
        }
        self._default_profile_id = canonical_default
        self._active_profile_id = canonical_default
        self._lock = threading.Lock()
        self._in_flight = 0
        self._max_trace_records = max(1, int(max_trace_records))
        self._max_pending_records = max(64, self._max_trace_records * 2)
        self._pending_by_token: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._unbound_by_qid: dict[str, deque[dict[str, Any]]] = {}
        self._meta_by_trace_id: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._latest_meta_by_qid: dict[str, str] = {}

    @classmethod
    def build_live(
        cls,
        *,
        llm_client: Any,
        retrieval_engine: Any,
        config: AppConfig,
        audit_logger: Any | None = None,
        hw_monitor: Any | None = None,
        env_name: str | None = None,
        default_profile_id: str = DEFAULT_DEMO_PIPELINE_PROFILE_ID,
        fast_path_rerank_threshold: float = DEFAULT_FAST_PATH_RERANK_THRESHOLD,
        demo_hard_timeout_s: float = 180.0,
        demo_soft_time_cap_s: float = 150.0,
        demo_llm_timeout_s: float = 120.0,
        e04_max_tokens: int | None = None,
        clock: Callable[[], float] | None = None,
    ) -> DemoPipelineRouter:
        """Instantiate all 7 Stack B pipelines sharing one retrieval engine & LLM client."""
        from src.evaluation.baselines import OneShotRAGPipeline
        from src.evaluation.runner import (
            build_e05_agentic_pipeline,
            build_e06_adaptive_pipeline,
        )

        threshold = validate_fast_path_threshold(fast_path_rerank_threshold)
        mc_req_timeout = (
            min(
                20.0,
                max(
                    float(config.mc_binary_decomposition.request_timeout_s),
                    min(20.0, float(demo_llm_timeout_s)),
                ),
            )
            if demo_hard_timeout_s > 60.0
            else float(config.mc_binary_decomposition.request_timeout_s)
        )
        effective_e04_tokens = (
            max(32, int(e04_max_tokens))
            if e04_max_tokens is not None
            else int(config.budget.force_finalize_max_tokens)
        )

        def _cfg_for(spec: DemoPipelineProfile) -> AppConfig:
            fp_cfg = FastPathConfig(
                mode=spec.fast_path_mode,
                weak_evidence_threshold=threshold,
                enable_tool_triggers=True,
            )
            mc_cfg = config.mc_binary_decomposition.model_copy(
                update={
                    "mode": spec.mc_binary_mode,
                    "request_timeout_s": mc_req_timeout,
                }
            )
            return config.model_copy(
                update={
                    "fast_path": fp_cfg,
                    "mc_binary_decomposition": mc_cfg,
                }
            )

        pipelines: dict[str, PipelineCallable] = {}
        for spec in DEMO_PIPELINE_PROFILES:
            prof_cfg = _cfg_for(spec)
            if spec.experiment_id == "E04":
                pipe_kwargs: dict[str, Any] = {
                    "experiment_id": "E04",
                    "temperature": prof_cfg.llm.temperature,
                    "seed": prof_cfg.llm.seed,
                    "max_tokens": effective_e04_tokens,
                    "timeout_s": demo_llm_timeout_s,
                    "mc_binary_config": prof_cfg.mc_binary_decomposition,
                    "llm_config": prof_cfg.llm,
                    "budget_config": prof_cfg.budget,
                    "hard_timeout_override_s": demo_hard_timeout_s,
                    "soft_time_cap_override_s": demo_soft_time_cap_s,
                    "audit_logger": audit_logger,
                }
                if clock is not None:
                    pipe_kwargs["clock"] = clock
                pipe = OneShotRAGPipeline(llm_client, retrieval_engine, **pipe_kwargs)
                pipelines[spec.profile_id] = pipe.run_question
            elif spec.experiment_id == "E06":
                orch = build_e06_adaptive_pipeline(
                    llm_client=llm_client,
                    retrieval_engine=retrieval_engine,
                    config=prof_cfg,
                    audit_logger=audit_logger,
                    hw_monitor=hw_monitor,
                    env_name=env_name,
                    hard_timeout_override_s=demo_hard_timeout_s,
                    soft_time_cap_override_s=demo_soft_time_cap_s,
                    llm_request_timeout_override_s=demo_llm_timeout_s,
                )
                if clock is not None:
                    orch._clock = clock
                pipelines[spec.profile_id] = orch.run
            else:
                orch = build_e05_agentic_pipeline(
                    llm_client=llm_client,
                    retrieval_engine=retrieval_engine,
                    config=prof_cfg,
                    audit_logger=audit_logger,
                    hw_monitor=hw_monitor,
                    env_name=env_name,
                    hard_timeout_override_s=demo_hard_timeout_s,
                    soft_time_cap_override_s=demo_soft_time_cap_s,
                    llm_request_timeout_override_s=demo_llm_timeout_s,
                )
                if clock is not None:
                    orch._clock = clock
                pipelines[spec.profile_id] = orch.run

        return cls(
            pipelines_by_id=pipelines,
            default_profile_id=default_profile_id,
            fast_path_rerank_threshold=threshold,
        )

    @classmethod
    def build_fixture_smoke(
        cls,
        *,
        audit_logger: Any | None = None,
        default_profile_id: str = DEFAULT_DEMO_PIPELINE_PROFILE_ID,
        fast_path_rerank_threshold: float = DEFAULT_FAST_PATH_RERANK_THRESHOLD,
    ) -> DemoPipelineRouter:
        """Build non-competition smoke pipelines for all 7 profiles (blocked in competition)."""
        from demo.smoke_pipeline import build_fixture_smoke_pipeline

        smoke_with_tools = build_fixture_smoke_pipeline(
            audit_logger=audit_logger, allow_tools=True
        )
        smoke_no_tools = build_fixture_smoke_pipeline(
            audit_logger=audit_logger, allow_tools=False
        )
        pipelines: dict[str, PipelineCallable] = {
            spec.profile_id: (smoke_with_tools if spec.supports_tools else smoke_no_tools)
            for spec in DEMO_PIPELINE_PROFILES
        }
        return cls(
            pipelines_by_id=pipelines,
            default_profile_id=default_profile_id,
            fast_path_rerank_threshold=fast_path_rerank_threshold,
        )

    @property
    def default_profile_id(self) -> str:
        return self._default_profile_id

    @property
    def fast_path_rerank_threshold(self) -> float:
        return self._fast_path_rerank_threshold

    @property
    def active_profile_id(self) -> str:
        with self._lock:
            return self._active_profile_id

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._in_flight > 0

    def active_profile_spec(self) -> DemoPipelineProfile:
        with self._lock:
            return DEMO_PIPELINE_PROFILES_BY_ID[self._active_profile_id]

    def active_profile_dict(self) -> dict[str, Any]:
        return self.active_profile_spec().to_dict(
            fast_path_rerank_threshold=self._fast_path_rerank_threshold
        )

    def available_profiles_dicts(self) -> list[dict[str, Any]]:
        return [
            spec.to_dict(fast_path_rerank_threshold=self._fast_path_rerank_threshold)
            for spec in DEMO_PIPELINE_PROFILES
        ]

    def describe_configs(self) -> dict[str, Any]:
        with self._lock:
            active_id = self._active_profile_id
            busy = self._in_flight > 0
        return {
            "switching_supported": True,
            "active_profile_id": active_id,
            "default_profile_id": self._default_profile_id,
            "active_profile": DEMO_PIPELINE_PROFILES_BY_ID[active_id].to_dict(
                fast_path_rerank_threshold=self._fast_path_rerank_threshold
            ),
            "fast_path_rerank_threshold": self._fast_path_rerank_threshold,
            "in_flight": busy,
            "priority_profile_ids": list(PRIORITY_COLAB_PROFILE_IDS),
            "profiles": self.available_profiles_dicts(),
        }

    def set_active_profile(self, raw_profile_id: Any) -> dict[str, Any]:
        """Atomically validate and switch the active profile for subsequent inference runs."""
        new_id = resolve_demo_profile_id(raw_profile_id, allow_default_on_empty=False)
        with self._lock:
            prev_id = self._active_profile_id
            self._active_profile_id = new_id
            busy = self._in_flight > 0
        spec = DEMO_PIPELINE_PROFILES_BY_ID[new_id]
        return {
            "ok": True,
            "previous_profile_id": prev_id,
            "active_profile_id": new_id,
            "active_profile": spec.to_dict(
                fast_path_rerank_threshold=self._fast_path_rerank_threshold
            ),
            "applies_to_next_request": busy,
            "in_flight": busy,
        }

    def warmup_target(self) -> tuple[DemoPipelineProfile, Any]:
        """Return ``(spec, pipeline_owner)`` for the currently active profile for startup warmup."""
        with self._lock:
            pid = self._active_profile_id
        fn = self._pipelines[pid]
        return DEMO_PIPELINE_PROFILES_BY_ID[pid], getattr(fn, "__self__", None)

    def _build_profile_snapshot(self, spec: DemoPipelineProfile) -> dict[str, Any]:
        return {
            "profile_id": spec.profile_id,
            "label": spec.label,
            "short_label": spec.short_label,
            "group": spec.group,
            "priority_rank": spec.priority_rank,
            "experiment_id": spec.experiment_id,
            "fast_path_mode": spec.fast_path_mode,
            "fast_path_rerank_threshold": (
                self._fast_path_rerank_threshold if spec.fast_path_mode == "auto" else None
            ),
            "mc_binary_mode": spec.mc_binary_mode,
            "supports_tools": spec.supports_tools,
        }

    def prepare_request(
        self,
        exec_token: str,
        *,
        requested_profile_id: str | None = None,
    ) -> str:
        """Atomically snapshot the target profile for one HTTP request keyed by ``exec_token``."""
        validated_pid = (
            resolve_demo_profile_id(requested_profile_id, allow_default_on_empty=False)
            if requested_profile_id is not None
            else None
        )
        with self._lock:
            pid = validated_pid if validated_pid is not None else self._active_profile_id
            spec = DEMO_PIPELINE_PROFILES_BY_ID[pid]
            self._pending_by_token[exec_token] = {
                "profile_id": pid,
                "pipeline_profile": self._build_profile_snapshot(spec),
                "fast_path": None,
                "mc_decomposition": None,
                "tool_alignment": None,
            }
            self._pending_by_token.move_to_end(exec_token)
            while len(self._pending_by_token) > self._max_pending_records:
                self._pending_by_token.popitem(last=False)
            return pid

    def discard_request(self, exec_token: str | None) -> None:
        """Remove an unused pending token (e.g. after HTTP 400/422 payload validation error)."""
        if not exec_token:
            return
        with self._lock:
            self._pending_by_token.pop(exec_token, None)

    def run(self, question: QuestionInput) -> tuple[FinalAnswer, AgentState]:
        """Execute one question on an atomic snapshot of its bound or active profile."""
        raw_token = question.metadata.get(DEMO_EXEC_TOKEN_META_KEY)
        exec_token = raw_token.strip() if isinstance(raw_token, str) and raw_token.strip() else None

        if (
            DEMO_EXEC_TOKEN_META_KEY in question.metadata
            or DEMO_PROFILE_META_KEY in question.metadata
        ):
            clean_meta = {
                k: v
                for k, v in question.metadata.items()
                if k not in {DEMO_EXEC_TOKEN_META_KEY, DEMO_PROFILE_META_KEY}
            }
            clean_question = question.model_copy(update={"metadata": clean_meta})
        else:
            clean_question = question

        with self._lock:
            if exec_token is not None:
                record = self._pending_by_token.get(exec_token)
                if record is None:
                    raise TimeoutError(
                        f"Demo request {clean_question.question_id!r} expired before execution."
                    )
                pid = str(record["profile_id"])
                pipeline_fn = self._pipelines[pid]
            else:
                pid = self._active_profile_id
                spec = DEMO_PIPELINE_PROFILES_BY_ID[pid]
                pipeline_fn = self._pipelines[pid]
                record = {
                    "profile_id": pid,
                    "pipeline_profile": self._build_profile_snapshot(spec),
                    "fast_path": None,
                    "mc_decomposition": None,
                    "tool_alignment": None,
                }
                q_queue = self._unbound_by_qid.setdefault(clean_question.question_id, deque())
                q_queue.append(record)
                while len(q_queue) > 8:
                    q_queue.popleft()
            self._in_flight += 1

        try:
            answer, state = pipeline_fn(clean_question)
            owner = getattr(pipeline_fn, "__self__", None)
            fp_summary = _summarize_fast_path_decision(
                getattr(owner, "last_fast_path_decision", None),
                clean_question.question_id,
            )
            mc_summary = _summarize_mc_decomposition(
                getattr(owner, "last_mc_decomposition_result", None),
                clean_question.question_id,
            )
            align_summary = _summarize_tool_alignment(
                getattr(owner, "last_tool_alignment_result", None)
            )
            with self._lock:
                record["fast_path"] = fp_summary
                record["mc_decomposition"] = mc_summary
                record["tool_alignment"] = align_summary
            return answer, state
        finally:
            with self._lock:
                self._in_flight = max(0, self._in_flight - 1)

    def bind_trace_id(
        self,
        trace_id: str,
        *,
        question_id: str,
        exec_token: str | None = None,
        fallback_profile_id: str | None = None,
    ) -> str:
        """Bind a completed ``/predict`` ``trace_id`` to its exact token (or legacy FIFO)."""
        with self._lock:
            raw_record: dict[str, Any] | None = None
            if exec_token:
                raw_record = self._pending_by_token.pop(exec_token, None)
            else:
                q_queue = self._unbound_by_qid.get(question_id)
                if q_queue:
                    raw_record = q_queue.popleft()
                    if not q_queue:
                        self._unbound_by_qid.pop(question_id, None)

            if raw_record is not None:
                record: dict[str, Any] = {
                    "pipeline_profile": dict(raw_record["pipeline_profile"]),
                    "fast_path": (
                        dict(raw_record["fast_path"]) if raw_record.get("fast_path") else None
                    ),
                    "mc_decomposition": (
                        dict(raw_record["mc_decomposition"])
                        if raw_record.get("mc_decomposition")
                        else None
                    ),
                    "tool_alignment": (
                        dict(raw_record["tool_alignment"])
                        if raw_record.get("tool_alignment")
                        else None
                    ),
                }
            else:
                fb_id = (
                    fallback_profile_id
                    if fallback_profile_id in DEMO_PIPELINE_PROFILES_BY_ID
                    else self._active_profile_id
                )
                record = {
                    "pipeline_profile": self._build_profile_snapshot(
                        DEMO_PIPELINE_PROFILES_BY_ID[fb_id]
                    ),
                    "fast_path": None,
                    "mc_decomposition": None,
                    "tool_alignment": None,
                }
            record["question_id"] = question_id
            self._meta_by_trace_id[trace_id] = record
            self._meta_by_trace_id.move_to_end(trace_id)
            self._latest_meta_by_qid[question_id] = trace_id
            while len(self._meta_by_trace_id) > self._max_trace_records:
                evicted_id, evicted_rec = self._meta_by_trace_id.popitem(last=False)
                evicted_qid = str(evicted_rec.get("question_id", ""))
                if self._latest_meta_by_qid.get(evicted_qid) == evicted_id:
                    self._latest_meta_by_qid.pop(evicted_qid, None)
            return str(record["pipeline_profile"]["profile_id"])

    def get_trace_metadata(
        self,
        *,
        trace_id: str | None = None,
        question_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Read-only lookup for profile / fast-path / MC decomposition trace metadata."""
        with self._lock:
            entry: dict[str, Any] | None = None
            if trace_id:
                entry = self._meta_by_trace_id.get(trace_id)
            elif question_id:
                latest_id = self._latest_meta_by_qid.get(question_id)
                if latest_id is not None:
                    entry = self._meta_by_trace_id.get(latest_id)
            if entry is None:
                return None
            if question_id and entry.get("question_id") != question_id:
                return None
            return {
                "pipeline_profile": dict(entry["pipeline_profile"]),
                "fast_path": dict(entry["fast_path"]) if entry.get("fast_path") else None,
                "mc_decomposition": (
                    dict(entry["mc_decomposition"]) if entry.get("mc_decomposition") else None
                ),
                "tool_alignment": (
                    dict(entry["tool_alignment"]) if entry.get("tool_alignment") else None
                ),
            }

    def enrich_trace(
        self,
        trace: Mapping[str, Any],
        *,
        trace_id: str | None = None,
        question_id: str | None = None,
    ) -> dict[str, Any]:
        """Return a copy of ``trace`` enriched with recorded demo execution metadata."""
        enriched = dict(trace)
        meta = self.get_trace_metadata(
            trace_id=trace_id or str(trace.get("trace_id") or "") or None,
            question_id=question_id or str(trace.get("question_id") or "") or None,
        )
        if meta is not None:
            enriched["pipeline_profile"] = meta["pipeline_profile"]
            enriched["fast_path"] = meta["fast_path"]
            enriched["mc_decomposition"] = meta["mc_decomposition"]
            enriched["tool_alignment"] = meta["tool_alignment"]
        return enriched
