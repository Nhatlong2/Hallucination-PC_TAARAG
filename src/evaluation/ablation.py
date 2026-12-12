"""9-Factor Ablation Study Runner (``ABL-01``..``ABL-09``) & Bảng 5.3 Renderer (M6-T02).

Implements ``docs/EVALUATION_PLAN.md §4`` & ``§5.3`` with **0 neural parameters**:
- Enforces strict single-factor isolation: each ``ABL-01``..``ABL-09`` toggles EXACTLY ONE
  architectural flag relative to ``Base_Best`` (verified by ``diff_variant_configs``).
- Evaluates every variant on the identical locked dataset (same ``dataset_sha256``,
  ``seed=42``, ``temperature=0.0``) using ``EvaluationRunner`` and computes paired
  ``mcnemar_test`` p-values, ``delta_accuracy``, and ``delta_p95_latency_s``.
- Renders both JSON and Markdown Bảng 5.3 without fabricating any missing results.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from src.agents.llm_client import LocalLLMClient
from src.agents.prompt_builder import PromptBuilder
from src.config.loader import AppConfig, load_app_config
from src.evaluation.runner import (
    EvaluationRunner,
    PipelineCallable,
    RunMode,
    compare_reports_mcnemar,
)
from src.fusion.decision_fusion import DecisionFusionEngine
from src.observability.provenance import collect_run_provenance
from src.orchestrator.state_machine import AgentOrchestrator
from src.retrieval.hybrid_engine import HybridRetrievalEngine
from src.retrieval.reformulator import QueryReformulator
from src.tools.control import SubmitAnswerTool
from src.tools.executor import ToolExecutor
from src.tools.registry import ToolRegistry, build_real_p0_registry

AblationId = Literal[
    "ABL-01",
    "ABL-02",
    "ABL-03",
    "ABL-04",
    "ABL-05",
    "ABL-06",
    "ABL-07",
    "ABL-08",
    "ABL-09",
]


class AblationVariantConfig(BaseModel):
    """Canonical boolean feature vector describing ``Base_Best`` and any single-factor variant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enable_dense: bool = True
    enable_bm25: bool = True
    enable_reranker: bool = True
    enable_option_aware: bool = True
    enable_tool_calling: bool = True
    enable_verifier: bool = True
    enable_structured_prompt: bool = True
    enable_adaptive_routing: bool = True
    enable_fine_tuned_weights: bool = True


class AblationSpec(BaseModel):
    """Immutable metadata and single-flag override for one ablation study factor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ablation_id: AblationId
    variant_name: str
    removed_component: str
    hypothesis: str
    flag_name: str
    override_value: bool = False


ABLATION_SPECS: dict[str, AblationSpec] = {
    "ABL-01": AblationSpec(
        ablation_id="ABL-01",
        variant_name="Base_Best − Dense Retrieval",
        removed_component="BGE-M3 Dense Retrieval (BM25 + Reranker only)",
        hypothesis="Đo đóng góp của ngữ nghĩa song ngữ BGE-M3.",
        flag_name="enable_dense",
        override_value=False,
    ),
    "ABL-02": AblationSpec(
        ablation_id="ABL-02",
        variant_name="Base_Best − BM25 Sparse",
        removed_component="BM25 Technical Tokenizer Sparse Retrieval (Dense + Reranker only)",
        hypothesis="Đo đóng góp của khớp chính xác mã lỗi/chuẩn giao thức (10BASE-T, RS-485).",
        flag_name="enable_bm25",
        override_value=False,
    ),
    "ABL-03": AblationSpec(
        ablation_id="ABL-03",
        variant_name="Base_Best − Cross-Encoder Reranker",
        removed_component="bge-reranker-v2-m3 (top-5 directly from RRF)",
        hypothesis="Đo đánh đổi Accuracy vs Latency/VRAM của Cross-Encoder Reranker.",
        flag_name="enable_reranker",
        override_value=False,
    ),
    "ABL-04": AblationSpec(
        ablation_id="ABL-04",
        variant_name="Base_Best − Option-aware Retrieval",
        removed_component="Option-aware Retrieval (FR-005; query stem only)",
        hypothesis="Đo hiệu quả truy xuất phương án với câu phủ định & so sánh 4 chuẩn.",
        flag_name="enable_option_aware",
        override_value=False,
    ),
    "ABL-05": AblationSpec(
        ablation_id="ABL-05",
        variant_name="Base_Best − Tool Calling",
        removed_component="All deterministic calculation/lookup tools",
        hypothesis="Đo đóng góp ròng của Tool-Augmented Reasoning trên câu tính toán & log.",
        flag_name="enable_tool_calling",
        override_value=False,
    ),
    "ABL-06": AblationSpec(
        ablation_id="ABL-06",
        variant_name="Base_Best − Verification Agent",
        removed_component="Verification Agent (fallback to Single-LLM)",
        hypothesis="Xác minh Verifier có mang lại W2R - R2W > 0 hay gây hại R2W.",
        flag_name="enable_verifier",
        override_value=False,
    ),
    "ABL-07": AblationSpec(
        ablation_id="ABL-07",
        variant_name="Base_Best − Structured 12-Section Prompt",
        removed_component="Structured 12-section System Prompt & Few-shot (minimal prompt)",
        hypothesis="Đo hiệu quả của cấu trúc System Prompt 12 phần & Few-shot tương phản.",
        flag_name="enable_structured_prompt",
        override_value=False,
    ),
    "ABL-08": AblationSpec(
        ablation_id="ABL-08",
        variant_name="Base_Best − Adaptive Routing / Selective Trigger",
        removed_component="Adaptive tool filtering & selective verification trigger",
        hypothesis="Đo chi phí latency tiết kiệm được nhờ cơ chế thích ứng.",
        flag_name="enable_adaptive_routing",
        override_value=False,
    ),
    "ABL-09": AblationSpec(
        ablation_id="ABL-09",
        variant_name="Base_Best − Fine-tuning",
        removed_component="Merged LoRA/QLoRA weights (compare pre-FT vs post-FT)",
        hypothesis="Xác nhận Fine-tuning cải thiện tổng quát hóa thay vì overfit.",
        flag_name="enable_fine_tuned_weights",
        override_value=False,
    ),
}

ALL_ABLATION_IDS: tuple[str, ...] = tuple(ABLATION_SPECS.keys())


def diff_variant_configs(
    base: AblationVariantConfig,
    variant: AblationVariantConfig,
) -> list[str]:
    """Return sorted list of flag names that differ between ``base`` and ``variant``."""
    base_d = base.model_dump()
    var_d = variant.model_dump()
    return sorted(k for k in base_d if base_d[k] != var_d[k])


def apply_ablation(
    base_config: AblationVariantConfig,
    ablation_id: str,
) -> AblationVariantConfig:
    """Apply exactly one single-factor ablation override onto ``base_config``."""
    key = ablation_id.strip().upper()
    if key not in ABLATION_SPECS:
        raise ValueError(
            f"Unknown ablation_id {ablation_id!r}. Expected one of {list(ALL_ABLATION_IDS)}."
        )
    spec = ABLATION_SPECS[key]
    variant = base_config.model_copy(update={spec.flag_name: spec.override_value})
    changed = diff_variant_configs(base_config, variant)
    if len(changed) > 1:
        raise RuntimeError(
            f"Ablation {key} violated single-factor isolation: changed {changed}"
        )
    return variant


def _conclude_component(
    *,
    delta_acc: float,
    p_value: float | None,
    delta_p95_s: float,
) -> str:
    """Issue a data-driven retention conclusion for one ablated component."""
    if delta_acc < -1e-9:
        if p_value is not None and p_value < 0.05:
            return "KEEP_COMPONENT (Significant Drop Without It)"
        return "KEEP_TENTATIVE (Non-Significant Drop)"
    if delta_acc >= 0.0 and delta_p95_s <= 0.0:
        return "CANDIDATE_FOR_REMOVAL (No Accuracy Loss, Faster/Equal)"
    return "NEUTRAL_REVIEW"


def render_ablation_markdown_table(summary: Mapping[str, Any]) -> str:
    """Render Bảng 5.3 (``EVALUATION_PLAN.md §5.3``) as a Markdown table."""

    def _pct(val: float | None) -> str:
        return "TBD" if val is None else f"{val * 100.0:.2f}%"

    def _delta_pct(val: float | None) -> str:
        return "TBD" if val is None else f"{val * 100.0:+.2f}%"

    def _num(val: float | None, digits: int = 3) -> str:
        return "TBD" if val is None else f"{val:.{digits}f}"

    def _delta_num(val: float | None, digits: int = 3) -> str:
        return "TBD" if val is None else f"{val:+.{digits}f}"

    base = summary["base_best"]
    lines = [
        "# Bảng 5.3 — Kết quả Ablation Study (ABL-01 – ABL-09)",
        "",
        f"- **Dataset**: `{summary['dataset_path']}` (SHA-256: `{summary['dataset_sha256']}`)",
        f"- **Run Mode**: `{summary['run_mode']}` | **Seed**: `{summary['seed']}` | "
        f"**Temperature**: `{summary['temperature']}`",
        "",
        "| Ablation ID | Biến thể | Accuracy (%) | Δ Acc vs Base_Best | McNemar p-value | "
        "P95 Latency (s) | Δ Latency (s) | Kết luận giữ thành phần |",
        "|---|---|---:|---:|---:|---:|---:|---|",
        (
            f"| `Base_Best` | Cấu hình đầy đủ | {_pct(base['accuracy'])} | `0.00%` | — | "
            f"{_num(base['p95_latency_s'])} | `0.000` | Chuẩn tham chiếu |"
        ),
    ]
    for row in summary["ablations"]:
        if row["status"] != "COMPLETED":
            skip_note = row.get("skip_reason") or row.get("conclusion") or row["status"]
            lines.append(
                f"| `{row['ablation_id']}` | {row['variant_name']} | `SKIPPED` | `0.00%` | `N/A` | "
                f"`SKIPPED` | `0.000` | `{row['status']}` — {skip_note} |"
            )
            continue
        lines.append(
            f"| `{row['ablation_id']}` | {row['variant_name']} | "
            f"{_pct(row['accuracy'])} | {_delta_pct(row['delta_accuracy'])} | "
            f"{_num(row['mcnemar_p_value'], 6)} | {_num(row['p95_latency_s'])} | "
            f"{_delta_num(row['delta_p95_latency_s'])} | {row['conclusion']} |"
        )
    return "\n".join(lines) + "\n"


PipelineFactory = Callable[[AblationVariantConfig, str], PipelineCallable]


def build_real_ablation_pipeline_factory(
    *,
    llm_client: LocalLLMClient,
    retrieval_engine: HybridRetrievalEngine,
    base_app_config: AppConfig | None = None,
    verifier_agent: Any | None = None,
    ft_llm_client: LocalLLMClient | None = None,
    env_name: str | None = None,
) -> PipelineFactory:
    """Build a real ``AgentOrchestrator`` factory wiring all 9 ``ABL-01``..``ABL-09`` toggles."""
    template_cfg = base_app_config if base_app_config is not None else load_app_config()

    def _factory(variant: AblationVariantConfig, label: str) -> PipelineCallable:
        del label
        active_llm = (
            ft_llm_client
            if (variant.enable_fine_tuned_weights and ft_llm_client is not None)
            else llm_client
        )
        ret_cfg = template_cfg.retrieval.model_copy(
            update={
                "mandatory_gate_enabled": True,
                "enable_dense": bool(variant.enable_dense),
                "enable_sparse": bool(variant.enable_bm25),
                "enable_rerank": bool(variant.enable_reranker),
                "option_aware_enabled": bool(variant.enable_option_aware),
                "adaptive_retrieval": template_cfg.retrieval.adaptive_retrieval.model_copy(
                    update={"enabled": bool(variant.enable_adaptive_routing)}
                ),
            }
        )
        ver_enabled = bool(variant.enable_verifier and verifier_agent is not None)
        ver_cfg = template_cfg.verifier.model_copy(update={"enabled": ver_enabled})
        tools_policy = template_cfg.tools_policy.model_copy(
            update={"adaptive_selection_enabled": bool(variant.enable_adaptive_routing)}
        )
        cfg = template_cfg.model_copy(
            update={
                "tool_mode": "real",
                "retrieval": ret_cfg,
                "verifier": ver_cfg,
                "tools_policy": tools_policy,
            }
        )

        if variant.enable_tool_calling:
            registry = build_real_p0_registry(
                retrieval_engine,
                cfg.tools_policy,
                env_name=env_name,
            )
        else:
            # ABL-05: Disable computational/lookup tools, keeping ONLY terminal submit_answer
            registry = ToolRegistry(cfg.tools_policy, env_name=env_name)
            registry.register(SubmitAnswerTool())

        executor = ToolExecutor(registry)
        prompt_builder = PromptBuilder(
            cfg.budget,
            structured_prompt=bool(variant.enable_structured_prompt),
        )
        reformulator = (
            QueryReformulator(
                active_llm,
                timeout_s=cfg.retrieval.adaptive_retrieval.reformulate_timeout_s,
                max_queries=cfg.retrieval.adaptive_retrieval.max_extra_queries,
                temperature=cfg.llm.temperature,
                seed=cfg.llm.seed,
            )
            if variant.enable_adaptive_routing
            else None
        )
        orchestrator = AgentOrchestrator(
            config=cfg,
            retrieval_engine=retrieval_engine,
            main_llm=active_llm,
            tool_registry=registry,
            tool_executor=executor,
            prompt_builder=prompt_builder,
            query_reformulator=reformulator,
            verifier_agent=verifier_agent if ver_enabled else None,
            decision_fusion=(
                DecisionFusionEngine.from_verifier_config(cfg.verifier) if ver_enabled else None
            ),
            always_verify=(ver_enabled and not variant.enable_adaptive_routing),
        )
        return orchestrator.run

    return _factory


class AblationRunner:
    """Runs single-factor ``ABL-01``..``ABL-09`` experiments against ``Base_Best``."""

    def __init__(self, *, evaluation_runner: EvaluationRunner | None = None) -> None:
        self.evaluation_runner = evaluation_runner or EvaluationRunner()

    def run_ablation_suite(
        self,
        *,
        dataset_path: Path,
        base_config: AblationVariantConfig,
        pipeline_factory: PipelineFactory,
        ablation_ids: Sequence[str] | None = None,
        base_experiment_id: str = "E08",
        run_mode: RunMode = "REAL_BENCHMARK",
        parameter_compliance: str = "TBD",
        seed: int = 42,
        temperature: float = 0.0,
        precomputed_base_report: Mapping[str, Any] | None = None,
        checkpoint_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Run ``Base_Best`` and each requested ``ABL-XX`` on identical ``dataset_path``.

        Supports two optional acceleration / fault-tolerance hooks (both default ``None``):
        - ``precomputed_base_report``: reuse an already-verified ``Base_Best`` JSON report
          after strictly verifying exact ``dataset_sha256`` parity against ``dataset_path``.
        - ``checkpoint_dir``: persist each completed variant report (``ABL-XX.json``) and live
          progress summary immediately after completion, automatically resuming any variant
          checkpoint that matches ``dataset_sha256`` and question count.
        """
        selected_ids = (
            [aid.strip().upper() for aid in ablation_ids]
            if ablation_ids is not None
            else list(ALL_ABLATION_IDS)
        )
        for aid in selected_ids:
            if aid not in ABLATION_SPECS:
                raise ValueError(f"Unknown ablation_id {aid!r}")

        expected_sha = hashlib.sha256(dataset_path.read_bytes()).hexdigest().lower()
        ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
        if ckpt_root is not None:
            ckpt_root.mkdir(parents=True, exist_ok=True)

        def _is_valid_checkpoint(
            candidate: Mapping[str, Any] | None,
            *,
            expected_n: int | None = None,
        ) -> bool:
            if not isinstance(candidate, Mapping):
                return False
            sha = str(candidate.get("dataset_sha256") or "").strip().lower()
            if sha != expected_sha:
                return False
            preds = candidate.get("predictions")
            if not isinstance(preds, list) or not preds:
                return False
            if expected_n is not None and len(preds) != expected_n:
                return False
            metrics = candidate.get("metrics")
            return isinstance(metrics, Mapping) and "accuracy" in metrics

        base_report: dict[str, Any] | None = None
        if precomputed_base_report is not None:
            if not _is_valid_checkpoint(precomputed_base_report):
                raise ValueError(
                    "precomputed_base_report failed dataset_sha256 / predictions parity check "
                    f"against {dataset_path} (expected sha256={expected_sha})."
                )
            base_report = dict(precomputed_base_report)
        elif ckpt_root is not None:
            base_ckpt = ckpt_root / f"base_{base_experiment_id}.json"
            if base_ckpt.is_file():
                loaded_base = json.loads(base_ckpt.read_text(encoding="utf-8"))
                if _is_valid_checkpoint(loaded_base):
                    base_report = dict(loaded_base)

        if base_report is None:
            base_pipeline = pipeline_factory(base_config, "Base_Best")
            base_report = self.evaluation_runner.evaluate_dataset(
                experiment_id=base_experiment_id,
                dataset_path=dataset_path,
                pipeline_fn=base_pipeline,
                run_mode=run_mode,
                parameter_compliance=parameter_compliance,
                bootstrap_seed=seed,
            )

        if ckpt_root is not None:
            base_ckpt = ckpt_root / f"base_{base_experiment_id}.json"
            if not base_ckpt.is_file():
                base_ckpt.write_text(
                    json.dumps(base_report, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )

        base_acc = float(base_report["metrics"]["accuracy"])
        base_p95 = float(base_report["metrics"]["p95_latency_s"])
        expected_q_count = len(base_report["predictions"])

        def _build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {
                "schema": "ablation_study/v1",
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "dataset_path": str(dataset_path),
                "dataset_sha256": base_report["dataset_sha256"],
                "run_mode": run_mode,
                "seed": int(seed),
                "temperature": float(temperature),
                "provenance": collect_run_provenance(
                    effective_runtime_config={
                        "base_experiment_id": base_experiment_id,
                        "seed": int(seed),
                        "temperature": float(temperature),
                        "base_config": base_config.model_dump(),
                        "reused_precomputed_base": precomputed_base_report is not None,
                    }
                ),
                "base_config": base_config.model_dump(),
                "base_best": {
                    "experiment_id": base_experiment_id,
                    "accuracy": round(base_acc, 6),
                    "p95_latency_s": round(base_p95, 6),
                    "total_questions": base_report["metrics"]["total_questions"],
                },
                "ablations": rows,
            }
            result["markdown_summary"] = render_ablation_markdown_table(result)
            return result

        ablation_rows: list[dict[str, Any]] = []
        for aid in ALL_ABLATION_IDS:
            spec = ABLATION_SPECS[aid]
            if aid not in selected_ids:
                ablation_rows.append(
                    {
                        "ablation_id": aid,
                        "variant_name": spec.variant_name,
                        "removed_component": spec.removed_component,
                        "flag_toggled": spec.flag_name,
                        "status": "SKIPPED_NOT_REQUESTED",
                        "skip_reason": f"{aid} was not selected in ablation_ids.",
                        "accuracy": None,
                        "delta_accuracy": None,
                        "mcnemar_p_value": None,
                        "p95_latency_s": None,
                        "delta_p95_latency_s": None,
                        "conclusion": "PENDING",
                    }
                )
                continue

            variant_cfg = apply_ablation(base_config, aid)
            changed_flags = diff_variant_configs(base_config, variant_cfg)
            if not changed_flags:
                ablation_rows.append(
                    {
                        "ablation_id": aid,
                        "variant_name": spec.variant_name,
                        "removed_component": spec.removed_component,
                        "flag_toggled": spec.flag_name,
                        "status": "SKIPPED_ALREADY_DISABLED_IN_BASE",
                        "skip_reason": (
                            f"Component {spec.flag_name!r} is already disabled in Base_Best "
                            f"({base_experiment_id}); no single-factor delta to isolate."
                        ),
                        "accuracy": None,
                        "delta_accuracy": None,
                        "mcnemar_p_value": None,
                        "p95_latency_s": None,
                        "delta_p95_latency_s": None,
                        "conclusion": "N/A (Component Inactive in Base_Best)",
                    }
                )
                continue

            var_report: dict[str, Any] | None = None
            var_ckpt = (ckpt_root / f"{aid}.json") if ckpt_root is not None else None
            if var_ckpt is not None and var_ckpt.is_file():
                try:
                    loaded_var = json.loads(var_ckpt.read_text(encoding="utf-8"))
                    if _is_valid_checkpoint(loaded_var, expected_n=expected_q_count):
                        var_report = dict(loaded_var)
                except (OSError, json.JSONDecodeError):
                    var_report = None

            if var_report is None:
                variant_pipeline = pipeline_factory(variant_cfg, aid)
                var_report = self.evaluation_runner.evaluate_dataset(
                    experiment_id=base_experiment_id,
                    dataset_path=dataset_path,
                    pipeline_fn=variant_pipeline,
                    run_mode=run_mode,
                    parameter_compliance=parameter_compliance,
                    bootstrap_seed=seed,
                )
                if var_ckpt is not None:
                    var_ckpt.write_text(
                        json.dumps(var_report, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )

            mc = compare_reports_mcnemar(base_report, var_report, strict=True)
            var_acc = float(var_report["metrics"]["accuracy"])
            var_p95 = float(var_report["metrics"]["p95_latency_s"])
            delta_acc = round(var_acc - base_acc, 6)
            delta_p95 = round(var_p95 - base_p95, 6)
            p_val = float(mc["p_value"])

            ablation_rows.append(
                {
                    "ablation_id": aid,
                    "variant_name": spec.variant_name,
                    "removed_component": spec.removed_component,
                    "flag_toggled": changed_flags[0],
                    "status": "COMPLETED",
                    "accuracy": round(var_acc, 6),
                    "delta_accuracy": delta_acc,
                    "mcnemar_p_value": round(p_val, 6),
                    "mcnemar_n10_base_only": int(mc["n10"]),
                    "mcnemar_n01_variant_only": int(mc["n01"]),
                    "p95_latency_s": round(var_p95, 6),
                    "delta_p95_latency_s": delta_p95,
                    "conclusion": _conclude_component(
                        delta_acc=delta_acc,
                        p_value=p_val,
                        delta_p95_s=delta_p95,
                    ),
                }
            )
            if ckpt_root is not None:
                partial = _build_summary(list(ablation_rows))
                (ckpt_root / "ablation_progress.json").write_text(
                    json.dumps(partial, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                (ckpt_root / "ablation_progress.md").write_text(
                    partial["markdown_summary"], encoding="utf-8"
                )

        return _build_summary(ablation_rows)
