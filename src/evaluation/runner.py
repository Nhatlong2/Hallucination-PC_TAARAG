"""Standardized Evaluation Harness for E00-E09 & Ablation Runs (EVALUATION_PLAN.md).

Computes all 18 official metrics + Verifier metrics + Bootstrap 95% CI, stamps
dataset SHA-256, Git commit SHA, hardware snapshot, ``run_mode`` (``MOCK_TEST``
vs ``REAL_BENCHMARK``), and ``submittable`` flag (``False`` for ``E00``), and
prevents silent overwrites of existing benchmark reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from src.adapters.btc_io import normalize_answer_labels, parse_single_question_request
from src.agents.llm_client import LocalLLMClient
from src.agents.prompt_builder import MALFORMED_PLACEHOLDER_TOOL_NAME
from src.agents.verifier_agent import VerificationAgent
from src.config.loader import (
    AppConfig,
    FastPathMode,
    load_app_config,
    resolve_effective_runtime_budget,
)
from src.contracts.models import (
    AgentState,
    AnswerLabel,
    FinalAnswer,
    QuestionInput,
    QuestionType,
    format_answer_labels,
)
from src.evaluation.baselines import (
    RAG_EXPERIMENT_MODES,
    E00BaselinePipeline,
    OneShotRAGPipeline,
)
from src.evaluation.metrics import (
    QuestionEvalRecord,
    compute_all_metrics,
    score_answer_sets,
)
from src.evaluation.stats_mcnemar import bootstrap_accuracy_ci, mcnemar_test
from src.evaluation.verifier_signals import collect_fusion_signals
from src.fusion.calibration import LogprobCalibrator
from src.fusion.decision_fusion import DecisionFusionConfig, DecisionFusionEngine
from src.observability.audit_logger import StructuredAuditLogger
from src.observability.hw_monitor import HardwareMonitor
from src.observability.provenance import collect_run_provenance
from src.orchestrator.state_machine import AgentOrchestrator
from src.retrieval.hybrid_engine import HybridRetrievalEngine
from src.retrieval.reformulator import QueryReformulator
from src.tools.executor import ToolExecutor
from src.tools.registry import build_real_p0_registry

PipelineCallable = Callable[[QuestionInput], tuple[FinalAnswer, AgentState]]
RunMode = Literal["MOCK_TEST", "SMOKE_TEST", "SYNTHETIC_DATA", "REAL_BENCHMARK"]
RuntimePipelineMode = Literal["e05", "adaptive_fast_path_off"]
VERIFIER_EXPERIMENTS: frozenset[str] = frozenset({"E07", "E08"})

EXPERIMENT_METADATA: dict[str, dict[str, Any]] = {
    "E00": {
        "name": "LLM No-RAG (Internal Baseline Only)",
        "submittable": False,
        "requires_rag": False,
    },
    "E01": {"name": "Dense RAG (BGE-M3 + FAISS)", "submittable": True, "requires_rag": True},
    "E02": {"name": "Hybrid RAG (Dense + BM25 + RRF)", "submittable": True, "requires_rag": True},
    "E03": {
        "name": "Hybrid RAG + Cross-Encoder Reranker",
        "submittable": True,
        "requires_rag": True,
    },
    "E04": {"name": "Hybrid + Reranker + Option-Aware", "submittable": True, "requires_rag": True},
    "E05": {"name": "Agentic RAG + 14 P0 Tools (MVP)", "submittable": True, "requires_rag": True},
    "E06": {
        "name": "Agentic + Adaptive Retrieval/Tools",
        "submittable": True,
        "requires_rag": True,
    },
    "E07": {"name": "Dual-LLM Always Verify", "submittable": True, "requires_rag": True},
    "E08": {"name": "Adaptive Dual-LLM + Fusion S(a)", "submittable": True, "requires_rag": True},
    "E09": {"name": "Fine-Tuned Agentic RAG (Merged)", "submittable": True, "requires_rag": True},
}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a dataset file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def get_git_commit_sha() -> str:
    """Return short HEAD Git commit SHA or 'UNKNOWN' if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "UNKNOWN"


def load_eval_dataset(path: Path) -> list[dict[str, Any]]:
    """Load labeled evaluation dataset JSONL returning validated questions + annotations."""
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    items: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_no}")

        gt_raw: Any = None
        for gt_key in ("correct_answers", "answers", "answer", "ground_truth", "correct_answer"):
            if gt_key in row and row[gt_key] not in (None, "", []):
                gt_raw = row[gt_key]
                break
        if gt_raw is None:
            raise ValueError(f"Missing ground-truth answer at {path}:{line_no}")
        ground_truth_answers = normalize_answer_labels(gt_raw)
        ground_truth = ground_truth_answers[0]

        question_payload = {
            k: v
            for k, v in row.items()
            if k
            not in {
                "answer",
                "answers",
                "ground_truth",
                "correct_answer",
                "correct_answers",
                "gold_chunk_ids",
                "expected_tools",
                "expected_tool_names",
            }
        }
        question = parse_single_question_request(question_payload)
        option_label_set = {opt.label for opt in question.options}
        if not all(lbl in option_label_set for lbl in ground_truth_answers):
            gt_vals = [x.value for x in ground_truth_answers]
            opt_vals = sorted(x.value for x in option_label_set)
            raise ValueError(
                f"Ground-truth answers {gt_vals} contain label outside "
                f"question options {opt_vals} at {path}:{line_no}"
            )
        if len(ground_truth_answers) > 1:
            if "question_type" not in row or not row.get("question_type"):
                question = question.model_copy(
                    update={"question_type": QuestionType.MULTI_CHOICE}
                )
            elif question.question_type != QuestionType.MULTI_CHOICE:
                raise ValueError(
                    f"Question {question.question_id!r} has question_type="
                    f"{question.question_type.value!r} but multiple ground-truth answers "
                    f"{[x.value for x in ground_truth_answers]} at {path}:{line_no}"
                )

        gold_chunks = row.get("gold_chunk_ids")
        expected_tools = row.get("expected_tool_names", row.get("expected_tools"))
        items.append(
            {
                "question": question,
                "ground_truth": ground_truth,
                "ground_truth_answers": ground_truth_answers,
                "gold_chunk_ids": [str(c) for c in gold_chunks] if gold_chunks else None,
                "expected_tool_names": (
                    [str(t) for t in expected_tools] if expected_tools is not None else None
                ),
            }
        )
    return items


def render_markdown_summary(report: dict[str, Any]) -> str:
    """Render a compact Markdown benchmark table matching EVALUATION_PLAN.md §5.1."""
    m = report["metrics"]

    def _pct(val: float | None) -> str:
        return "N/A" if val is None else f"{val * 100.0:.2f}%"

    def _num(val: float | None, digits: int = 3) -> str:
        return "N/A" if val is None else f"{val:.{digits}f}"

    header_row = (
        "| ID | Accuracy | Macro F1 | Recall@5 | MRR | Avg Tools/Q | "
        "Avg Lat (s) | P95 Lat (s) | P99 Lat (s) | Output Valid | Crash | Param Check |"
    )
    dataset_line = (
        f"- **Dataset**: `{report['dataset_path']}` "
        f"(`N={m['total_questions']}`, SHA-256: `{report['dataset_sha256']}`)"
    )
    mc_mode = (report.get("runtime_config") or {}).get("mc_binary_mode")
    fp_mode = (report.get("runtime_config") or {}).get("fast_path_mode")
    lines = [
        f"# Evaluation Report — {report['experiment_id']} ({report['run_mode']})",
        "",
        f"- **Submittable**: `{report['submittable']}`",
        dataset_line,
        f"- **Git Commit**: `{report['git_commit']}`",
    ]
    if mc_mode is not None:
        lines.append(f"- **MC Binary Decomposition Mode**: `{mc_mode}`")
    if fp_mode is not None and fp_mode != "off":
        lines.append(f"- **Adaptive Fast-Path Mode**: `{fp_mode}`")
    lines.extend(
        [
            "",
            header_row,
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            (
                f"| `{report['experiment_id']}` | {_pct(m['accuracy'])} | "
                f"{_num(m['macro_f1'], 4)} | "
                f"{_pct(m['recall_at_5'])} | {_num(m['mrr'], 4)} | "
                f"{_num(m['avg_tool_calls_per_question'], 2)} | {_num(m['avg_latency_s'], 3)} | "
                f"{_num(m['p95_latency_s'], 3)} | {_num(m['p99_latency_s'], 3)} | "
                f"{_pct(m['output_validity_rate'])} | {_pct(m['crash_rate'])} | "
                f"`{m['parameter_compliance']}` |"
            ),
        ]
    )
    by_qtype = m.get("by_question_type") or {}
    if "multi_choice" in by_qtype or len(by_qtype) > 1:
        lines.extend(
            [
                "",
                "### Multi-Choice & Question-Type Breakdown",
                "",
                (
                    f"- **Overall Exact Match**: {_pct(m.get('exact_match_accuracy'))} | "
                    f"**Overall Jaccard**: {_pct(m.get('jaccard_score'))} | "
                    f"**Overall Sample F1**: {_pct(m.get('sample_f1'))}"
                ),
                "",
                "| Question Type | N | Exact Match | Jaccard | Sample F1 | Avg Gold | Avg Pred |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for qtype_name, stats in sorted(by_qtype.items()):
            lines.append(
                f"| `{qtype_name}` | {stats['count']} | "
                f"{_pct(stats['exact_match_accuracy'])} | "
                f"{_pct(stats['jaccard_score'])} | "
                f"{_pct(stats['sample_f1'])} | "
                f"{_num(stats['avg_gold_labels'], 2)} | "
                f"{_num(stats['avg_pred_labels'], 2)} |"
            )
    return "\n".join(lines) + "\n"


def build_verifier_table(metrics: dict[str, Any], experiment_id: str) -> dict[str, Any]:
    """Build EVALUATION_PLAN.md Bảng 5.2 row (percent units) for ``E07``/``E08``.

    Values stay ``None`` when not measurable (never fabricated). ``decision`` is always
    ``PENDING`` here; the Keep/Kill verdict is issued only by ``scripts/evaluate_verifier_gate.py``.
    """
    ver = metrics.get("verifier") or {}

    def _pct(val: float | None) -> float | None:
        return None if val is None else round(float(val) * 100.0, 4)

    extra_ms = ver.get("extra_latency_ms")
    return {
        "experiment_id": experiment_id,
        "trigger_rate_pct": _pct(ver.get("verification_trigger_rate")),
        "w2r_pct": _pct(ver.get("w2r_rate")),
        "r2w_pct": _pct(ver.get("r2w_rate")),
        "net_gain_pct": _pct(ver.get("net_gain")),
        "disagreement_acc_pct": _pct(ver.get("disagreement_accuracy")),
        "extra_latency_s": None if extra_ms is None else round(float(extra_ms) / 1000.0, 4),
        "decision": "PENDING",
    }


def render_verifier_table_markdown(table: dict[str, Any]) -> str:
    """Render Bảng 5.2 (Verification analysis) as a Markdown table."""

    def _fmt(val: float | None) -> str:
        return "N/A" if val is None else f"{val:.2f}"

    return (
        "\n### Bảng 5.2. Kết quả Phân tích Verification\n\n"
        "| ID | Trigger Rate (%) | W2R (%) | R2W (%) | Net Gain (%) | "
        "Disagreement Acc (%) | Extra Latency (s/Q) | Quyết định |\n"
        "|---|---:|---:|---:|---:|---:|---:|---|\n"
        f"| `{table['experiment_id']}` | {_fmt(table['trigger_rate_pct'])} | "
        f"{_fmt(table['w2r_pct'])} | {_fmt(table['r2w_pct'])} | "
        f"{_fmt(table['net_gain_pct'])} | {_fmt(table['disagreement_acc_pct'])} | "
        f"{_fmt(table['extra_latency_s'])} | `{table['decision']}` |\n"
    )


class EvaluationRunner:
    """Unified evaluation harness producing auditable JSON and Markdown reports."""

    def __init__(
        self,
        *,
        hw_monitor: HardwareMonitor | None = None,
        audit_logger: StructuredAuditLogger | None = None,
    ) -> None:
        self.hw_monitor = hw_monitor or HardwareMonitor()
        self.audit_logger = audit_logger

    def evaluate_dataset(
        self,
        *,
        experiment_id: str,
        dataset_path: Path,
        pipeline_fn: PipelineCallable,
        run_mode: RunMode = "REAL_BENCHMARK",
        parameter_compliance: str = "TBD",
        bootstrap_seed: int = 42,
        n_boot: int = 2000,
        mc_trace_output: Path | None = None,
    ) -> dict[str, Any]:
        """Execute ``pipeline_fn`` over every question in ``dataset_path`` and compute metrics."""
        exp_key = experiment_id.strip().upper()
        if exp_key not in EXPERIMENT_METADATA:
            raise ValueError(
                f"Unknown experiment_id {experiment_id!r}. "
                f"Expected one of: {sorted(EXPERIMENT_METADATA.keys())}"
            )
        exp_meta = EXPERIMENT_METADATA[exp_key]
        dataset_items = load_eval_dataset(dataset_path)
        hw_snapshot = self.hw_monitor.probe_hardware()

        if self.audit_logger is not None:
            self.audit_logger.write_boot_probe(hw_snapshot)

        eval_records: list[QuestionEvalRecord] = []
        correctness_vector: list[bool] = []
        per_question_predictions: list[dict[str, Any]] = []
        mc_trace_rows: list[dict[str, Any]] = []

        t_wall_start = time.perf_counter()
        with self.hw_monitor.track_peak_resources() as global_tracker:
            for item in dataset_items:
                question: QuestionInput = item["question"]
                ground_truth: AnswerLabel = item["ground_truth"]
                ground_truth_answers: list[AnswerLabel] = item.get(
                    "ground_truth_answers", [ground_truth]
                )
                gt_formatted = format_answer_labels(ground_truth_answers)
                t_q_start = time.perf_counter()

                try:
                    with self.hw_monitor.track_peak_resources() as q_tracker:
                        final_answer, state = pipeline_fn(question)
                    q_latency_s = time.perf_counter() - t_q_start
                    q_ram_mb, q_vram_mb = q_tracker.as_tuple()

                    if self.audit_logger is not None:
                        self.audit_logger.write_question_record(final_answer, state)

                    non_terminal_history = [
                        (call, res)
                        for call, res in state.tool_history
                        if call.tool_name != "submit_answer"
                    ]
                    used_tools = list(
                        dict.fromkeys(
                            call.tool_name
                            for call, _ in non_terminal_history
                            if call.tool_name != MALFORMED_PLACEHOLDER_TOOL_NAME
                        )
                    )
                    calls_total = len(non_terminal_history)
                    calls_valid = sum(
                        1
                        for call, res in non_terminal_history
                        if call.tool_name != MALFORMED_PLACEHOLDER_TOOL_NAME
                        and res.error_code not in {"ERR_INVALID_ARGS", "ERR_MALFORMED_OUTPUT"}
                    )
                    calls_ok = sum(1 for _, res in non_terminal_history if res.status == "ok")

                    retrieved_chunk_ids = [ev.chunk_id for ev in state.evidences]
                    valid_opt_labels = {opt.label for opt in question.options}
                    pred_answers = list(final_answer.answers or [final_answer.answer])
                    is_valid_out = (
                        bool(pred_answers)
                        and all(lbl in valid_opt_labels for lbl in pred_answers)
                        and (
                            question.question_type == QuestionType.MULTI_CHOICE
                            or len(pred_answers) == 1
                        )
                    )
                    scored = score_answer_sets(ground_truth_answers, pred_answers)
                    is_correct = bool(scored["exact_match"])
                    correctness_vector.append(is_correct)

                    eval_records.append(
                        QuestionEvalRecord(
                            question_id=question.question_id,
                            question_type=question.question_type,
                            ground_truth=ground_truth,
                            ground_truth_answers=ground_truth_answers,
                            predicted_answer=final_answer.answer,
                            predicted_answers=pred_answers,
                            latency_s=max(0.0, q_latency_s),
                            output_valid=is_valid_out,
                            crashed=False,
                            fallback_used=bool(final_answer.fallback_used),
                            retrieved_chunk_ids=retrieved_chunk_ids,
                            gold_chunk_ids=item["gold_chunk_ids"],
                            expected_tool_names=item["expected_tool_names"],
                            used_tool_names=used_tools,
                            tool_calls_total=calls_total,
                            tool_calls_valid_first_try=calls_valid,
                            tool_calls_succeeded=calls_ok,
                            peak_ram_mb=q_ram_mb,
                            peak_vram_mb=q_vram_mb,
                            main_initial_answer=state.main_candidate,
                            main_initial_answers=list(state.main_candidates),
                            verifier_triggered=final_answer.verification.triggered,
                            verifier_verdict=final_answer.verification.verdict,
                            verifier_answer=final_answer.verification.independent_answer,
                            verifier_answers=list(final_answer.verification.independent_answers),
                            verifier_latency_ms=final_answer.verification.latency_ms,
                        )
                    )
                    per_question_predictions.append(
                        {
                            "question_id": question.question_id,
                            "question_type": question.question_type.value,
                            "ground_truth": gt_formatted,
                            "ground_truth_answers": [lbl.value for lbl in ground_truth_answers],
                            "predicted": final_answer.formatted_answer(),
                            "predicted_answers": [lbl.value for lbl in pred_answers],
                            "correct": is_correct,
                            "jaccard": round(float(scored["jaccard"]), 4),
                            "sample_f1": round(float(scored["sample_f1"]), 4),
                            "fallback_used": final_answer.fallback_used,
                            "mandatory_retrieval_executed": (
                                final_answer.mandatory_retrieval_executed
                            ),
                            "latency_s": round(q_latency_s, 4),
                            "prompt_tokens": (
                                final_answer.metrics.prompt_tokens
                                if final_answer.metrics is not None
                                else 0
                            ),
                            "completion_tokens": (
                                final_answer.metrics.completion_tokens
                                if final_answer.metrics is not None
                                else 0
                            ),
                        }
                    )
                    owner = getattr(pipeline_fn, "__self__", None)
                    fp_dec = getattr(owner, "last_fast_path_decision", None)
                    if (
                        fp_dec is not None
                        and getattr(fp_dec, "question_id", None) == question.question_id
                    ):
                        per_question_predictions[-1]["fast_path"] = fp_dec.model_dump(mode="json")
                    mc_decomp = getattr(owner, "last_mc_decomposition_result", None)
                    if (
                        mc_decomp is not None
                        and getattr(mc_decomp, "question_id", None) == question.question_id
                    ):
                        decomp_payload = mc_decomp.model_dump(mode="json")
                        per_question_predictions[-1]["mc_decomposition"] = decomp_payload
                        mc_trace_rows.append(
                            {
                                "question_id": question.question_id,
                                "question_type": question.question_type.value,
                                "ground_truth_answers": [lbl.value for lbl in ground_truth_answers],
                                "predicted_answers": [lbl.value for lbl in pred_answers],
                                "correct": is_correct,
                                "latency_s": round(q_latency_s, 4),
                                **decomp_payload,
                            }
                        )
                    if exp_key in VERIFIER_EXPERIMENTS:
                        per_question_predictions[-1]["fusion_signals"] = collect_fusion_signals(
                            question,
                            state,
                            final_answer,
                        )
                        per_question_predictions[-1]["verifier_trigger_reason"] = (
                            final_answer.verification.trigger_reason
                        )
                        per_question_predictions[-1]["main_initial_answer"] = (
                            state.main_candidate.value
                            if state.main_candidate is not None
                            else None
                        )
                except Exception as exc:
                    q_latency_s = time.perf_counter() - t_q_start
                    correctness_vector.append(False)
                    eval_records.append(
                        QuestionEvalRecord(
                            question_id=question.question_id,
                            question_type=question.question_type,
                            ground_truth=ground_truth,
                            ground_truth_answers=ground_truth_answers,
                            predicted_answer=None,
                            predicted_answers=[],
                            latency_s=max(0.0, q_latency_s),
                            output_valid=False,
                            crashed=True,
                            gold_chunk_ids=item["gold_chunk_ids"],
                            expected_tool_names=item["expected_tool_names"],
                        )
                    )
                    per_question_predictions.append(
                        {
                            "question_id": question.question_id,
                            "question_type": question.question_type.value,
                            "ground_truth": gt_formatted,
                            "ground_truth_answers": [lbl.value for lbl in ground_truth_answers],
                            "predicted": None,
                            "predicted_answers": [],
                            "correct": False,
                            "jaccard": 0.0,
                            "sample_f1": 0.0,
                            "crashed": True,
                            "error": str(exc),
                            "latency_s": round(q_latency_s, 4),
                        }
                    )

        total_wall_time_s = time.perf_counter() - t_wall_start
        metrics = compute_all_metrics(
            eval_records,
            experiment_id=exp_key,
            total_wall_time_s=total_wall_time_s,
            parameter_compliance=parameter_compliance,
        )
        if metrics["peak_ram_gb"] is None and global_tracker.peak_ram_mb is not None:
            metrics["peak_ram_gb"] = round(global_tracker.peak_ram_mb / 1024.0, 4)
        if metrics["peak_vram_gb"] is None and global_tracker.peak_vram_mb is not None:
            metrics["peak_vram_gb"] = round(global_tracker.peak_vram_mb / 1024.0, 4)

        bootstrap_ci = (
            bootstrap_accuracy_ci(
                correctness_vector,
                n_boot=n_boot,
                seed=bootstrap_seed,
            ).model_dump()
            if correctness_vector
            else None
        )

        report: dict[str, Any] = {
            "experiment_id": exp_key,
            "experiment_name": exp_meta["name"],
            "submittable": bool(exp_meta["submittable"]),
            "run_mode": run_mode,
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "git_commit": get_git_commit_sha(),
            "dataset_path": str(dataset_path),
            "dataset_sha256": sha256_file(dataset_path),
            "hardware": hw_snapshot.model_dump(mode="json"),
            "provenance": collect_run_provenance(
                effective_runtime_config={
                    "experiment_id": exp_key,
                    "run_mode": run_mode,
                    "bootstrap_seed": bootstrap_seed,
                }
            ),
            "metrics": metrics,
            "accuracy_bootstrap_95_ci": bootstrap_ci,
            "predictions": per_question_predictions,
        }
        if mc_trace_output is not None:
            trace_path = Path(mc_trace_output)
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            with trace_path.open("w", encoding="utf-8") as fh:
                for row in mc_trace_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        report["markdown_summary"] = render_markdown_summary(report)
        if exp_key in VERIFIER_EXPERIMENTS:
            report["verifier_table"] = build_verifier_table(metrics, exp_key)
            report["markdown_summary"] += render_verifier_table_markdown(report["verifier_table"])
        return report


def compare_reports_mcnemar(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Compare two evaluation reports on matched ``question_id``s via McNemar's test.

    When ``strict=True`` (default for official benchmarks), enforces identical non-empty
    ``dataset_sha256`` and exact 1:1 ``question_id`` set parity between both reports.
    """
    base_sha = str(baseline_report.get("dataset_sha256") or "").strip().lower()
    cand_sha = str(candidate_report.get("dataset_sha256") or "").strip().lower()

    if strict:
        if not base_sha or not cand_sha:
            raise ValueError(
                "Cannot run strict McNemar comparison: both reports must declare a "
                "non-empty 'dataset_sha256'"
            )
        if base_sha != cand_sha:
            raise ValueError(
                f"Cannot run strict McNemar comparison across different datasets: "
                f"baseline dataset_sha256={base_sha!r} != candidate dataset_sha256={cand_sha!r}"
            )

    base_preds = {
        str(row["question_id"]): bool(row.get("correct", False))
        for row in baseline_report.get("predictions", [])
        if isinstance(row, dict) and "question_id" in row
    }
    cand_preds = {
        str(row["question_id"]): bool(row.get("correct", False))
        for row in candidate_report.get("predictions", [])
        if isinstance(row, dict) and "question_id" in row
    }

    base_ids = set(base_preds.keys())
    cand_ids = set(cand_preds.keys())
    if strict and base_ids != cand_ids:
        only_base = sorted(base_ids - cand_ids)[:5]
        only_cand = sorted(cand_ids - base_ids)[:5]
        raise ValueError(
            "Cannot run strict McNemar comparison: question_id sets do not match "
            f"(only_in_baseline={only_base}, only_in_candidate={only_cand})"
        )

    shared_ids = sorted(base_ids & cand_ids)
    if not shared_ids:
        raise ValueError(
            "Cannot run McNemar comparison: no overlapping question_ids between reports"
        )

    base_vec = [base_preds[qid] for qid in shared_ids]
    cand_vec = [cand_preds[qid] for qid in shared_ids]
    res = mcnemar_test(base_vec, cand_vec)
    return {
        "baseline_experiment_id": baseline_report.get("experiment_id", "UNKNOWN"),
        "candidate_experiment_id": candidate_report.get("experiment_id", "UNKNOWN"),
        "dataset_sha256": base_sha if base_sha == cand_sha else None,
        "matched_questions": len(shared_ids),
        **res.model_dump(),
    }


def save_evaluation_report(
    report: dict[str, Any],
    output_path: Path,
    *,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Save JSON report and companion Markdown summary without silent overwrite."""
    json_path = Path(output_path)
    md_path = json_path.with_suffix(".md")
    if not overwrite and (json_path.exists() or md_path.exists()):
        raise FileExistsError(
            f"Refusing to silently overwrite existing report {json_path} / {md_path}. "
            "Pass --overwrite explicitly to replace it."
        )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(str(report["markdown_summary"]), encoding="utf-8")
    return json_path, md_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ``python -m src.evaluation.runner``."""
    parser = argparse.ArgumentParser(
        description="Run standardized PC-TAARAG evaluation benchmarks (E00-E09)."
    )
    parser.add_argument(
        "--experiment",
        required=True,
        choices=sorted(EXPERIMENT_METADATA.keys()),
        help="Experiment ID (E00-E09).",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="Path to labeled JSONL evaluation dataset (e.g., data/splits/val_holdout.jsonl).",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination path for JSON report (companion .md summary is also created).",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/v1",
        help="Local LLM server base URL (must be localhost or internal Docker host).",
    )
    parser.add_argument(
        "--model-name",
        default="main-agent",
        help="Served local model name.",
    )
    parser.add_argument(
        "--llm-backend",
        choices=["vllm", "llama-server"],
        default="vllm",
        help="Local OpenAI-compatible LLM server backend ('vllm' or 'llama-server').",
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=18.0,
        help="Per-question LLM request timeout in seconds (default: 18.0).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Max completion tokens for E00/E01-E04 direct JSON generation (default: 128).",
    )
    parser.add_argument(
        "--run-mode",
        default="REAL_BENCHMARK",
        choices=["MOCK_TEST", "SMOKE_TEST", "SYNTHETIC_DATA", "REAL_BENCHMARK"],
        help="Execution provenance tag.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing output report file.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("data/frozen_index"),
        help="Path to frozen RAG index directory (required for E01-E04).",
    )
    parser.add_argument(
        "--bge-model-path",
        type=Path,
        default=Path("frozen_models/bge-m3"),
        help="Local path to frozen BAAI/bge-m3 weights (local_files_only=True).",
    )
    parser.add_argument(
        "--reranker-model-path",
        type=Path,
        default=Path("frozen_models/bge-reranker-v2-m3"),
        help="Local path to frozen BAAI/bge-reranker-v2-m3 weights (local_files_only=True).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for local BGE encoder/reranker ('cpu' or 'cuda').",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Enable FP16 for CUDA BGE encoder/reranker.",
    )
    parser.add_argument(
        "--baseline-report",
        type=Path,
        default=None,
        help="Optional baseline JSON report (e.g. E00) for paired McNemar significance testing.",
    )
    parser.add_argument(
        "--verifier-base-url",
        default="http://127.0.0.1:8001/v1",
        help="E07/E08: second local LLM server for the Verifier (Stack C/D only).",
    )
    parser.add_argument(
        "--verifier-model-name",
        default="verifier-agent",
        help="E07/E08: served Verifier model name.",
    )
    parser.add_argument(
        "--verifier-stack",
        choices=["stack_c", "stack_d"],
        default="stack_c",
        help="E07/E08: strict-eligible Dual-LLM stack (Stack A is forbidden).",
    )
    parser.add_argument(
        "--parameter-manifest",
        type=Path,
        default=None,
        help="E07/E08: stack_c/stack_d parameter manifest audited by count_parameters.py first.",
    )
    parser.add_argument(
        "--fusion-config",
        type=Path,
        default=None,
        help=(
            "E07/E08: dev-only tuned fusion settings JSON from scripts/tune_fusion_dev.py "
            "(must be dataset_role=dev_tuning_only)."
        ),
    )
    parser.add_argument(
        "--ft-gate-report",
        type=Path,
        default=None,
        help="E09: M6-T02 FT Gate report JSON/MD authorizing TRIGGER_FT (required for E09).",
    )
    parser.add_argument(
        "--mc-binary-mode",
        choices=["off", "full_independent", "additive_only"],
        default="off",
        help=(
            "Experimental Per-Option Binary Decomposition mode for multi_choice "
            "(default: off; choices: off, full_independent, additive_only)."
        ),
    )
    parser.add_argument(
        "--mc-trace-output",
        type=Path,
        default=None,
        help=(
            "Optional JSONL output path for per-question MC binary decomposition traces "
            "(baseline, proposed, verdicts, evidence_ids, latency, reason)."
        ),
    )
    parser.add_argument(
        "--fast-path-mode",
        choices=["off", "auto"],
        default="off",
        help=(
            "Experimental zero-parameter Adaptive Fast-Path router for E05/E06 "
            "(default: off; auto routes strong-evidence theory questions to E04 fast path "
            "and calculation/diagnostic/weak-evidence questions to E06 ReAct+Tools)."
        ),
    )
    parser.add_argument(
        "--fast-path-rerank-threshold",
        type=float,
        default=0.45,
        help=(
            "Step-0 max_rerank_score threshold below which Adaptive Fast-Path routes to E06 "
            "(default: 0.45)."
        ),
    )
    return parser


def build_e05_agentic_pipeline(
    *,
    llm_client: LocalLLMClient,
    retrieval_engine: HybridRetrievalEngine,
    config: AppConfig | None = None,
    audit_logger: StructuredAuditLogger | None = None,
    hw_monitor: HardwareMonitor | None = None,
    env_name: str | None = None,
    hard_timeout_override_s: float | None = None,
    soft_time_cap_override_s: float | None = None,
    llm_request_timeout_override_s: float | None = None,
) -> AgentOrchestrator:
    """Build the canonical ``E05`` MVP Agentic RAG pipeline (Stack B + 14 real P0 tools).

    Strictly locks:
    - ``tool_mode = "real"`` (14 real P0 tools via ``build_real_p0_registry``, never stub)
    - ``verifier.enabled = False`` (Single-LLM Stack B)
    - ``retrieval.adaptive_retrieval.enabled = False`` (reserved for ``E06``)
    - ``tools_policy.adaptive_selection_enabled = False`` (static 14 P0 schemas for ``E05``)
    """
    base_cfg = config if config is not None else load_app_config()
    mvp_retrieval = base_cfg.retrieval.model_copy(
        update={
            "mandatory_gate_enabled": True,
            "option_aware_enabled": True,
            "adaptive_retrieval": base_cfg.retrieval.adaptive_retrieval.model_copy(
                update={"enabled": False}
            ),
        }
    )
    mvp_verifier = base_cfg.verifier.model_copy(update={"enabled": False})
    mvp_tools_policy = base_cfg.tools_policy.model_copy(
        update={"adaptive_selection_enabled": False}
    )
    mvp_cfg = base_cfg.model_copy(
        update={
            "tool_mode": "real",
            "stack_profile": "stack_b",
            "retrieval": mvp_retrieval,
            "verifier": mvp_verifier,
            "tools_policy": mvp_tools_policy,
        }
    )
    registry = build_real_p0_registry(
        retrieval_engine,
        mvp_cfg.tools_policy,
        env_name=env_name,
    )
    executor = ToolExecutor(registry)
    return AgentOrchestrator(
        config=mvp_cfg,
        retrieval_engine=retrieval_engine,
        main_llm=llm_client,
        tool_registry=registry,
        tool_executor=executor,
        audit_logger=audit_logger,
        hw_monitor=hw_monitor,
        hard_timeout_override_s=hard_timeout_override_s,
        soft_time_cap_override_s=soft_time_cap_override_s,
        llm_request_timeout_override_s=llm_request_timeout_override_s,
    )


def build_e06_adaptive_pipeline(
    *,
    llm_client: LocalLLMClient,
    retrieval_engine: HybridRetrievalEngine,
    config: AppConfig | None = None,
    audit_logger: StructuredAuditLogger | None = None,
    hw_monitor: HardwareMonitor | None = None,
    env_name: str | None = None,
    max_active_tools: int | None = None,
    query_reformulator: QueryReformulator | None = None,
    hard_timeout_override_s: float | None = None,
    soft_time_cap_override_s: float | None = None,
    llm_request_timeout_override_s: float | None = None,
) -> AgentOrchestrator:
    """Build the ``E06`` Adaptive Retrieval (FR-016) + Adaptive Tool Selection pipeline (M5-T01).

    Extends ``E05`` with zero additional neural parameters (Single-LLM Stack B):
    - ``retrieval.adaptive_retrieval.enabled = True`` (max 1 round, ``max_rerank_score < 0.45``,
      ``elapsed < 8.0s``, ``max_tokens = 96``, ``timeout_s = 4.0``)
    - ``tools_policy.adaptive_selection_enabled = True`` with ``max_active_tools`` capped at
      ``10`` by default (resolving ``CON-DOC-03``)
    - ``verifier.enabled = False`` (Verifier remains scoped to ``E07``/``E08``)
    """
    base_cfg = config if config is not None else load_app_config()
    effective_max_tools = (
        max_active_tools
        if max_active_tools is not None
        else base_cfg.tools_policy.max_active_tools
    )
    e06_retrieval = base_cfg.retrieval.model_copy(
        update={
            "mandatory_gate_enabled": True,
            "option_aware_enabled": True,
            "adaptive_retrieval": base_cfg.retrieval.adaptive_retrieval.model_copy(
                update={
                    "enabled": True,
                    "max_reformulations": 1,
                    "max_extra_queries": 2,
                    "reformulate_timeout_s": 4.0,
                }
            ),
        }
    )
    e06_verifier = base_cfg.verifier.model_copy(update={"enabled": False})
    e06_tools_policy = base_cfg.tools_policy.model_copy(
        update={
            "adaptive_selection_enabled": True,
            "max_active_tools": effective_max_tools,
        }
    )
    e06_cfg = base_cfg.model_copy(
        update={
            "tool_mode": "real",
            "stack_profile": "stack_b",
            "retrieval": e06_retrieval,
            "verifier": e06_verifier,
            "tools_policy": e06_tools_policy,
        }
    )
    registry = build_real_p0_registry(
        retrieval_engine,
        e06_cfg.tools_policy,
        env_name=env_name,
    )
    executor = ToolExecutor(registry)
    reformulator = query_reformulator or QueryReformulator(
        llm_client,
        timeout_s=e06_cfg.retrieval.adaptive_retrieval.reformulate_timeout_s,
        max_queries=e06_cfg.retrieval.adaptive_retrieval.max_extra_queries,
        temperature=e06_cfg.llm.temperature,
        seed=e06_cfg.llm.seed,
    )
    return AgentOrchestrator(
        config=e06_cfg,
        retrieval_engine=retrieval_engine,
        main_llm=llm_client,
        tool_registry=registry,
        tool_executor=executor,
        audit_logger=audit_logger,
        hw_monitor=hw_monitor,
        query_reformulator=reformulator,
        hard_timeout_override_s=hard_timeout_override_s,
        soft_time_cap_override_s=soft_time_cap_override_s,
        llm_request_timeout_override_s=llm_request_timeout_override_s,
    )


def add_runtime_pipeline_argument(parser: argparse.ArgumentParser) -> None:
    """Expose the same pipeline switch on both competition entrypoints."""
    parser.add_argument(
        "--pipeline-mode",
        choices=("auto", "e05", "adaptive_fast_path_off"),
        default=None,
        help=(
            "Runtime pipeline (default: PC_TAARAG_PIPELINE_MODE, or 'auto' "
            "to select from the runtime configuration)."
        ),
    )


def resolve_runtime_pipeline_mode(
    config: AppConfig, requested: str | None = None
) -> RuntimePipelineMode:
    """Resolve an explicit CLI value, then the environment, then the YAML setting."""
    mode = requested if requested is not None else (
        os.environ.get("PC_TAARAG_PIPELINE_MODE", "").strip() or "auto"
    )
    if mode == "auto":
        return "adaptive_fast_path_off" if config.fast_path.mode == "auto" else "e05"
    if mode in ("e05", "adaptive_fast_path_off"):
        return mode
    raise ValueError(
        "PC_TAARAG_PIPELINE_MODE must be one of auto, e05, adaptive_fast_path_off."
    )


def _runtime_pipeline_config(config: AppConfig, pipeline_mode: RuntimePipelineMode) -> AppConfig:
    fast_path_mode: FastPathMode = "auto" if pipeline_mode == "adaptive_fast_path_off" else "off"
    mc_config = config.mc_binary_decomposition
    if pipeline_mode == "adaptive_fast_path_off":
        mc_config = mc_config.model_copy(update={"mode": "off"})
    return config.model_copy(
        update={
            "fast_path": config.fast_path.model_copy(update={"mode": fast_path_mode}),
            "mc_binary_decomposition": mc_config,
        }
    )


def runtime_pipeline_metadata(
    config: AppConfig, pipeline_mode: RuntimePipelineMode
) -> dict[str, str]:
    """Report the resolved modes and configured model ID."""
    effective = _runtime_pipeline_config(config, pipeline_mode)
    return {
        "pipeline_mode": pipeline_mode,
        "fast_path_mode": effective.fast_path.mode,
        "mc_binary_mode": effective.mc_binary_decomposition.mode,
        "llm_model_id": effective.llm.model_id,
    }


def build_runtime_pipeline(
    *,
    pipeline_mode: RuntimePipelineMode,
    config: AppConfig,
    llm_client: LocalLLMClient,
    retrieval_engine: HybridRetrievalEngine,
    audit_logger: StructuredAuditLogger | None = None,
    hw_monitor: HardwareMonitor | None = None,
) -> AgentOrchestrator:
    """Build the real-tool pipeline selected for batch and HTTP inference."""
    builder = (
        build_e06_adaptive_pipeline
        if pipeline_mode == "adaptive_fast_path_off"
        else build_e05_agentic_pipeline
    )
    return builder(
        config=_runtime_pipeline_config(config, pipeline_mode),
        llm_client=llm_client,
        retrieval_engine=retrieval_engine,
        audit_logger=audit_logger,
        hw_monitor=hw_monitor,
    )


TUNED_SETTINGS_REQUIRED_ROLE = "dev_tuning_only"


def load_tuned_fusion_settings(path: Path) -> dict[str, Any]:
    """Load dev-only tuned fusion settings emitted by ``scripts/tune_fusion_dev.py``.

    Refuses any settings file that was not produced strictly on ``dev_tuning.jsonl``
    (``dataset_role == "dev_tuning_only"`` and ``val_holdout_touched is False``; CON-DOC-01).
    Returns ``{"fusion_config", "margin_threshold", "main_temperature",
    "verifier_temperature", "source"}``.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("dataset_role") != TUNED_SETTINGS_REQUIRED_ROLE
        or payload.get("val_holdout_touched") is not False
    ):
        raise ValueError(
            f"[CON-DOC-01 VIOLATION] {path} is not a dev_tuning-only fusion settings file "
            f"(require dataset_role={TUNED_SETTINGS_REQUIRED_ROLE!r}, "
            "val_holdout_touched=false)."
        )
    best = payload.get("best") or {}
    weights = best.get("weights") or {}
    return {
        "fusion_config": DecisionFusionConfig(
            alpha=weights["alpha"],
            beta=weights["beta"],
            gamma=weights["gamma"],
            delta=weights["delta"],
        ),
        "margin_threshold": float(best["tau_margin"]),
        "main_temperature": float(best.get("main_temperature", 1.0)),
        "verifier_temperature": float(best.get("verifier_temperature", 1.0)),
        "source": str(path),
    }


def _build_dual_llm_pipeline(
    *,
    experiment_id: Literal["E07", "E08"],
    llm_client: LocalLLMClient,
    verifier_client: LocalLLMClient,
    retrieval_engine: HybridRetrievalEngine,
    stack_profile: Literal["stack_c", "stack_d"],
    config: AppConfig | None,
    audit_logger: StructuredAuditLogger | None,
    hw_monitor: HardwareMonitor | None,
    env_name: str | None,
    parameter_manifest_path: Path | str | None,
    tuned_settings: dict[str, Any] | None,
    index_dir: Path | str | None = None,
    loaded_models: dict[str, str] | None = None,
) -> tuple[AgentOrchestrator, VerificationAgent]:
    """Shared builder for ``E07`` (Always Verify) and ``E08`` (Selective + Adaptive)."""
    base_cfg = config if config is not None else load_app_config()
    is_e08 = experiment_id == "E08"
    tuned = tuned_settings or {}
    fusion_cfg: DecisionFusionConfig = tuned.get("fusion_config") or DecisionFusionConfig()
    margin = float(tuned.get("margin_threshold", base_cfg.verifier.margin_threshold))
    main_temp = float(tuned.get("main_temperature", 1.0))
    ver_temp = float(tuned.get("verifier_temperature", 1.0))

    verifier_model = "Qwen/Qwen3-0.6B" if stack_profile == "stack_c" else "Qwen/Qwen3-1.7B"
    ver_cfg = base_cfg.verifier.model_copy(
        update={
            "enabled": True,
            "model_id": verifier_model,
            "margin_threshold": margin,
            "fusion_weights": base_cfg.verifier.fusion_weights.model_copy(
                update={
                    "alpha": fusion_cfg.alpha,
                    "beta": fusion_cfg.beta,
                    "gamma": fusion_cfg.gamma,
                    "delta": fusion_cfg.delta,
                }
            ),
        }
    )
    retrieval_cfg = base_cfg.retrieval.model_copy(
        update={
            "mandatory_gate_enabled": True,
            "option_aware_enabled": True,
            "adaptive_retrieval": base_cfg.retrieval.adaptive_retrieval.model_copy(
                update={"enabled": is_e08}
            ),
        }
    )
    tools_policy = base_cfg.tools_policy.model_copy(
        update={"adaptive_selection_enabled": is_e08}
    )
    cfg = base_cfg.model_copy(
        update={
            "tool_mode": "real",
            "stack_profile": stack_profile,
            "retrieval": retrieval_cfg,
            "verifier": ver_cfg,
            "tools_policy": tools_policy,
        }
    )
    registry = build_real_p0_registry(retrieval_engine, cfg.tools_policy, env_name=env_name)
    executor = ToolExecutor(registry)
    verifier_agent = VerificationAgent(
        verifier_client,
        stack_profile=stack_profile,
        model_id=verifier_model,
        strict_raw_mode=cfg.strict_raw_mode,
        parameter_manifest_path=parameter_manifest_path,
        index_dir=index_dir,
        loaded_models=loaded_models,
        calibrator=LogprobCalibrator(temperature=ver_temp),
        timeout_s=min(float(cfg.verifier.timeout_s), 15.0),
        temperature=cfg.llm.temperature,
        seed=cfg.llm.seed,
    )
    reformulator = (
        QueryReformulator(
            llm_client,
            timeout_s=cfg.retrieval.adaptive_retrieval.reformulate_timeout_s,
            max_queries=cfg.retrieval.adaptive_retrieval.max_extra_queries,
            temperature=cfg.llm.temperature,
            seed=cfg.llm.seed,
        )
        if is_e08
        else None
    )
    orchestrator = AgentOrchestrator(
        config=cfg,
        retrieval_engine=retrieval_engine,
        main_llm=llm_client,
        tool_registry=registry,
        tool_executor=executor,
        audit_logger=audit_logger,
        hw_monitor=hw_monitor,
        query_reformulator=reformulator,
        verifier_agent=verifier_agent,
        decision_fusion=DecisionFusionEngine(fusion_cfg),
        calibrator=LogprobCalibrator(temperature=main_temp),
        always_verify=not is_e08,
    )
    return orchestrator, verifier_agent


def build_e07_always_verify_pipeline(
    *,
    llm_client: LocalLLMClient,
    verifier_client: LocalLLMClient,
    retrieval_engine: HybridRetrievalEngine,
    stack_profile: Literal["stack_c", "stack_d"] = "stack_c",
    config: AppConfig | None = None,
    audit_logger: StructuredAuditLogger | None = None,
    hw_monitor: HardwareMonitor | None = None,
    env_name: str | None = None,
    parameter_manifest_path: Path | str | None = None,
    tuned_settings: dict[str, Any] | None = None,
    index_dir: Path | str | None = None,
    loaded_models: dict[str, str] | None = None,
) -> tuple[AgentOrchestrator, VerificationAgent]:
    """Build ``E07``: Dual-LLM Generator–Verifier that verifies EVERY question (Stack C/D only).

    Static 14 P0 tools, mandatory hybrid retrieval (adaptive OFF), Verifier invoked whenever
    >= ``min_remaining_time_s`` remains, final answer chosen by Decision Fusion ``S(a)``.
    """
    return _build_dual_llm_pipeline(
        experiment_id="E07",
        llm_client=llm_client,
        verifier_client=verifier_client,
        retrieval_engine=retrieval_engine,
        stack_profile=stack_profile,
        config=config,
        audit_logger=audit_logger,
        hw_monitor=hw_monitor,
        env_name=env_name,
        parameter_manifest_path=parameter_manifest_path,
        tuned_settings=tuned_settings,
        index_dir=index_dir,
        loaded_models=loaded_models,
    )


def build_e08_selective_fusion_pipeline(
    *,
    llm_client: LocalLLMClient,
    verifier_client: LocalLLMClient,
    retrieval_engine: HybridRetrievalEngine,
    stack_profile: Literal["stack_c", "stack_d"] = "stack_c",
    config: AppConfig | None = None,
    audit_logger: StructuredAuditLogger | None = None,
    hw_monitor: HardwareMonitor | None = None,
    env_name: str | None = None,
    parameter_manifest_path: Path | str | None = None,
    tuned_settings: dict[str, Any] | None = None,
    index_dir: Path | str | None = None,
    loaded_models: dict[str, str] | None = None,
) -> tuple[AgentOrchestrator, VerificationAgent]:
    """Build ``E08``: Adaptive Dual-LLM Agentic RAG (Selective Verification + Fusion ``S(a)``).

    Extends ``E06`` (adaptive retrieval + adaptive tool routing) with the ADR-008 selective
    trigger (margin < tau, negation, weak evidence, tool/parse error, tool contradiction).
    """
    return _build_dual_llm_pipeline(
        experiment_id="E08",
        llm_client=llm_client,
        verifier_client=verifier_client,
        retrieval_engine=retrieval_engine,
        stack_profile=stack_profile,
        config=config,
        audit_logger=audit_logger,
        hw_monitor=hw_monitor,
        env_name=env_name,
        parameter_manifest_path=parameter_manifest_path,
        tuned_settings=tuned_settings,
        index_dir=index_dir,
        loaded_models=loaded_models,
    )


def build_e09_finetuned_pipeline(
    *,
    llm_client: LocalLLMClient,
    retrieval_engine: HybridRetrievalEngine,
    config: AppConfig | None = None,
    audit_logger: StructuredAuditLogger | None = None,
    hw_monitor: HardwareMonitor | None = None,
    env_name: str | None = None,
    parameter_manifest_path: Path | str | None = None,
    ft_gate_report_path: Path | str | None = None,
    enable_adaptive: bool = True,
) -> tuple[AgentOrchestrator, Any]:
    """Build ``E09``: Fine-Tuned Merged Checkpoint Agentic RAG (``TRAINING_PLAN.md §4``, S2-08).

    Strictly requires:
    1. Valid ``TRIGGER_FT`` decision in ``ft_gate_report_path`` (when provided, or refuses
       unconditional FT if ``SKIP_FT_KEEP_NON_FT``).
    2. Strict ``count_parameters.py`` audit <= 7B with ``adapter_state == "merged"``,
       ``quantization_runtime == "bf16"``, verified ``expected_sha256`` checksums, and
       **zero** leftover adapter artifacts on disk.
    """
    if ft_gate_report_path is not None:
        from scripts.train_lora import assert_ft_gate_approved

        assert_ft_gate_approved(ft_gate_report_path)

    audit_report = None
    if parameter_manifest_path is not None:
        from scripts.count_parameters import _resolve_path, audit_manifest
        from scripts.merge_and_recount import verify_no_unmerged_adapters

        resolved_man = Path(parameter_manifest_path)
        raw_man = json.loads(resolved_man.read_text(encoding="utf-8"))
        audit_report = audit_manifest(resolved_man)
        if not audit_report.compliant_raw:
            raise ValueError(
                f"E09 strict parameter compliance FAILED for {parameter_manifest_path}: "
                f"raw={audit_report.total_raw_stored_parameters:,} > 7B."
            )
        unmerged = [c.component for c in audit_report.components if c.adapter_state == "unmerged"]
        if unmerged:
            raise ValueError(
                f"E09 refuses unmerged adapter component(s) {unmerged}; run "
                "scripts/merge_and_recount.py (dequantize-then-merge) first."
            )
        # S2-08: When FT gate is explicitly enforced, require merged BF16 main checkpoint + SHA
        if ft_gate_report_path is not None:
            main_raw = next(
                (
                    c
                    for c in raw_man.get("components", [])
                    if isinstance(c, dict) and c.get("component") == "main_reasoning_agent"
                ),
                None,
            )
            if main_raw is None:
                raise ValueError("E09 manifest missing 'main_reasoning_agent' entry.")
            if str(main_raw.get("adapter_state") or "").strip().lower() != "merged":
                raise ValueError(
                    "S2-08: E09 requires main_reasoning_agent adapter_state='merged'."
                )
            if str(main_raw.get("quantization_runtime") or "").strip().lower() != "bf16":
                raise ValueError(
                    "S2-08: E09 requires BF16 merged checkpoint (quantization_runtime='bf16')."
                )
            if not isinstance(main_raw.get("expected_sha256"), dict) or not main_raw.get(
                "expected_sha256"
            ):
                raise ValueError(
                    "S2-08: E09 requires non-empty expected_sha256 on merged BF16 checkpoint."
                )
            main_dir = _resolve_path(str(main_raw["local_path"]), resolved_man.parent)
            verify_no_unmerged_adapters(main_dir)

    if enable_adaptive:
        orchestrator = build_e06_adaptive_pipeline(
            llm_client=llm_client,
            retrieval_engine=retrieval_engine,
            config=config,
            audit_logger=audit_logger,
            hw_monitor=hw_monitor,
            env_name=env_name,
        )
    else:
        orchestrator = build_e05_agentic_pipeline(
            llm_client=llm_client,
            retrieval_engine=retrieval_engine,
            config=config,
            audit_logger=audit_logger,
            hw_monitor=hw_monitor,
            env_name=env_name,
        )
    return orchestrator, audit_report


def evaluate_e09_acceptance(
    baseline_report: dict[str, Any],
    e09_report: dict[str, Any],
    *,
    alpha: float = 0.05,
    p99_limit_s: float = 60.0,
) -> dict[str, Any]:
    """Evaluate ``TRAINING_PLAN.md §4`` & ``S2-08`` promotion gate for ``E09`` vs ``Base_Best``."""
    mc = compare_reports_mcnemar(baseline_report, e09_report, strict=True)
    base_m = baseline_report.get("metrics") or {}
    e09_m = e09_report.get("metrics") or {}

    base_acc = float(base_m.get("accuracy", 0.0))
    e09_acc = float(e09_m.get("accuracy", 0.0))
    delta_acc = round(e09_acc - base_acc, 6)
    p_val = float(mc["p_value"])

    base_tool_val = base_m.get("tool_argument_validity_rate")
    e09_tool_val = e09_m.get("tool_argument_validity_rate")
    e09_out_val = float(e09_m.get("output_validity_rate", 0.0))
    e09_crash = float(e09_m.get("crash_rate", 1.0))
    e09_p99 = e09_m.get("p99_latency_s")
    e09_run_mode = str(e09_report.get("run_mode") or "UNKNOWN")
    e09_git = str(e09_report.get("git_commit") or "").strip()
    e09_sha = str(e09_report.get("dataset_sha256") or "").strip()
    param_audit = e09_report.get("parameter_audit") or {}

    live_mode_ok = e09_run_mode in {"REAL_BENCHMARK", "SYNTHETIC_DATA"}
    provenance_ok = bool(e09_git and e09_sha)
    strict_ok = (
        param_audit.get("strict_raw_compliant") is True
        and int(param_audit.get("leftover_adapter_files", 0)) == 0
    )
    p99_ok = e09_p99 is not None and float(e09_p99) <= float(p99_limit_s)
    improved_sig = delta_acc > 0.0 and p_val < alpha
    tool_no_regress = (
        base_tool_val is None
        or e09_tool_val is None
        or float(e09_tool_val) >= float(base_tool_val) - 1e-6
    )
    schema_ok = e09_tool_val is None or float(e09_tool_val) >= 0.90
    output_ok = e09_out_val >= 0.9999 and e09_crash <= 0.0

    reasons: list[str] = []
    if not live_mode_ok:
        reasons.append(
            f"Non-live run_mode={e09_run_mode!r}; E09 requires REAL_BENCHMARK or SYNTHETIC_DATA."
        )
    if not provenance_ok:
        reasons.append("Missing provenance metadata (git_commit / dataset_sha256).")
    if not improved_sig:
        reasons.append(
            f"No statistically significant accuracy gain (delta={delta_acc * 100.0:+.2f}%, "
            f"McNemar p={p_val:.6f} >= {alpha})."
        )
    if not tool_no_regress or not schema_ok:
        reasons.append(
            f"Tool Argument Validity failed/regressed (e09={e09_tool_val}, base={base_tool_val})."
        )
    if not output_ok:
        reasons.append(
            f"Reliability violated (output_valid={e09_out_val}, crash_rate={e09_crash})."
        )
    if not p99_ok:
        reasons.append(f"P99 latency {e09_p99}s exceeds limit ({p99_limit_s:.1f}s).")
    if not strict_ok:
        reasons.append(
            "Strict <= 7B merged parameter audit / 0 leftover adapters not verified after merge."
        )

    accepted = (
        live_mode_ok
        and provenance_ok
        and improved_sig
        and tool_no_regress
        and schema_ok
        and output_ok
        and p99_ok
        and strict_ok
    )
    return {
        "accepted": accepted,
        "decision": "ACCEPT_E09_MERGED" if accepted else "SKIP_FT_KEEP_NON_FT",
        "delta_accuracy": delta_acc,
        "mcnemar_p_value": round(p_val, 6),
        "p99_latency_s": e09_p99,
        "conditions": {
            "live_evidence_mode": live_mode_ok,
            "provenance_complete": provenance_ok,
            "significant_accuracy_gain": improved_sig,
            "tool_arg_validity_no_regression": tool_no_regress and schema_ok,
            "output_validity_and_zero_crash": output_ok,
            "p99_latency_within_60s": p99_ok,
            "strict_7b_recount_pass": strict_ok,
        },
        "failed_reasons": reasons,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for evaluation runner (supports all E00-E09 benchmarks)."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    supported_cli = {
        "E00",
        *RAG_EXPERIMENT_MODES.keys(),
        "E05",
        "E06",
        *VERIFIER_EXPERIMENTS,
        "E09",
    }
    if args.experiment not in supported_cli:
        print(
            f"[ERROR] CLI runner supports {sorted(supported_cli)}; got {args.experiment!r}.",
            file=sys.stderr,
        )
        return 2

    engine: HybridRetrievalEngine | None = None
    verifier_client: LocalLLMClient | None = None
    verifier_agent: VerificationAgent | None = None
    e09_audit_report: Any = None
    parameter_compliance = "TBD"
    try:
        is_agentic_exp = args.experiment in {"E05", "E06", "E07", "E08", "E09"}
        effective_cfg = resolve_effective_runtime_budget(
            load_app_config(),
            llm_timeout_s=args.llm_timeout,
            max_tokens=(
                args.max_tokens if is_agentic_exp and args.max_tokens != 128 else None
            ),
            llm_backend=args.llm_backend,
        )
        if args.mc_binary_mode != effective_cfg.mc_binary_decomposition.mode:
            effective_cfg = effective_cfg.model_copy(
                update={
                    "mc_binary_decomposition": effective_cfg.mc_binary_decomposition.model_copy(
                        update={"mode": args.mc_binary_mode}
                    )
                }
            )
        if (
            args.fast_path_mode != effective_cfg.fast_path.mode
            or abs(
                float(args.fast_path_rerank_threshold)
                - float(effective_cfg.fast_path.weak_evidence_threshold)
            )
            > 1e-9
        ):
            effective_cfg = effective_cfg.model_copy(
                update={
                    "fast_path": effective_cfg.fast_path.model_copy(
                        update={
                            "mode": args.fast_path_mode,
                            "weak_evidence_threshold": float(args.fast_path_rerank_threshold),
                        }
                    )
                }
            )
        with LocalLLMClient(
            base_url=args.base_url,
            model_name=args.model_name,
            backend=args.llm_backend,
            default_timeout_s=effective_cfg.llm.request_timeout_s,
        ) as client:
            if args.experiment == "E00":
                pipeline_fn: PipelineCallable = E00BaselinePipeline(
                    client,
                    experiment_id="E00",
                    max_tokens=args.max_tokens,
                    timeout_s=effective_cfg.llm.request_timeout_s,
                ).run_question
            elif args.experiment in VERIFIER_EXPERIMENTS:
                if args.parameter_manifest is None:
                    raise ValueError(
                        f"{args.experiment} requires --parameter-manifest "
                        "(frozen_models/parameter_manifest.stack_c.json or stack_d.json) "
                        "so count_parameters.py strict audit runs BEFORE loading the Verifier."
                    )
                tuned = (
                    load_tuned_fusion_settings(args.fusion_config)
                    if args.fusion_config is not None
                    else None
                )
                verifier_client = LocalLLMClient(
                    base_url=args.verifier_base_url,
                    model_name=args.verifier_model_name,
                    backend=args.llm_backend,
                    default_timeout_s=min(15.0, effective_cfg.llm.request_timeout_s),
                )
                engine = HybridRetrievalEngine.from_frozen_index(
                    args.index_dir,
                    bge_model_path=args.bge_model_path,
                    reranker_model_path=args.reranker_model_path,
                    device=args.device,
                    use_fp16=args.fp16,
                    lazy_load_models=False,
                )
                builder = (
                    build_e07_always_verify_pipeline
                    if args.experiment == "E07"
                    else build_e08_selective_fusion_pipeline
                )
                orchestrator, verifier_agent = builder(
                    llm_client=client,
                    verifier_client=verifier_client,
                    retrieval_engine=engine,
                    stack_profile=args.verifier_stack,
                    config=effective_cfg,
                    parameter_manifest_path=args.parameter_manifest,
                    tuned_settings=tuned,
                    index_dir=args.index_dir,
                    loaded_models={
                        "embedding_model": str(args.bge_model_path),
                        "reranker_model": str(args.reranker_model_path),
                    },
                )
                audit = verifier_agent.manifest_audit_report
                if audit is not None:
                    parameter_compliance = (
                        f"PASS (strict raw {audit.total_raw_stored_parameters:,} <= 7B)"
                        if audit.compliant_raw
                        else f"FAIL (strict raw {audit.total_raw_stored_parameters:,} > 7B)"
                    )
                pipeline_fn = orchestrator.run
            elif args.experiment == "E05":
                engine = HybridRetrievalEngine.from_frozen_index(
                    args.index_dir,
                    bge_model_path=args.bge_model_path,
                    reranker_model_path=args.reranker_model_path,
                    device=args.device,
                    use_fp16=args.fp16,
                    lazy_load_models=False,
                )
                orchestrator = build_e05_agentic_pipeline(
                    llm_client=client,
                    retrieval_engine=engine,
                    config=effective_cfg,
                )
                pipeline_fn = orchestrator.run
            elif args.experiment == "E06":
                engine = HybridRetrievalEngine.from_frozen_index(
                    args.index_dir,
                    bge_model_path=args.bge_model_path,
                    reranker_model_path=args.reranker_model_path,
                    device=args.device,
                    use_fp16=args.fp16,
                    lazy_load_models=False,
                )
                orchestrator = build_e06_adaptive_pipeline(
                    llm_client=client,
                    retrieval_engine=engine,
                    config=effective_cfg,
                )
                pipeline_fn = orchestrator.run
            elif args.experiment == "E09":
                if args.parameter_manifest is None:
                    raise ValueError(
                        "E09 requires --parameter-manifest audited by scripts/count_parameters.py "
                        "after scripts/merge_and_recount.py (CON-001 / TRAINING_PLAN.md §4)."
                    )
                if args.ft_gate_report is None:
                    raise ValueError(
                        "E09 requires --ft-gate-report authorizing TRIGGER_FT (S2-08)."
                    )
                engine = HybridRetrievalEngine.from_frozen_index(
                    args.index_dir,
                    bge_model_path=args.bge_model_path,
                    reranker_model_path=args.reranker_model_path,
                    device=args.device,
                    use_fp16=args.fp16,
                    lazy_load_models=False,
                )
                orchestrator, e09_audit_report = build_e09_finetuned_pipeline(
                    llm_client=client,
                    retrieval_engine=engine,
                    config=effective_cfg,
                    parameter_manifest_path=args.parameter_manifest,
                    ft_gate_report_path=args.ft_gate_report,
                )
                if e09_audit_report is not None:
                    parameter_compliance = (
                        f"PASS (strict raw {e09_audit_report.total_raw_stored_parameters:,} <= 7B)"
                        if e09_audit_report.compliant_raw
                        else (
                            f"FAIL (strict raw "
                            f"{e09_audit_report.total_raw_stored_parameters:,} > 7B)"
                        )
                    )
                pipeline_fn = orchestrator.run
            else:
                mode = RAG_EXPERIMENT_MODES[args.experiment]
                engine = HybridRetrievalEngine.from_frozen_index(
                    args.index_dir,
                    bge_model_path=args.bge_model_path if mode["enable_dense"] else None,
                    reranker_model_path=(
                        args.reranker_model_path if mode["enable_rerank"] else None
                    ),
                    device=args.device,
                    use_fp16=args.fp16,
                    lazy_load_models=False,
                )
                pipeline_fn = OneShotRAGPipeline(
                    client,
                    engine,
                    experiment_id=args.experiment,
                    max_tokens=args.max_tokens,
                    timeout_s=args.llm_timeout,
                    mc_binary_config=effective_cfg.mc_binary_decomposition,
                    llm_config=effective_cfg.llm,
                    budget_config=effective_cfg.budget,
                ).run_question

            runner = EvaluationRunner()
            report = runner.evaluate_dataset(
                experiment_id=args.experiment,
                dataset_path=args.dataset,
                pipeline_fn=pipeline_fn,
                run_mode=args.run_mode,
                parameter_compliance=parameter_compliance,
                mc_trace_output=args.mc_trace_output,
            )
            if verifier_agent is not None and verifier_agent.manifest_audit_report is not None:
                audit_rep = verifier_agent.manifest_audit_report
                report["parameter_audit"] = {
                    "stack_profile": verifier_agent.stack_profile,
                    "manifest_path": str(args.parameter_manifest),
                    "strict_raw_compliant": bool(audit_rep.compliant_raw),
                    "unique_compliant": bool(audit_rep.compliant_unique),
                    "total_raw_stored_parameters": audit_rep.total_raw_stored_parameters,
                    "total_unique_parameters": audit_rep.total_unique_parameters,
                    "max_allowed_parameters": audit_rep.max_allowed_parameters,
                }
            elif e09_audit_report is not None:
                report["parameter_audit"] = {
                    "stack_profile": "e09_merged",
                    "manifest_path": str(args.parameter_manifest),
                    "strict_raw_compliant": bool(e09_audit_report.compliant_raw),
                    "unique_compliant": bool(e09_audit_report.compliant_unique),
                    "total_raw_stored_parameters": e09_audit_report.total_raw_stored_parameters,
                    "total_unique_parameters": e09_audit_report.total_unique_parameters,
                    "max_allowed_parameters": e09_audit_report.max_allowed_parameters,
                }
            report["runtime_config"] = {
                "base_url": args.base_url,
                "model_name": args.model_name,
                "llm_backend": args.llm_backend,
                "llm_timeout_s": effective_cfg.llm.request_timeout_s,
                "hard_timeout_s": effective_cfg.budget.hard_timeout_s,
                "soft_time_cap_s": effective_cfg.budget.soft_time_cap_s,
                "max_tokens": (
                    effective_cfg.budget.max_completion_tokens_per_step
                    if args.experiment in {"E05", "E06", "E07", "E08", "E09"}
                    else args.max_tokens
                ),
                "force_finalize_max_tokens": effective_cfg.budget.force_finalize_max_tokens,
                "seed": effective_cfg.llm.seed,
                "temperature": effective_cfg.llm.temperature,
                "device": args.device,
                "fp16": bool(args.fp16),
                "index_dir": str(args.index_dir) if args.experiment != "E00" else None,
                "adaptive_retrieval_enabled": args.experiment in {"E06", "E08", "E09"},
                "adaptive_tools_enabled": args.experiment in {"E06", "E08", "E09"},
                "verifier_enabled": args.experiment in VERIFIER_EXPERIMENTS,
                "verifier_stack": (
                    args.verifier_stack if args.experiment in VERIFIER_EXPERIMENTS else None
                ),
                "fusion_config": (
                    str(args.fusion_config) if args.fusion_config is not None else None
                ),
                "mc_binary_mode": effective_cfg.mc_binary_decomposition.mode,
                "mc_binary_config": effective_cfg.mc_binary_decomposition.model_dump(mode="json"),
                "fast_path_mode": effective_cfg.fast_path.mode,
                "fast_path_config": effective_cfg.fast_path.model_dump(mode="json"),
            }
            report["provenance"] = collect_run_provenance(
                manifest_path=args.parameter_manifest,
                index_dir=args.index_dir if args.experiment != "E00" else None,
                effective_runtime_config=report["runtime_config"],
            )
            report["fallback_count"] = sum(
                1 for row in report["predictions"] if row.get("fallback_used")
            )
            report["markdown_summary"] = render_markdown_summary(report)
            if args.experiment in VERIFIER_EXPERIMENTS and "verifier_table" in report:
                report["markdown_summary"] += render_verifier_table_markdown(
                    report["verifier_table"]
                )

        if args.baseline_report is not None:
            baseline_data = json.loads(args.baseline_report.read_text(encoding="utf-8"))
            report["mcnemar_vs_baseline"] = compare_reports_mcnemar(baseline_data, report)
            if args.experiment == "E09":
                report["e09_acceptance_gate"] = evaluate_e09_acceptance(baseline_data, report)

        save_evaluation_report(report, args.output, overwrite=args.overwrite)
    except Exception as exc:
        print(f"[FATAL EVALUATION ERROR] {exc}", file=sys.stderr)
        return 1
    finally:
        if verifier_client is not None:
            verifier_client.close()
        if engine is not None:
            engine.close()

    print(report["markdown_summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
