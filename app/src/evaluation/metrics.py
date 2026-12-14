"""Official 18 evaluation metrics and 5+ Verifier metrics (EVALUATION_PLAN.md §3).

Implements deterministic, zero-hallucination computation for:
  - Task Quality: Accuracy, Macro F1 (4 classes A/B/C/D)
  - Retrieval Quality: Recall@K (K=3,5,10), Precision@K, MRR, nDCG@K
  - Tool & Agent: Tool Selection Accuracy, Argument Validity Rate, Execution Success Rate,
    Avg Tool Calls/Question
  - System & Reliability: Avg/P50/P95/P99 Latency (s), Peak RAM (GB), Peak VRAM (GB),
    Throughput (Q/min), Output Validity Rate, Crash Rate, Parameter Compliance
  - Verifier (E07/E08): W2R, R2W, Net Gain, Disagreement Accuracy, Trigger Rate, Extra Latency
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.contracts.models import AnswerLabel, QuestionType, canonicalize_answer_labels

CANONICAL_LABELS: tuple[str, ...] = ("A", "B", "C", "D")
_LABEL_SPLIT_RE = re.compile(r"(?:\s*(?:,|;|\||/|&|\+|\bvà\b|\bva\b|\band\b)\s*|\s+)", re.I)


class QuestionEvalRecord(BaseModel):
    """Normalized per-question record consumed by the evaluation metrics engine."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    question_type: QuestionType = QuestionType.SINGLE_CHOICE
    ground_truth: AnswerLabel
    ground_truth_answers: list[AnswerLabel] = Field(default_factory=list)
    predicted_answer: AnswerLabel | None = None
    predicted_answers: list[AnswerLabel] = Field(default_factory=list)
    latency_s: float = Field(default=0.0, ge=0.0)
    output_valid: bool = True
    crashed: bool = False
    fallback_used: bool = False
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    gold_chunk_ids: list[str] | None = None
    expected_tool_names: list[str] | None = None
    used_tool_names: list[str] = Field(default_factory=list)
    tool_calls_total: int = Field(default=0, ge=0)
    tool_calls_valid_first_try: int = Field(default=0, ge=0)
    tool_calls_succeeded: int = Field(default=0, ge=0)
    peak_ram_mb: float | None = None
    peak_vram_mb: float | None = None
    main_initial_answer: AnswerLabel | None = None
    main_initial_answers: list[AnswerLabel] = Field(default_factory=list)
    verifier_triggered: bool = False
    verifier_verdict: str | None = None
    verifier_answer: AnswerLabel | None = None
    verifier_answers: list[AnswerLabel] = Field(default_factory=list)
    verifier_latency_ms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def sync_multi_answer_fields(self) -> QuestionEvalRecord:
        if self.ground_truth_answers:
            self.ground_truth_answers = canonicalize_answer_labels(self.ground_truth_answers)
            if self.ground_truth not in self.ground_truth_answers:
                self.ground_truth = self.ground_truth_answers[0]
        else:
            self.ground_truth_answers = [self.ground_truth]

        if self.predicted_answers:
            self.predicted_answers = canonicalize_answer_labels(self.predicted_answers)
            if (
                self.predicted_answer is None
                or self.predicted_answer not in self.predicted_answers
            ):
                self.predicted_answer = self.predicted_answers[0]
        elif self.predicted_answer is not None:
            self.predicted_answers = [self.predicted_answer]

        if self.main_initial_answers:
            self.main_initial_answers = canonicalize_answer_labels(self.main_initial_answers)
            if (
                self.main_initial_answer is None
                or self.main_initial_answer not in self.main_initial_answers
            ):
                self.main_initial_answer = self.main_initial_answers[0]
        elif self.main_initial_answer is not None:
            self.main_initial_answers = [self.main_initial_answer]

        if self.verifier_answers:
            self.verifier_answers = canonicalize_answer_labels(self.verifier_answers)
            if (
                self.verifier_answer is None
                or self.verifier_answer not in self.verifier_answers
            ):
                self.verifier_answer = self.verifier_answers[0]
        elif self.verifier_answer is not None:
            self.verifier_answers = [self.verifier_answer]

        return self


def _normalize_label_set(val: Any) -> frozenset[str]:
    """Normalize single or multi-answer representations into a canonical frozenset of strings."""
    if val is None:
        return frozenset()
    if isinstance(val, AnswerLabel):
        return frozenset({val.value})
    if isinstance(val, str):
        cleaned = val.strip().strip("[]() ")
        if not cleaned:
            return frozenset()
        parts = [tok.strip().upper() for tok in _LABEL_SPLIT_RE.split(cleaned) if tok.strip()]
        return frozenset(parts)
    if isinstance(val, Sequence | set | frozenset):
        out: set[str] = set()
        for item in val:
            if isinstance(item, AnswerLabel):
                out.add(item.value)
            elif item is not None:
                tok = str(item).strip().upper()
                if tok:
                    out.add(tok)
        return frozenset(out)
    tok = str(val).strip().upper()
    return frozenset({tok}) if tok else frozenset()


def score_answer_sets(
    ground_truth: Any,
    predicted: Any,
) -> dict[str, float | bool]:
    """Grade one question supporting both single-answer and multi-answer label sets."""
    gt_set = _normalize_label_set(ground_truth)
    pred_set = _normalize_label_set(predicted)

    inter = len(gt_set & pred_set)
    union = len(gt_set | pred_set)
    exact = bool(gt_set) and (pred_set == gt_set)
    jaccard = (inter / union) if union > 0 else 0.0
    denom_f1 = len(gt_set) + len(pred_set)
    sample_f1 = (2.0 * inter / denom_f1) if denom_f1 > 0 else 0.0
    precision = (inter / len(pred_set)) if pred_set else 0.0
    recall = (inter / len(gt_set)) if gt_set else 0.0
    strict_subset = bool(pred_set) and (pred_set < gt_set)

    return {
        "exact_match": exact,
        "jaccard": jaccard,
        "sample_f1": sample_f1,
        "precision": precision,
        "recall": recall,
        "strict_subset": strict_subset,
    }


def compute_accuracy(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
) -> float:
    """Compute exact-match accuracy in [0.0, 1.0] (identical for single & multi-choice sets)."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    if not y_true:
        return 0.0
    hits = sum(
        1
        for gt, pred in zip(y_true, y_pred, strict=True)
        if bool(score_answer_sets(gt, pred)["exact_match"])
    )
    return hits / len(y_true)


def compute_jaccard_score(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
) -> float:
    """Compute mean per-question Jaccard overlap ``|Y ∩ Y_hat| / |Y ∪ Y_hat|`` in [0.0, 1.0]."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    if not y_true:
        return 0.0
    total = sum(
        float(score_answer_sets(gt, pred)["jaccard"])
        for gt, pred in zip(y_true, y_pred, strict=True)
    )
    return total / len(y_true)


def compute_sample_f1(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
) -> float:
    """Compute mean per-question set F1 ``2|Y ∩ Y_hat| / (|Y| + |Y_hat|)`` in [0.0, 1.0]."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    if not y_true:
        return 0.0
    total = sum(
        float(score_answer_sets(gt, pred)["sample_f1"])
        for gt, pred in zip(y_true, y_pred, strict=True)
    )
    return total / len(y_true)


def compute_macro_f1(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    labels: Sequence[str] = CANONICAL_LABELS,
) -> float:
    """Compute per-label Macro F1 over ``labels`` (A/B/C/D) for single and multi-label sets."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    if not y_true or not labels:
        return 0.0

    norm_true = [_normalize_label_set(gt) for gt in y_true]
    norm_pred = [_normalize_label_set(pred) for pred in y_pred]

    f1_scores: list[float] = []
    for lbl in labels:
        tp = sum(
            1
            for gt, pred in zip(norm_true, norm_pred, strict=True)
            if lbl in gt and lbl in pred
        )
        fp = sum(
            1
            for gt, pred in zip(norm_true, norm_pred, strict=True)
            if lbl not in gt and lbl in pred
        )
        fn = sum(
            1
            for gt, pred in zip(norm_true, norm_pred, strict=True)
            if lbl in gt and lbl not in pred
        )
        denom = (2 * tp) + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return sum(f1_scores) / len(f1_scores)


def compute_recall_at_k(
    retrieved_lists: Sequence[Sequence[str]],
    gold_sets: Sequence[set[str]],
    k: int,
) -> float | None:
    """Compute Recall@K: fraction of questions with >= 1 gold chunk in top-K."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if len(retrieved_lists) != len(gold_sets):
        raise ValueError("retrieved_lists and gold_sets must have equal length")
    valid_pairs = [
        (ret[:k], gold)
        for ret, gold in zip(retrieved_lists, gold_sets, strict=True)
        if gold
    ]
    if not valid_pairs:
        return None
    hits = sum(1 for top_k, gold in valid_pairs if any(cid in gold for cid in top_k))
    return hits / len(valid_pairs)


def compute_precision_at_k(
    retrieved_lists: Sequence[Sequence[str]],
    gold_sets: Sequence[set[str]],
    k: int,
) -> float | None:
    """Compute Precision@K: average fraction of top-K retrieved chunks that are relevant."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if len(retrieved_lists) != len(gold_sets):
        raise ValueError("retrieved_lists and gold_sets must have equal length")
    valid_pairs = [
        (ret[:k], gold)
        for ret, gold in zip(retrieved_lists, gold_sets, strict=True)
        if gold
    ]
    if not valid_pairs:
        return None
    precisions = [sum(1 for cid in top_k if cid in gold) / k for top_k, gold in valid_pairs]
    return sum(precisions) / len(precisions)


def compute_mrr(
    retrieved_lists: Sequence[Sequence[str]],
    gold_sets: Sequence[set[str]],
) -> float | None:
    """Compute Mean Reciprocal Rank (MRR) over questions with non-empty gold chunk sets."""
    if len(retrieved_lists) != len(gold_sets):
        raise ValueError("retrieved_lists and gold_sets must have equal length")
    valid_pairs = [
        (ret, gold) for ret, gold in zip(retrieved_lists, gold_sets, strict=True) if gold
    ]
    if not valid_pairs:
        return None
    rr_values: list[float] = []
    for ret, gold in valid_pairs:
        rr = 0.0
        for rank, cid in enumerate(ret, start=1):
            if cid in gold:
                rr = 1.0 / rank
                break
        rr_values.append(rr)
    return sum(rr_values) / len(rr_values)


def compute_ndcg_at_k(
    retrieved_lists: Sequence[Sequence[str]],
    gold_sets: Sequence[set[str]],
    k: int,
) -> float | None:
    """Compute binary-relevance nDCG@K = mean(DCG@K / IDCG@K)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if len(retrieved_lists) != len(gold_sets):
        raise ValueError("retrieved_lists and gold_sets must have equal length")
    valid_pairs = [
        (ret[:k], gold)
        for ret, gold in zip(retrieved_lists, gold_sets, strict=True)
        if gold
    ]
    if not valid_pairs:
        return None

    ndcg_scores: list[float] = []
    for top_k, gold in valid_pairs:
        seen_relevant: set[str] = set()
        dcg = 0.0
        for rank, cid in enumerate(top_k, start=1):
            if cid in gold and cid not in seen_relevant:
                dcg += 1.0 / math.log2(rank + 1)
                seen_relevant.add(cid)
        ideal_count = min(k, len(gold))
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
        ndcg_scores.append((dcg / idcg) if idcg > 0.0 else 0.0)
    return sum(ndcg_scores) / len(ndcg_scores)


def compute_retrieval_metrics(
    records: Sequence[QuestionEvalRecord],
    *,
    is_no_rag: bool = False,
) -> dict[str, float | None]:
    """Compute Recall@{3,5,10}, Precision@5, MRR, and nDCG@5 (None if E00 or unannotated)."""
    if is_no_rag:
        return {
            "recall_at_3": None,
            "recall_at_5": None,
            "recall_at_10": None,
            "precision_at_5": None,
            "mrr": None,
            "ndcg_at_5": None,
        }

    annotated = [rec for rec in records if rec.gold_chunk_ids]
    if not annotated:
        return {
            "recall_at_3": None,
            "recall_at_5": None,
            "recall_at_10": None,
            "precision_at_5": None,
            "mrr": None,
            "ndcg_at_5": None,
        }

    ret_lists = [rec.retrieved_chunk_ids for rec in annotated]
    gold_sets = [set(rec.gold_chunk_ids or ()) for rec in annotated]
    return {
        "recall_at_3": compute_recall_at_k(ret_lists, gold_sets, k=3),
        "recall_at_5": compute_recall_at_k(ret_lists, gold_sets, k=5),
        "recall_at_10": compute_recall_at_k(ret_lists, gold_sets, k=10),
        "precision_at_5": compute_precision_at_k(ret_lists, gold_sets, k=5),
        "mrr": compute_mrr(ret_lists, gold_sets),
        "ndcg_at_5": compute_ndcg_at_k(ret_lists, gold_sets, k=5),
    }


def compute_tool_metrics(records: Sequence[QuestionEvalRecord]) -> dict[str, float | None]:
    """Compute Tool Selection Accuracy, Arg Validity, Execution Success, and Avg Tools/Q."""
    n_total = len(records)
    if n_total == 0:
        return {
            "tool_selection_accuracy": None,
            "tool_argument_validity_rate": None,
            "tool_execution_success_rate": None,
            "avg_tool_calls_per_question": 0.0,
        }

    annotated_sel = [rec for rec in records if rec.expected_tool_names is not None]
    if annotated_sel:
        sel_hits = sum(
            1
            for rec in annotated_sel
            if set(rec.used_tool_names) == set(rec.expected_tool_names or ())
        )
        tool_selection_accuracy: float | None = sel_hits / len(annotated_sel)
    else:
        tool_selection_accuracy = None

    total_calls = sum(rec.tool_calls_total for rec in records)
    valid_calls = sum(rec.tool_calls_valid_first_try for rec in records)
    succeeded_calls = sum(rec.tool_calls_succeeded for rec in records)

    return {
        "tool_selection_accuracy": tool_selection_accuracy,
        "tool_argument_validity_rate": (valid_calls / total_calls) if total_calls > 0 else None,
        "tool_execution_success_rate": (succeeded_calls / total_calls) if total_calls > 0 else None,
        "avg_tool_calls_per_question": total_calls / n_total,
    }


def compute_system_metrics(
    records: Sequence[QuestionEvalRecord],
    *,
    total_wall_time_s: float | None = None,
    parameter_compliance: str = "TBD",
) -> dict[str, Any]:
    """Compute latency percentiles, RAM/VRAM peaks, throughput, validity, and crash rate."""
    n_total = len(records)
    if n_total == 0:
        return {
            "avg_latency_s": 0.0,
            "p50_latency_s": 0.0,
            "p95_latency_s": 0.0,
            "p99_latency_s": 0.0,
            "peak_ram_gb": None,
            "peak_vram_gb": None,
            "throughput_qpm": 0.0,
            "output_validity_rate": 0.0,
            "crash_rate": 0.0,
            "parameter_compliance": parameter_compliance,
        }

    latencies = np.asarray([rec.latency_s for rec in records], dtype=float)
    avg_lat = float(np.mean(latencies))
    p50, p95, p99 = (float(x) for x in np.percentile(latencies, [50, 95, 99]))

    ram_vals = [rec.peak_ram_mb for rec in records if rec.peak_ram_mb is not None]
    vram_vals = [rec.peak_vram_mb for rec in records if rec.peak_vram_mb is not None]
    peak_ram_gb = round(max(ram_vals) / 1024.0, 4) if ram_vals else None
    peak_vram_gb = round(max(vram_vals) / 1024.0, 4) if vram_vals else None

    effective_wall_s = (
        float(total_wall_time_s) if total_wall_time_s is not None else float(np.sum(latencies))
    )
    throughput_qpm = (n_total / (effective_wall_s / 60.0)) if effective_wall_s > 0.0 else 0.0

    valid_count = sum(1 for rec in records if rec.output_valid)
    crash_count = sum(1 for rec in records if rec.crashed)

    return {
        "avg_latency_s": round(avg_lat, 6),
        "p50_latency_s": round(p50, 6),
        "p95_latency_s": round(p95, 6),
        "p99_latency_s": round(p99, 6),
        "peak_ram_gb": peak_ram_gb,
        "peak_vram_gb": peak_vram_gb,
        "throughput_qpm": round(throughput_qpm, 4),
        "output_validity_rate": valid_count / n_total,
        "crash_rate": crash_count / n_total,
        "parameter_compliance": parameter_compliance,
    }


def compute_verifier_metrics(records: Sequence[QuestionEvalRecord]) -> dict[str, Any]:
    """Compute W2R, R2W, Net Gain over total N, plus comparability/error/fallback counts (S2-04)."""
    n_total = len(records)
    if n_total == 0:
        return {
            "total_questions": 0,
            "comparable_count": 0,
            "non_comparable_count": 0,
            "w2r_count": 0,
            "r2w_count": 0,
            "error_count": 0,
            "fallback_count": 0,
            "crashed_count": 0,
            "w2r_rate": None,
            "r2w_rate": None,
            "net_gain": None,
            "disagreement_accuracy": None,
            "verification_trigger_rate": 0.0,
            "extra_latency_ms": 0.0,
        }

    triggered_count = sum(1 for rec in records if rec.verifier_triggered)
    trigger_rate = triggered_count / n_total
    extra_latency_ms = sum(rec.verifier_latency_ms for rec in records) / n_total
    fallback_count = sum(1 for rec in records if rec.fallback_used)
    crashed_count = sum(1 for rec in records if rec.crashed)
    verifier_error_count = sum(
        1
        for rec in records
        if rec.crashed or str(rec.verifier_verdict or "").upper() == "ERROR"
    )

    comparable = [rec for rec in records if rec.main_initial_answers and not rec.crashed]
    if not comparable:
        return {
            "total_questions": n_total,
            "comparable_count": 0,
            "non_comparable_count": n_total,
            "w2r_count": 0,
            "r2w_count": 0,
            "error_count": verifier_error_count,
            "fallback_count": fallback_count,
            "crashed_count": crashed_count,
            "w2r_rate": None,
            "r2w_rate": None,
            "net_gain": None,
            "disagreement_accuracy": None,
            "verification_trigger_rate": trigger_rate,
            "extra_latency_ms": round(extra_latency_ms, 4),
        }

    w2r_count = 0
    r2w_count = 0
    disagreements: list[QuestionEvalRecord] = []

    for rec in comparable:
        gt_set = set(rec.ground_truth_answers)
        main_correct = set(rec.main_initial_answers) == gt_set
        final_correct = set(rec.predicted_answers) == gt_set
        if (not main_correct) and final_correct:
            w2r_count += 1
        elif main_correct and (not final_correct):
            r2w_count += 1

        if (
            rec.verifier_triggered
            and rec.verifier_answers
            and set(rec.verifier_answers) != set(rec.main_initial_answers)
        ):
            disagreements.append(rec)

    # S2-04: Denominator is strictly total N (not just comparable subset)
    w2r_rate = w2r_count / n_total
    r2w_rate = r2w_count / n_total
    net_gain = w2r_rate - r2w_rate

    if disagreements:
        dis_hits = sum(
            1
            for rec in disagreements
            if set(rec.predicted_answers) == set(rec.ground_truth_answers)
        )
        disagreement_accuracy: float | None = dis_hits / len(disagreements)
    else:
        disagreement_accuracy = None

    return {
        "total_questions": n_total,
        "comparable_count": len(comparable),
        "non_comparable_count": n_total - len(comparable),
        "w2r_count": w2r_count,
        "r2w_count": r2w_count,
        "error_count": verifier_error_count,
        "fallback_count": fallback_count,
        "crashed_count": crashed_count,
        "w2r_rate": w2r_rate,
        "r2w_rate": r2w_rate,
        "net_gain": net_gain,
        "disagreement_accuracy": disagreement_accuracy,
        "verification_trigger_rate": trigger_rate,
        "extra_latency_ms": round(extra_latency_ms, 4),
    }


def compute_question_type_breakdown(
    records: Sequence[QuestionEvalRecord],
) -> dict[str, dict[str, Any]]:
    """Compute per-``question_type`` exact-match, Jaccard, Sample F1, and cardinality stats."""
    grouped: dict[str, list[QuestionEvalRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.question_type.value].append(rec)

    breakdown: dict[str, dict[str, Any]] = {}
    for qtype in sorted(grouped.keys()):
        bucket = grouped[qtype]
        y_t = [rec.ground_truth_answers for rec in bucket]
        y_p = [rec.predicted_answers for rec in bucket]
        subset_hits = sum(
            1 for gt, pred in zip(y_t, y_p, strict=True)
            if bool(score_answer_sets(gt, pred)["strict_subset"])
        )
        breakdown[qtype] = {
            "count": len(bucket),
            "exact_match_accuracy": compute_accuracy(y_t, y_p),
            "jaccard_score": compute_jaccard_score(y_t, y_p),
            "sample_f1": compute_sample_f1(y_t, y_p),
            "partial_subset_rate": subset_hits / len(bucket),
            "avg_gold_labels": round(sum(len(gt) for gt in y_t) / len(bucket), 4),
            "avg_pred_labels": round(sum(len(pred) for pred in y_p) / len(bucket), 4),
        }
    return breakdown


def compute_all_metrics(
    records: Sequence[QuestionEvalRecord],
    *,
    experiment_id: str = "E00",
    total_wall_time_s: float | None = None,
    parameter_compliance: str = "TBD",
) -> dict[str, Any]:
    """Compute the complete 18-metric + Multi-Choice + Verifier evaluation dictionary."""
    y_true = [rec.ground_truth_answers for rec in records]
    y_pred = [rec.predicted_answers for rec in records]

    is_no_rag = experiment_id.strip().upper() == "E00"
    effective_param_status = "N/A (No RAG)" if is_no_rag else parameter_compliance
    exact_acc = compute_accuracy(y_true, y_pred)

    metrics: dict[str, Any] = {
        "total_questions": len(records),
        "accuracy": exact_acc,
        "exact_match_accuracy": exact_acc,
        "jaccard_score": compute_jaccard_score(y_true, y_pred),
        "sample_f1": compute_sample_f1(y_true, y_pred),
        "macro_f1": compute_macro_f1(y_true, y_pred),
        "by_question_type": compute_question_type_breakdown(records),
    }
    metrics.update(compute_retrieval_metrics(records, is_no_rag=is_no_rag))
    metrics.update(compute_tool_metrics(records))
    metrics.update(
        compute_system_metrics(
            records,
            total_wall_time_s=total_wall_time_s,
            parameter_compliance=effective_param_status,
        )
    )
    metrics["verifier"] = compute_verifier_metrics(records)
    return metrics
