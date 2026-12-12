"""Paired evaluation metrics & enablement gate for MC Per-Option Binary Decomposition.

Computes exact multi-choice accuracy, label-level micro precision/recall, under/over-selection
error breakdown, paired ``question_id`` W2R/R2W transitions, exact binomial McNemar p-values
(suitable for small MC sample sizes) + bootstrap 95% CIs, full vs actually-evaluated subset
statistics, skip reasons, latency P50/P95/P99/max (overall & MC-only), extra call/token costs,
and strict Section 5 enablement gating.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence
from typing import Any

from src.evaluation.stats_mcnemar import bootstrap_accuracy_ci, mcnemar_test


def _percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile (0..100) matching ``src/evaluation/metrics.py``."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, pct)) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def exact_mcnemar_pvalue(n01: int, n10: int) -> float:
    """Two-sided exact binomial McNemar p-value (recommended when ``n01 + n10 < 25``)."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def bootstrap_paired_delta_ci(
    baseline_correct: Sequence[bool],
    candidate_correct: Sequence[bool],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Deterministic paired bootstrap 95% CI on ``mean(candidate) - mean(baseline)``."""
    n = len(baseline_correct)
    if n == 0 or len(candidate_correct) != n:
        return {"mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diffs = [
        (1.0 if c else 0.0) - (1.0 if b else 0.0)
        for b, c in zip(baseline_correct, candidate_correct, strict=True)
    ]
    mean_delta = sum(diffs) / n
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        samples.append(total / n)
    samples.sort()
    return {
        "mean_delta": round(mean_delta, 6),
        "ci_low": round(_percentile(samples, 2.5), 6),
        "ci_high": round(_percentile(samples, 97.5), 6),
    }


def classify_mc_error(gold: Sequence[str], pred: Sequence[str]) -> str:
    """Classify a multi-choice prediction as exact / under / over / both."""
    gold_set = {x.strip().upper() for x in gold if x and x.strip()}
    pred_set = {x.strip().upper() for x in pred if x and x.strip()}
    if pred_set == gold_set:
        return "exact"
    missing = gold_set - pred_set
    extra = pred_set - gold_set
    if missing and not extra:
        return "under_selected"
    if extra and not missing:
        return "over_selected"
    return "both_under_and_over"


def _latency_stats(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {
            "count": 0,
            "avg_s": None,
            "p50_s": None,
            "p95_s": None,
            "p99_s": None,
            "max_s": None,
        }
    vals = [max(0.0, float(v)) for v in values]
    return {
        "count": len(vals),
        "avg_s": round(sum(vals) / len(vals), 4),
        "p50_s": round(_percentile(vals, 50.0), 4),
        "p95_s": round(_percentile(vals, 95.0), 4),
        "p99_s": round(_percentile(vals, 99.0), 4),
        "max_s": round(max(vals), 4),
    }


def _row_gold_labels(row: dict[str, Any]) -> list[str]:
    if isinstance(row.get("ground_truth_answers"), list) and row["ground_truth_answers"]:
        return sorted(
            {str(x).strip().upper() for x in row["ground_truth_answers"] if str(x).strip()}
        )
    gt = str(row.get("ground_truth") or "")
    return sorted({tok.strip().upper() for tok in gt.split(",") if tok.strip()})


def _row_pred_labels(row: dict[str, Any]) -> list[str]:
    if isinstance(row.get("predicted_answers"), list) and row["predicted_answers"]:
        return sorted({str(x).strip().upper() for x in row["predicted_answers"] if str(x).strip()})
    pred = str(row.get("predicted") or "")
    return sorted({tok.strip().upper() for tok in pred.split(",") if tok.strip()})


def _compute_mc_subset_metrics(
    rows: Sequence[dict[str, Any]],
    *,
    bootstrap_seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute MC accuracy, Jaccard/F1, label micro P/R, and error breakdown on ``rows``."""
    n = len(rows)
    if n == 0:
        return {
            "count": 0,
            "exact_match_count": 0,
            "exact_match": None,
            "exact_match_ci_95": None,
            "jaccard": None,
            "sample_f1": None,
            "label_micro_precision": None,
            "label_micro_recall": None,
            "label_micro_f1": None,
            "label_tp": 0,
            "label_fp": 0,
            "label_fn": 0,
            "error_breakdown": {
                "exact": 0,
                "under_selected": 0,
                "over_selected": 0,
                "both_under_and_over": 0,
            },
            "avg_gold_labels": None,
            "avg_pred_labels": None,
        }

    correct_vec: list[bool] = []
    jaccards: list[float] = []
    sample_f1s: list[float] = []
    tp = fp = fn = 0
    gold_total = pred_total = 0
    err_counts: Counter[str] = Counter()

    for row in rows:
        gold = set(_row_gold_labels(row))
        pred = set(_row_pred_labels(row))
        gold_total += len(gold)
        pred_total += len(pred)
        inter = len(gold & pred)
        union = len(gold | pred)
        tp += inter
        fp += len(pred - gold)
        fn += len(gold - pred)
        exact = gold == pred and len(gold) > 0
        correct_vec.append(exact)
        jaccards.append(inter / union if union else 0.0)
        sample_f1s.append((2.0 * inter / (len(gold) + len(pred))) if (gold or pred) else 0.0)
        err_counts[classify_mc_error(sorted(gold), sorted(pred))] += 1

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    micro_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    ci = bootstrap_accuracy_ci(correct_vec, n_boot=n_boot, seed=bootstrap_seed).model_dump()

    return {
        "count": n,
        "exact_match_count": sum(1 for c in correct_vec if c),
        "exact_match": round(sum(1 for c in correct_vec if c) / n, 6),
        "exact_match_ci_95": ci,
        "jaccard": round(sum(jaccards) / n, 6),
        "sample_f1": round(sum(sample_f1s) / n, 6),
        "label_micro_precision": round(prec, 6),
        "label_micro_recall": round(rec, 6),
        "label_micro_f1": round(micro_f1, 6),
        "label_tp": tp,
        "label_fp": fp,
        "label_fn": fn,
        "error_breakdown": {
            "exact": err_counts["exact"],
            "under_selected": err_counts["under_selected"],
            "over_selected": err_counts["over_selected"],
            "both_under_and_over": err_counts["both_under_and_over"],
        },
        "avg_gold_labels": round(gold_total / n, 4),
        "avg_pred_labels": round(pred_total / n, 4),
    }


def summarize_single_run(
    report: dict[str, Any],
    *,
    hard_timeout_s: float = 60.0,
    bootstrap_seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Summarize accuracy, MC error modes, subset breakdown, latency, and extra cost for one run."""
    preds: list[dict[str, Any]] = [
        row for row in report.get("predictions", []) if isinstance(row, dict)
    ]
    mc_rows = [r for r in preds if r.get("question_type") == "multi_choice"]
    non_mc_rows = [r for r in preds if r.get("question_type") != "multi_choice"]

    all_correct = [bool(r.get("correct", False)) for r in preds]
    all_latencies = [float(r.get("latency_s", 0.0)) for r in preds]
    mc_latencies = [float(r.get("latency_s", 0.0)) for r in mc_rows]
    exceeds_hard = sum(1 for lat in all_latencies if lat > hard_timeout_s)
    crashes = sum(1 for r in preds if bool(r.get("crashed", False)))
    fallbacks = sum(1 for r in preds if bool(r.get("fallback_used", False)))
    valid_outputs = sum(
        1 for r in preds if (not bool(r.get("crashed", False))) and bool(_row_pred_labels(r))
    )

    evaluated_mc_rows: list[dict[str, Any]] = []
    skipped_mc_rows: list[dict[str, Any]] = []
    skip_reasons: Counter[str] = Counter()
    decision_reasons: Counter[str] = Counter()
    evidence_sources: Counter[str] = Counter()

    extra_calls_total = 0
    extra_prompt_tokens_total = 0
    extra_completion_tokens_total = 0
    decomp_latencies_ms: list[float] = []
    decomp_timeouts = 0
    decomp_backend_errors = 0
    decomp_applied = 0
    decomp_changed = 0
    ungrounded_supported_count = 0
    missing_evidence_mc_count = 0
    hallucinated_eid_count = 0

    for row in mc_rows:
        decomp = row.get("mc_decomposition")
        if not isinstance(decomp, dict):
            skipped_mc_rows.append(row)
            skip_reasons["not_invoked_or_off"] += 1
            continue
        source_kind = str(decomp.get("evidence_source_kind") or "none")
        evidence_sources[source_kind] += 1
        if source_kind == "none":
            missing_evidence_mc_count += 1

        if decomp.get("decision_reason"):
            decision_reasons[str(decomp["decision_reason"])] += 1
        if decomp.get("evaluated"):
            evaluated_mc_rows.append(row)
        else:
            skipped_mc_rows.append(row)
            skip_reasons[str(decomp.get("skip_reason") or "skipped_unspecified")] += 1

        if decomp.get("applied"):
            decomp_applied += 1
        if decomp.get("changed"):
            decomp_changed += 1
        if decomp.get("timed_out"):
            decomp_timeouts += 1
        if decomp.get("backend_error"):
            decomp_backend_errors += 1

        extra_calls_total += int(decomp.get("calls_made") or 0)
        extra_prompt_tokens_total += int(decomp.get("prompt_tokens_added") or 0)
        extra_completion_tokens_total += int(decomp.get("completion_tokens_added") or 0)
        if decomp.get("evaluated") or float(decomp.get("latency_ms") or 0.0) > 0.0:
            decomp_latencies_ms.append(float(decomp.get("latency_ms") or 0.0))

        for v in decomp.get("verdicts") or []:
            if not isinstance(v, dict):
                continue
            if v.get("verdict") == "SUPPORTED" and not v.get("grounded"):
                ungrounded_supported_count += 1
            if v.get("invalid_evidence_ids"):
                hallucinated_eid_count += 1

    mc_all_metrics = _compute_mc_subset_metrics(
        mc_rows, bootstrap_seed=bootstrap_seed, n_boot=n_boot
    )
    mc_eval_metrics = _compute_mc_subset_metrics(
        evaluated_mc_rows, bootstrap_seed=bootstrap_seed, n_boot=n_boot
    )

    overall_em = (sum(1 for c in all_correct if c) / len(all_correct)) if all_correct else None
    overall_ci = (
        bootstrap_accuracy_ci(all_correct, n_boot=n_boot, seed=bootstrap_seed).model_dump()
        if all_correct
        else None
    )

    return {
        "experiment_id": report.get("experiment_id", "UNKNOWN"),
        "run_mode": report.get("run_mode", "UNKNOWN"),
        "mc_binary_mode": (report.get("runtime_config") or {}).get("mc_binary_mode", "off"),
        "git_commit": report.get("git_commit"),
        "dataset_sha256": report.get("dataset_sha256"),
        "total_questions": len(preds),
        "non_mc_count": len(non_mc_rows),
        "non_mc_exact_match_count": sum(1 for r in non_mc_rows if bool(r.get("correct", False))),
        "overall_exact_match_count": sum(1 for c in all_correct if c),
        "overall_exact_match": round(overall_em, 6) if overall_em is not None else None,
        "overall_exact_match_ci_95": overall_ci,
        "mc_all": mc_all_metrics,
        "mc_evaluated_subset": mc_eval_metrics,
        "decomposition_coverage": {
            "mc_total": len(mc_rows),
            "evaluated_count": len(evaluated_mc_rows),
            "skipped_count": len(skipped_mc_rows),
            "skip_rate": round(len(skipped_mc_rows) / len(mc_rows), 6) if mc_rows else 0.0,
            "applied_count": decomp_applied,
            "changed_count": decomp_changed,
            "skip_reasons": dict(sorted(skip_reasons.items())),
            "decision_reasons": dict(sorted(decision_reasons.items())),
            "evidence_sources": dict(sorted(evidence_sources.items())),
        },
        "latency_overall": _latency_stats(all_latencies),
        "latency_mc_only": _latency_stats(mc_latencies),
        "cost_and_stability": {
            "extra_calls_total": extra_calls_total,
            "avg_extra_calls_per_mc": (
                round(extra_calls_total / len(mc_rows), 4) if mc_rows else 0.0
            ),
            "extra_prompt_tokens_total": extra_prompt_tokens_total,
            "extra_completion_tokens_total": extra_completion_tokens_total,
            "avg_extra_tokens_per_mc": (
                round((extra_prompt_tokens_total + extra_completion_tokens_total) / len(mc_rows), 2)
                if mc_rows
                else 0.0
            ),
            "avg_decomp_latency_ms": (
                round(sum(decomp_latencies_ms) / len(decomp_latencies_ms), 3)
                if decomp_latencies_ms
                else 0.0
            ),
            "max_decomp_latency_ms": (
                round(max(decomp_latencies_ms), 3) if decomp_latencies_ms else 0.0
            ),
            "decomp_timeouts": decomp_timeouts,
            "decomp_backend_errors": decomp_backend_errors,
            "ungrounded_supported_verdicts": ungrounded_supported_count,
            "hallucinated_evidence_id_verdicts": hallucinated_eid_count,
            "missing_evidence_mc_count": missing_evidence_mc_count,
            "fallback_count": fallbacks,
            "exceeds_hard_timeout_count": exceeds_hard,
            "output_validity_rate": round(valid_outputs / len(preds), 6) if preds else 0.0,
            "crash_rate": round(crashes / len(preds), 6) if preds else 0.0,
        },
    }


def _paired_comparison(
    base_map: dict[str, dict[str, Any]],
    cand_map: dict[str, dict[str, Any]],
    shared_ids: list[str],
    *,
    bootstrap_seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, Any]:
    base_vec: list[bool] = []
    cand_vec: list[bool] = []
    w2r_items: list[dict[str, Any]] = []
    r2w_items: list[dict[str, Any]] = []
    both_right = 0
    both_wrong = 0

    for qid in shared_ids:
        b_row = base_map[qid]
        c_row = cand_map[qid]
        b_ok = bool(b_row.get("correct", False))
        c_ok = bool(c_row.get("correct", False))
        base_vec.append(b_ok)
        cand_vec.append(c_ok)
        c_decomp = c_row.get("mc_decomposition") or {}
        item_info = {
            "question_id": qid,
            "question_type": c_row.get("question_type"),
            "gold": _row_gold_labels(c_row),
            "baseline_pred": _row_pred_labels(b_row),
            "candidate_pred": _row_pred_labels(c_row),
            "baseline_error_type": classify_mc_error(
                _row_gold_labels(b_row), _row_pred_labels(b_row)
            ),
            "candidate_error_type": classify_mc_error(
                _row_gold_labels(c_row), _row_pred_labels(c_row)
            ),
            "decision_reason": c_decomp.get("decision_reason"),
            "checked_labels": c_decomp.get("checked_labels", []),
        }
        if (not b_ok) and c_ok:
            w2r_items.append(item_info)
        elif b_ok and (not c_ok):
            r2w_items.append(item_info)
        elif b_ok and c_ok:
            both_right += 1
        else:
            both_wrong += 1

    w2r = len(w2r_items)
    r2w = len(r2w_items)
    chi2_res = mcnemar_test(base_vec, cand_vec) if shared_ids else None
    exact_p = exact_mcnemar_pvalue(w2r, r2w)
    delta_ci = bootstrap_paired_delta_ci(
        base_vec, cand_vec, n_boot=n_boot, seed=bootstrap_seed
    )
    return {
        "matched_questions": len(shared_ids),
        "baseline_correct": sum(1 for x in base_vec if x),
        "candidate_correct": sum(1 for x in cand_vec if x),
        "delta_exact_match": delta_ci["mean_delta"],
        "delta_ci_95": [delta_ci["ci_low"], delta_ci["ci_high"]],
        "w2r_count": w2r,
        "r2w_count": r2w,
        "net_gain": w2r - r2w,
        "both_right": both_right,
        "both_wrong": both_wrong,
        "mcnemar_exact_p_value": round(exact_p, 6),
        "mcnemar_chi2_statistic": chi2_res.statistic if chi2_res is not None else 0.0,
        "mcnemar_chi2_p_value": chi2_res.p_value if chi2_res is not None else 1.0,
        "significant_exact_0_05": exact_p < 0.05,
        "w2r_items": w2r_items,
        "r2w_items": r2w_items,
    }


def compare_mc_binary_reports(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    hard_timeout_s: float = 60.0,
    bootstrap_seed: int = 42,
    n_boot: int = 2000,
    strict_dataset_sha: bool = True,
) -> dict[str, Any]:
    """Compare a candidate MC decomposition report against ``off`` baseline by ``question_id``."""
    base_sha = str(baseline_report.get("dataset_sha256") or "").strip().lower()
    cand_sha = str(candidate_report.get("dataset_sha256") or "").strip().lower()
    if strict_dataset_sha and base_sha and cand_sha and base_sha != cand_sha:
        raise ValueError(
            f"Dataset SHA mismatch: baseline={base_sha!r} != candidate={cand_sha!r}"
        )

    base_summary = summarize_single_run(
        baseline_report,
        hard_timeout_s=hard_timeout_s,
        bootstrap_seed=bootstrap_seed,
        n_boot=n_boot,
    )
    cand_summary = summarize_single_run(
        candidate_report,
        hard_timeout_s=hard_timeout_s,
        bootstrap_seed=bootstrap_seed,
        n_boot=n_boot,
    )

    base_map = {
        str(r["question_id"]): r
        for r in baseline_report.get("predictions", [])
        if isinstance(r, dict) and "question_id" in r
    }
    cand_map = {
        str(r["question_id"]): r
        for r in candidate_report.get("predictions", [])
        if isinstance(r, dict) and "question_id" in r
    }
    shared_all = sorted(set(base_map.keys()) & set(cand_map.keys()))
    shared_mc = [
        qid
        for qid in shared_all
        if base_map[qid].get("question_type") == "multi_choice"
        or cand_map[qid].get("question_type") == "multi_choice"
    ]
    shared_evaluated_mc = [
        qid
        for qid in shared_mc
        if isinstance(cand_map[qid].get("mc_decomposition"), dict)
        and bool(cand_map[qid]["mc_decomposition"].get("evaluated"))
    ]

    paired_overall = _paired_comparison(
        base_map, cand_map, shared_all, bootstrap_seed=bootstrap_seed, n_boot=n_boot
    )
    paired_mc_all = _paired_comparison(
        base_map, cand_map, shared_mc, bootstrap_seed=bootstrap_seed, n_boot=n_boot
    )
    paired_mc_evaluated = _paired_comparison(
        base_map, cand_map, shared_evaluated_mc, bootstrap_seed=bootstrap_seed, n_boot=n_boot
    )

    gate = evaluate_mc_binary_enablement_gate(
        cand_summary=cand_summary,
        paired_overall=paired_overall,
        paired_mc_all=paired_mc_all,
        hard_timeout_s=hard_timeout_s,
    )

    return {
        "baseline": base_summary,
        "candidate": cand_summary,
        "paired_overall": paired_overall,
        "paired_mc_all": paired_mc_all,
        "paired_mc_evaluated_subset": paired_mc_evaluated,
        "enablement_gate": gate,
    }


def evaluate_mc_binary_enablement_gate(
    *,
    cand_summary: dict[str, Any],
    paired_overall: dict[str, Any],
    paired_mc_all: dict[str, Any],
    hard_timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Evaluate strict Section 5 competition enablement gate (fail-closed -> keep ``off``)."""
    run_mode = str(cand_summary.get("run_mode") or "UNKNOWN")
    live_e2e_ok = run_mode in {"REAL_BENCHMARK", "SYNTHETIC_DATA"}
    mc_em_improved = float(paired_mc_all.get("delta_exact_match") or 0.0) > 0.0
    w2r_gt_r2w = int(paired_mc_all.get("w2r_count", 0)) > int(paired_mc_all.get("r2w_count", 0))
    overall_preserved = float(paired_overall.get("delta_exact_match") or 0.0) >= -1e-9

    p99 = (cand_summary.get("latency_overall") or {}).get("p99_s")
    p99_ok = p99 is not None and float(p99) <= hard_timeout_s
    cost = cand_summary.get("cost_and_stability") or {}
    hard_timeout_ok = int(cost.get("exceeds_hard_timeout_count", 0)) == 0
    validity_ok = float(cost.get("output_validity_rate", 0.0)) >= 0.999999
    crash_ok = float(cost.get("crash_rate", 1.0)) <= 0.0

    reasons: list[str] = []
    if not live_e2e_ok:
        reasons.append(
            f"run_mode={run_mode!r} is not live post-patch end-to-end "
            "(requires REAL_BENCHMARK or SYNTHETIC_DATA; replay cannot authorize enablement)."
        )
    if not mc_em_improved:
        reasons.append(
            f"MC Exact Match did not improve (delta={paired_mc_all.get('delta_exact_match')})."
        )
    if not w2r_gt_r2w:
        reasons.append(
            f"Paired W2R ({paired_mc_all.get('w2r_count')}) is not strictly greater than "
            f"R2W ({paired_mc_all.get('r2w_count')})."
        )
    if not overall_preserved:
        reasons.append(
            f"Overall Exact Match regressed (delta={paired_overall.get('delta_exact_match')})."
        )
    if not p99_ok:
        reasons.append(f"Overall P99 latency ({p99}s) exceeds {hard_timeout_s:.1f}s limit.")
    if not hard_timeout_ok:
        n_over = cost.get("exceeds_hard_timeout_count")
        reasons.append(f"{n_over} question(s) exceeded hard timeout {hard_timeout_s:.1f}s.")
    if not validity_ok:
        reasons.append(f"Output validity rate {cost.get('output_validity_rate')} < 1.0.")
    if not crash_ok:
        reasons.append(f"Crash rate {cost.get('crash_rate')} > 0.0.")

    passed = (
        live_e2e_ok
        and mc_em_improved
        and w2r_gt_r2w
        and overall_preserved
        and p99_ok
        and hard_timeout_ok
        and validity_ok
        and crash_ok
    )
    return {
        "eligible_for_competition_enablement": passed,
        "recommended_competition_mode": (
            cand_summary.get("mc_binary_mode", "off") if passed else "off"
        ),
        "conditions": {
            "live_end_to_end": live_e2e_ok,
            "mc_exact_match_improved": mc_em_improved,
            "w2r_strictly_gt_r2w": w2r_gt_r2w,
            "overall_exact_match_preserved": overall_preserved,
            "p99_within_60s": p99_ok,
            "all_within_hard_timeout": hard_timeout_ok,
            "output_validity_100pct": validity_ok,
            "crash_rate_0pct": crash_ok,
        },
        "failed_reasons": reasons,
    }
