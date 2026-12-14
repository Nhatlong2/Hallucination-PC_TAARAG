"""Per-question fusion signal capture for ``E07``/``E08`` verifier benchmarks (M5-T04).

Records, for every evaluated question, the exact component signals consumed by
``S(a) = alpha*P_main + beta*P_verifier + gamma*E + delta*T`` (TDD §10.2) so that
``scripts/tune_fusion_dev.py`` can re-score fusion weights and the margin threshold OFFLINE
on ``dev_tuning.jsonl`` without re-running any LLM. Only values already computed by the
pipeline (calibrated token-logprob probabilities, deterministic ``E``/``T`` scores) are stored;
nothing is invented or self-reported by an LLM.
"""

from __future__ import annotations

from typing import Any

from src.contracts.models import (
    AgentState,
    AnswerLabel,
    FinalAnswer,
    QuestionInput,
    VerificationResult,
)
from src.fusion.calibration import has_negation_cue
from src.fusion.decision_fusion import compute_evidence_support, compute_tool_consistency

DEFAULT_WEAK_RERANK_THRESHOLD = 0.55
_VERIFIER_USABLE_VERDICTS = frozenset({"AGREE", "DISAGREE", "INSUFFICIENT_EVIDENCE"})


def _serialize(dist: dict[AnswerLabel, float] | None) -> dict[str, float] | None:
    if not dist:
        return None
    return {lbl.value: float(val) for lbl, val in sorted(dist.items(), key=lambda kv: kv[0].value)}


def verifier_probs_if_usable(ver: VerificationResult) -> dict[AnswerLabel, float] | None:
    """Return calibrated verifier probabilities only if the verifier actually produced a vote."""
    if (
        ver.triggered
        and ver.verdict in _VERIFIER_USABLE_VERDICTS
        and ver.verifier_option_probs
    ):
        return dict(ver.verifier_option_probs)
    return None


def collect_fusion_signals(
    question: QuestionInput,
    state: AgentState,
    final_answer: FinalAnswer,
    *,
    weak_rerank_threshold: float = DEFAULT_WEAK_RERANK_THRESHOLD,
) -> dict[str, Any]:
    """Capture JSON-serializable fusion component signals for one evaluated question."""
    ev_scores = compute_evidence_support(question, state.evidences)
    tool_scores = compute_tool_consistency(question, state.tool_history)

    tool_contradiction = False
    if tool_scores and state.main_candidate is not None:
        best = max(tool_scores.items(), key=lambda kv: (kv[1], -ord(kv[0].value)))
        tool_contradiction = best[1] >= 0.99 and best[0] != state.main_candidate

    max_rerank = max((float(ev.rerank_score) for ev in state.evidences), default=0.0)
    has_tool_error = any(
        res.status in {"error", "timeout", "blocked"} for _, res in state.tool_history
    )
    ver = final_answer.verification
    ver_probs = verifier_probs_if_usable(ver)

    return {
        "main_probs": _serialize(state.main_option_probs),
        "main_candidate": (
            state.main_candidate.value if state.main_candidate is not None else None
        ),
        "verifier_probs": _serialize(ver_probs),
        "verifier_answer": (
            ver.independent_answer.value if ver.independent_answer is not None else None
        ),
        "verifier_verdict": ver.verdict,
        "evidence_scores": _serialize(ev_scores),
        "tool_scores": _serialize(tool_scores),
        "trigger_flags": {
            "negation_question": has_negation_cue(question.question_text),
            "weak_retrieval_evidence": max_rerank < weak_rerank_threshold,
            "parse_or_tool_error": bool(state.parse_error_count > 0 or has_tool_error),
            "tool_evidence_contradiction": tool_contradiction,
        },
        "valid_labels": sorted(opt.label.value for opt in question.options),
    }
