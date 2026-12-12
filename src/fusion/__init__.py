"""Confidence calibration and multi-signal decision fusion (M5-T02, M5-T03)."""

from __future__ import annotations

from src.fusion.calibration import (
    LogprobCalibrator,
    apply_temperature_scaling,
    compute_ece,
    compute_nll,
    compute_probability_margin,
    conservative_fallback_probs,
    extract_option_logits,
    fit_temperature_on_dev,
    has_negation_cue,
    should_trigger_verification,
)
from src.fusion.decision_fusion import (
    DecisionFusionBreakdown,
    DecisionFusionConfig,
    DecisionFusionEngine,
    compute_evidence_support,
    compute_tool_consistency,
)

__all__ = [
    "DecisionFusionBreakdown",
    "DecisionFusionConfig",
    "DecisionFusionEngine",
    "LogprobCalibrator",
    "apply_temperature_scaling",
    "compute_ece",
    "compute_evidence_support",
    "compute_nll",
    "compute_probability_margin",
    "compute_tool_consistency",
    "conservative_fallback_probs",
    "extract_option_logits",
    "fit_temperature_on_dev",
    "has_negation_cue",
    "should_trigger_verification",
]
