"""Token-Logprob Confidence Extraction, Temperature Calibration & Selective Trigger.

Implements ``M5-T02`` (``docs/TECHNICAL_DESIGN_DOCUMENT.md §10.1`` and ``ADR-008``):
- Extracts option logits strictly from inference-server ``token_logprobs`` (NEVER from
  LLM self-reported percentage strings).
- Applies numerically stable Temperature Scaling ``P(a) = softmax(logits / T)`` and fits
  ``T in [0.2, 5.0]`` minimizing NLL strictly on ``dev_tuning.jsonl`` (blocking any path
  referencing ``val_holdout`` per ``CON-DOC-01``).
- Provides conservative ``0.70 / 0.10 / 0.10 / 0.10`` fallback when logprobs are unavailable.
- Evaluates the 4 objective Selective Verification Trigger conditions (``ADR-008``) under
  the hard ``remaining_time_s >= 20.0`` latency guard.
- Contributes 0 additional neural parameters.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from src.agents.llm_client import LLMResponse
from src.config.loader import AppConfig, VerifierConfig
from src.contracts.models import AgentState, AnswerLabel, QuestionInput
from src.validation.output_validator import iter_response_json_fields

if TYPE_CHECKING:
    pass

ALL_ANSWER_LABELS: tuple[AnswerLabel, ...] = (
    AnswerLabel.A,
    AnswerLabel.B,
    AnswerLabel.C,
    AnswerLabel.D,
)

DEFAULT_TEMPERATURE = 1.0
DEFAULT_T_MIN = 0.2
DEFAULT_T_MAX = 5.0
MISSING_LOGIT_FLOOR_GAP = 5.0

_FORBIDDEN_HOLDOUT_MARKERS: tuple[str, ...] = (
    "val_holdout",
    "validation_100",
    "holdout",
    "val.jsonl",
    "private_test",
    "test_set",
)

_ANSWER_KEY_RE = re.compile(
    r"(?:independent_)?answers?\b",
    flags=re.IGNORECASE,
)
_ANSWER_FIELDS = {"answer", "answers", "independent_answer", "independent_answers"}
_JSON_LABEL_RE = re.compile(r'"\s*([A-Za-z])\s*"')

_NEGATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?<![0-9A-Za-zÀ-ỹ_])"
        r"(?:không\s+(?:đúng|phải|thuộc|hợp\s+lệ|chính\s+xác|được|có|hỗ\s+trợ)"
        r"|ngoại\s+trừ|khong\s+phai|khong\s+dung|ngoai\s+tru"
        r"|phát\s+biểu\s+nào\s+(?:sau\s+đây\s+)?sai"
        r"|nhận\s+định\s+nào\s+(?:sau\s+đây\s+)?sai"
        r"|câu\s+nào\s+(?:sau\s+đây\s+)?sai"
        r"|là\s+sai|sai\s+lệch\s+nào)"
        r"(?![0-9A-Za-zÀ-ỹ_])",
        flags=re.IGNORECASE,
    ),
    re.compile(r"(?<![0-9A-Za-zÀ-ỹ_])(?:KHÔNG|NGOẠI\s+TRỪ|SAI)(?![0-9A-Za-zÀ-ỹ_])"),
    re.compile(
        r"\b(?:NOT|EXCEPT|INCORRECT|FALSE)\b",
    ),
    re.compile(
        r"\b(?:which\s+(?:one|statement|of\s+the\s+following)\s+is\s+(?:not|false|incorrect)"
        r"|all\s+of\s+the\s+following\s+except)\b",
        flags=re.IGNORECASE,
    ),
)

_TOKEN_STRIP_CHARS = " \t\r\n\"'`:;,.)]}[{"


def assert_not_val_holdout_path(path: str | Path | None) -> None:
    """Block temperature fitting on holdout/private test splits (CON-DOC-01)."""
    if path is None:
        return
    normalized = str(path).replace("\\", "/").lower()
    for marker in _FORBIDDEN_HOLDOUT_MARKERS:
        if marker in normalized:
            raise ValueError(
                f"CON-DOC-01 VIOLATION: fit_temperature_on_dev refuses holdout/test path "
                f"{str(path)!r} (matched forbidden marker {marker!r}). Fit strictly on "
                "dev_tuning.jsonl."
            )


def has_negation_cue(text: str) -> bool:
    """Return True if ``text`` contains Vietnamese or English negation cues (ADR-008)."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _NEGATION_PATTERNS)


def _normalize_option_token(
    raw_token: str,
    allowed_map: Mapping[str, AnswerLabel],
    context: tuple[str, str] = ("", ""),
) -> AnswerLabel | None:
    """Normalize single-letter option tokens like ``' A'``, ``'"B"'``, ``'C,'`` safely."""
    prefix, suffix = context
    isolated = raw_token.removeprefix(prefix).removesuffix(suffix)
    stripped = isolated.strip(_TOKEN_STRIP_CHARS).upper()
    if len(stripped) == 1 and stripped in allowed_map:
        return allowed_map[stripped]
    return None


def _json_label_positions(
    raw_text: str,
    allowed_map: Mapping[str, AnswerLabel],
) -> dict[int, AnswerLabel] | None:
    fields = iter_response_json_fields(raw_text)
    if fields is None:
        return None

    positions: dict[int, AnswerLabel] = {}
    for key, value, start, end in fields:
        if key not in _ANSWER_FIELDS:
            continue
        if not isinstance(value, (str, list)):
            continue
        for match in _JSON_LABEL_RE.finditer(raw_text, start, end):
            label = allowed_map.get(match.group(1).upper())
            if label is not None:
                positions[match.start(1)] = label
    return positions


def extract_option_logits(
    llm_resp: LLMResponse,
    *,
    valid_labels: Sequence[AnswerLabel] | None = None,
    preferred_answer: AnswerLabel | None = None,
) -> dict[AnswerLabel, float] | None:
    """Extract raw log-probabilities for valid option labels strictly from ``token_logprobs``.

    Handles spacing/quote variants (``" A"``, ``'"A"'``) and JSON key context
    (``"answer"`` / ``"independent_answer"``). Returns ``None`` if no valid option
    logprob signal exists (never inspects self-reported confidence text).
    """
    if not llm_resp.token_logprobs:
        return None

    labels = sorted(
        set(valid_labels) if valid_labels else ALL_ANSWER_LABELS,
        key=lambda lbl: lbl.value,
    )
    allowed_map = {lbl.value: lbl for lbl in labels}

    best_score: tuple[int, int, int] = (-1, -1, -1)
    best_logits: dict[AnswerLabel, float] | None = None

    tokens = [str(entry.get("token", "")) for entry in llm_resp.token_logprobs]
    json_positions = _json_label_positions("".join(tokens), allowed_map)
    offset = 0
    for idx, (entry, token_str) in enumerate(zip(llm_resp.token_logprobs, tokens, strict=True)):
        context = ("", "")
        if json_positions is not None:
            end = offset + len(token_str)
            options_in_token = [
                (position - offset, label)
                for position, label in json_positions.items()
                if offset <= position < end
            ]
            offset = end
            if not options_in_token:
                continue
            label_offset, token_label = min(
                options_in_token, key=lambda item: (item[1] != preferred_answer, item[0])
            )
            context = (token_str[:label_offset], token_str[label_offset + 1 :])
            after_answer_key = True
        else:
            token_label = _normalize_option_token(token_str, allowed_map)
            preceding_window = "".join(tokens[max(0, idx - 8) : idx])
            after_answer_key = bool(_ANSWER_KEY_RE.search(preceding_window))
        token_lp = entry.get("logprob")

        raw_top = entry.get("top_logprobs")
        matched: dict[AnswerLabel, float] = {}
        non_option_lps: list[float] = []

        if isinstance(raw_top, Mapping):
            for cand_tok, cand_lp in raw_top.items():
                try:
                    lp_val = float(cand_lp)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(lp_val):
                    continue
                lbl = _normalize_option_token(str(cand_tok), allowed_map, context)
                if lbl is not None:
                    if lbl not in matched or lp_val > matched[lbl]:
                        matched[lbl] = lp_val
                else:
                    non_option_lps.append(lp_val)

        if token_label is not None and token_lp is not None:
            try:
                tok_val = float(token_lp)
            except (TypeError, ValueError):
                tok_val = float("nan")
            if math.isfinite(tok_val):
                if token_label not in matched or tok_val > matched[token_label]:
                    matched[token_label] = tok_val

        # Require either >=2 distinct option labels in top_logprobs, or a direct option
        # token emitted right after an answer/independent_answer JSON key.
        if not matched or (len(matched) < 2 and not (after_answer_key and token_label is not None)):
            continue

        matches_preferred = int(
            preferred_answer is not None and token_label == preferred_answer
        )
        priority_score = (
            int(after_answer_key),
            matches_preferred,
            len(matched) * 100 - idx,
        )
        if priority_score > best_score:
            min_matched = min(matched.values())
            floor_candidates = [min_matched - MISSING_LOGIT_FLOOR_GAP]
            if non_option_lps:
                floor_candidates.append(min(non_option_lps) - 1.0)
            floor_lp = min(floor_candidates)
            best_logits = {lbl: matched.get(lbl, floor_lp) for lbl in labels}
            best_score = priority_score

    return best_logits


def apply_temperature_scaling(
    logits: Mapping[AnswerLabel, float],
    temperature: float = DEFAULT_TEMPERATURE,
) -> dict[AnswerLabel, float]:
    """Compute numerically stable temperature-scaled softmax probabilities summing to 1.0."""
    if not logits:
        raise ValueError("logits mapping must not be empty")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0.0, got {temperature!r}")

    ordered_labels = sorted(logits.keys(), key=lambda lbl: lbl.value)
    scaled: dict[AnswerLabel, float] = {}
    for lbl in ordered_labels:
        val = float(logits[lbl])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite logit {val!r} for label {lbl.value!r}")
        scaled[lbl] = val / float(temperature)

    max_scaled = max(scaled.values())
    exps = {lbl: math.exp(scaled[lbl] - max_scaled) for lbl in ordered_labels}
    denom = sum(exps.values())
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(ordered_labels)
        return {lbl: uniform for lbl in ordered_labels}
    return {lbl: exps[lbl] / denom for lbl in ordered_labels}


def conservative_fallback_probs(
    choice: AnswerLabel,
    *,
    valid_labels: Sequence[AnswerLabel] | None = None,
) -> dict[AnswerLabel, float]:
    """Return conservative ``0.70 / 0.10 / 0.10 / 0.10`` distribution when logprobs are absent."""
    labels = sorted(
        set(valid_labels) if valid_labels else ALL_ANSWER_LABELS,
        key=lambda lbl: lbl.value,
    )
    if choice not in labels:
        raise ValueError(f"choice {choice.value!r} not in valid_labels {[x.value for x in labels]}")
    if len(labels) == 1:
        return {choice: 1.0}
    other_mass = 0.30 / (len(labels) - 1)
    return {lbl: (0.70 if lbl == choice else other_mass) for lbl in labels}


def compute_nll(
    probs_list: Sequence[Mapping[AnswerLabel, float]],
    labels: Sequence[AnswerLabel],
) -> float:
    """Compute mean Negative Log-Likelihood across calibrated probability distributions."""
    if len(probs_list) != len(labels) or not labels:
        raise ValueError("probs_list and labels must be non-empty and have identical length")
    eps = 1e-12
    total = 0.0
    for probs, gold in zip(probs_list, labels, strict=True):
        p_gold = max(float(probs.get(gold, 0.0)), eps)
        total += -math.log(p_gold)
    return total / len(labels)


def compute_ece(
    probs_list: Sequence[Mapping[AnswerLabel, float]],
    labels: Sequence[AnswerLabel],
    *,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) using ``n_bins`` equal-width confidence bins."""
    if len(probs_list) != len(labels) or not labels:
        raise ValueError("probs_list and labels must be non-empty and have identical length")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    bin_confs: list[list[float]] = [[] for _ in range(n_bins)]
    bin_accs: list[list[float]] = [[] for _ in range(n_bins)]

    for probs, gold in zip(probs_list, labels, strict=True):
        if not probs:
            continue
        best_lbl, best_conf = max(
            probs.items(),
            key=lambda kv: (float(kv[1]), -ord(kv[0].value)),
        )
        conf = min(1.0, max(0.0, float(best_conf)))
        acc = 1.0 if best_lbl == gold else 0.0
        bin_idx = min(n_bins - 1, int(conf * n_bins))
        bin_confs[bin_idx].append(conf)
        bin_accs[bin_idx].append(acc)

    n_total = len(labels)
    ece = 0.0
    for confs, accs in zip(bin_confs, bin_accs, strict=True):
        if not confs:
            continue
        avg_conf = sum(confs) / len(confs)
        avg_acc = sum(accs) / len(accs)
        ece += (len(confs) / n_total) * abs(avg_acc - avg_conf)
    return float(ece)


def fit_temperature_on_dev(
    logits_list: Sequence[Mapping[AnswerLabel, float]],
    labels: Sequence[AnswerLabel],
    *,
    dataset_path: str | Path | None = None,
    t_min: float = DEFAULT_T_MIN,
    t_max: float = DEFAULT_T_MAX,
    n_bins: int = 10,
) -> tuple[float, float]:
    """Fit scalar temperature ``T in [t_min, t_max]`` minimizing NLL strictly on dev data.

    Returns ``(best_T, ece_after)``. Raises ``ValueError`` if ``dataset_path`` points to any
    holdout or private test split (``CON-DOC-01``).
    """
    assert_not_val_holdout_path(dataset_path)
    if len(logits_list) != len(labels) or not labels:
        raise ValueError("logits_list and labels must be non-empty and have identical length")
    if not (0.0 < t_min < t_max):
        raise ValueError(f"Expected 0 < t_min < t_max, got t_min={t_min}, t_max={t_max}")

    def _objective(temp: float) -> float:
        probs = [apply_temperature_scaling(lg, temperature=temp) for lg in logits_list]
        return compute_nll(probs, labels)

    best_t: float
    try:
        from scipy.optimize import minimize_scalar

        opt = minimize_scalar(_objective, bounds=(t_min, t_max), method="bounded")
        best_t = float(opt.x)
    except Exception:  # noqa: BLE001
        # Deterministic two-stage coarse-to-fine grid search fallback (no external deps)
        steps = 240
        coarse = [t_min + (t_max - t_min) * (i / steps) for i in range(steps + 1)]
        best_t = min(coarse, key=_objective)
        lo = max(t_min, best_t - (t_max - t_min) / steps)
        hi = min(t_max, best_t + (t_max - t_min) / steps)
        fine = [lo + (hi - lo) * (i / 100) for i in range(101)]
        best_t = min(fine, key=_objective)

    best_t = min(t_max, max(t_min, best_t))
    calibrated_probs = [apply_temperature_scaling(lg, temperature=best_t) for lg in logits_list]
    ece_after = compute_ece(calibrated_probs, labels, n_bins=n_bins)
    return round(best_t, 6), round(ece_after, 6)


def compute_probability_margin(probs: Mapping[AnswerLabel, float]) -> float:
    """Compute top-1 minus top-2 probability margin ``m = P(a_(1)) - P(a_(2))``."""
    if not probs:
        return 0.0
    ordered = sorted((float(v) for v in probs.values()), reverse=True)
    if len(ordered) == 1:
        return min(1.0, max(0.0, ordered[0]))
    return max(0.0, ordered[0] - ordered[1])


def should_trigger_verification(
    question: QuestionInput,
    state: AgentState,
    cfg: VerifierConfig | AppConfig,
    *,
    remaining_time_s: float | None = None,
    tool_contradiction: bool = False,
) -> tuple[bool, str]:
    """Evaluate the 4 objective Selective Verification Trigger rules (ADR-008 / TDD §10.1).

    Trigger requires ``remaining_time_s >= cfg.min_remaining_time_s`` (default ``20.0s``)
    AND at least one of:
      1. Temperature-scaled logprob margin ``m < cfg.margin_threshold`` (default ``0.25``)
      2. Negation cue in question text (``KHÔNG``/``NGOẠI TRỪ``/``SAI``/``NOT``/``EXCEPT``)
         or detected tool/evidence contradiction
      3. Weak initial retrieval evidence (``max_rerank_score < cfg.weak_rerank_threshold``,
         default ``0.55``)
      4. ``parse_error_count > 0`` or any tool failure/timeout/blocked event in ``tool_history``
    """
    ver_cfg = cfg.verifier if isinstance(cfg, AppConfig) else cfg
    effective_remaining = (
        float(remaining_time_s)
        if remaining_time_s is not None
        else max(0.0, float(state.time_budget_seconds) - float(state.elapsed_seconds))
    )
    if effective_remaining < ver_cfg.min_remaining_time_s:
        return False, "insufficient_time_budget"

    reasons: list[str] = []

    if state.main_option_probs:
        margin = compute_probability_margin(state.main_option_probs)
        if margin < ver_cfg.margin_threshold:
            reasons.append("low_logprob_margin")

    if has_negation_cue(question.question_text):
        reasons.append("negation_question")
    if tool_contradiction:
        reasons.append("tool_evidence_contradiction")

    max_rerank = max((float(ev.rerank_score) for ev in state.evidences), default=0.0)
    if max_rerank < ver_cfg.weak_rerank_threshold:
        reasons.append("weak_retrieval_evidence")

    has_tool_error = any(
        res.status in {"error", "timeout", "blocked"} for _, res in state.tool_history
    )
    if state.parse_error_count > 0 or has_tool_error:
        reasons.append("parse_or_tool_error")

    if reasons:
        return True, ",".join(reasons)
    return False, "high_confidence_no_trigger"


class LogprobCalibrator:
    """Stateful helper calibrating option probabilities strictly from token logprobs."""

    def __init__(self, *, temperature: float = DEFAULT_TEMPERATURE) -> None:
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0.0, got {temperature!r}")
        self.temperature = float(temperature)
        self.last_ece: float | None = None

    def fit_on_dev(
        self,
        logits_list: Sequence[Mapping[AnswerLabel, float]],
        labels: Sequence[AnswerLabel],
        *,
        dataset_path: str | Path | None = None,
        t_min: float = DEFAULT_T_MIN,
        t_max: float = DEFAULT_T_MAX,
        n_bins: int = 10,
    ) -> tuple[float, float]:
        """Fit and store temperature ``T`` strictly on dev data, returning ``(T, ECE)``."""
        best_t, ece = fit_temperature_on_dev(
            logits_list,
            labels,
            dataset_path=dataset_path,
            t_min=t_min,
            t_max=t_max,
            n_bins=n_bins,
        )
        self.temperature = best_t
        self.last_ece = ece
        return best_t, ece

    def calibrate_response(
        self,
        llm_resp: LLMResponse,
        *,
        fallback_choice: AnswerLabel,
        valid_labels: Sequence[AnswerLabel] | None = None,
    ) -> tuple[dict[AnswerLabel, float], bool]:
        """Return ``(probs, used_logprobs)`` from ``token_logprobs`` or conservative fallback."""
        logits = extract_option_logits(
            llm_resp,
            valid_labels=valid_labels,
            preferred_answer=fallback_choice,
        )
        if logits is not None:
            return apply_temperature_scaling(logits, temperature=self.temperature), True
        return (
            conservative_fallback_probs(fallback_choice, valid_labels=valid_labels),
            False,
        )
