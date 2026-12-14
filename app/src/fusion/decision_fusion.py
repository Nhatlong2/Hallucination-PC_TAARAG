"""Evidence- & Tool-Weighted Decision Fusion Engine S(a) (M5-T03, TDD §10.2, ADR-008).

Implements the normalized 4-signal decision fusion formula:

    S(a) = alpha * P_main(a) + beta * P_verifier(a) + gamma * E(a) + delta * T(a)

with structural safety invariants:
- ``alpha + beta + gamma + delta == 1.0``
- ``alpha >= 0.45``, ``beta <= 0.25``, and strictly ``alpha > beta`` (preventing a
  smaller Verifier from overriding a confident Main Agent without tool/evidence support).
- Clean weight renormalization whenever Verifier is disabled/SKIPPED/ERROR
  (``beta_eff = 0``), retrieved evidence is empty/flat (``gamma_eff = 0``), or no
  deterministic tool result matches any option (``delta_eff = 0``).
- Contributes 0 additional neural parameters.
"""

from __future__ import annotations

import ast
import ipaddress
import logging
import math
import operator
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal, DecimalException
from typing import Any
from unicodedata import normalize

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config.loader import VerifierConfig
from src.contracts.models import (
    AnswerLabel,
    Evidence,
    QuestionInput,
    QuestionType,
    ToolCall,
    ToolResult,
    VerificationResult,
    canonicalize_answer_labels,
)
from src.contracts.question_cues import (
    asks_for_destuffing,
    has_option_negation_question_cue as _has_option_negation_question_cue,
)
from src.fusion.calibration import has_negation_cue
from src.orchestrator.serial_calculation import build_serial_time_plan
from src.retrieval.reranker import CrossEncoderScorer
from src.tools.base import ToolExecutionError
from src.tools.hms_formulas import units as hms_units
from src.tools.industrial import (
    _BINARY_LEGACY_BYTE_SCALES,
    _UNIT_TABLE,
    gf2_polynomial_remainder,
    normalize_binary_string,
    resolve_crc_generator,
)
from src.tools.schemas import BusPhyCalculatorInput, ErrorControlCalculatorInput

logger = logging.getLogger(__name__)

DEFAULT_ALPHA = 0.50
DEFAULT_BETA = 0.20
DEFAULT_GAMMA = 0.15
DEFAULT_DELTA = 0.15
DEFAULT_EVIDENCE_FLAT_EPSILON = 1e-4
DEFAULT_EVIDENCE_SOFTMAX_TEMP = 0.25
DEFAULT_NUMERIC_REL_TOL = 1e-3
_NUMERIC_ALIGNMENT_MARGIN = 5
_NUMERIC_ALIGNMENT_TOOLS = frozenset(
    {
        "safe_calculator",
        "unit_converter",
        "electrical_calculator",
    }
)

_NON_COMPUTATIONAL_TOOLS: frozenset[str] = frozenset(
    {
        "search_knowledge",
        "search_by_option",
        "search_error_code",
        "get_document_context",
        "submit_answer",
        "verify_answer",
    }
)

_TECH_TOKEN_RE = re.compile(
    r"(?:0x[0-9a-fA-F]+|0b[01]+|(?:\d{1,3}\.){3}\d{1,3}(?:/\d{1,2})?"
    r"|[A-Za-z0-9À-ỹ]+(?:[-./:_][A-Za-z0-9À-ỹ]+)*)",
    flags=re.UNICODE,
)

_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?:/\d{1,2})?\b")
_REFERENCE_RE = re.compile(
    r"\b(?:tr\.?|trang|bảng|hình|mục|phương\s+án)\s*\d+(?:\.\d+)*\b"
    r"(?:\s*[-–—]\s*\d+(?:\.\d+)*\b)?",
    re.IGNORECASE,
)
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b", flags=re.IGNORECASE)
_GROUPED_INTEGER = r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+"
_SCALAR_LITERAL = (
    rf"[+−-]?(?:{_GROUPED_INTEGER}(?:[.,]\d+)?|\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?"
    r"|\d+(?:[.,]\d+)?)(?:[eE][+−-]?\d+)?"
)
_EN_THOUSANDS_RE = re.compile(r"^[+-]?[1-9]\d{0,2}(?:,\d{3})+$")
_RTU_CRC_PAIR_RE = re.compile(r"\b([0-9A-Fa-f]{2}\s+[0-9A-Fa-f]{2})\b")
_PHYSICAL_UNIT = (
    r"(?:[mk]?V(?:A)?|[mμ]?A|[mkM]?W|[kM]?Ω|ohm|[kMG]?Hz|dBm?|var"
    r"|[mμn]?s|min|h|rpm|[kMG]?(?:bit/s|bps)|(?:[kMG]|[KM]i)?B/s|baud"
    r"|m?bar|[kM]?Pa|psi|°[CF]|K|%|[mck]?m(?:/s)?|kg|g|N|J|L|m3)"
)
_QUANTITY_LITERAL = r"(?<![\w.])[+−-]?(?:\d+(?:[.,]\d+)*|[.,]\d+)(?:[eE][+−-]?\d+)?"
_OPTION_PHYSICAL_UNIT_RE = re.compile(
    rf"{_QUANTITY_LITERAL}\s*[)\]]?\s*[(\[]?\s*{_PHYSICAL_UNIT}(?!\w)"
    rf"|(?:\(\s*{_PHYSICAL_UNIT}\s*\)|(?<!\w){_PHYSICAL_UNIT}\s*[:=])\s*"
    rf"{_QUANTITY_LITERAL}(?![\w.])",
    re.IGNORECASE,
)
_SIGNED_BASE_CUES = ("có dấu", "bù 2", "bù hai", "two's complement", "signed", "số âm")
_UNIT_SCALAR = rf"[+−-]?(?:(?:{_GROUPED_INTEGER}|\d+)(?:[.,]\d+)?|[.,]\d+)(?:[eE][+−-]?\d+)?"
_UNIT_PATTERN = "|".join(re.escape(unit) for unit in sorted(_UNIT_TABLE, key=len, reverse=True))
_MEASUREMENT_SUFFIX = rf"(?:{_UNIT_PATTERN}|{_PHYSICAL_UNIT})(?![\w/]|\.\w)"
_MEASUREMENT_AFTER_RE = re.compile(rf"[^\S\r\n]*{_MEASUREMENT_SUFFIX}")
_REQUESTED_DURATION_UNIT_RE = re.compile(
    r"\b(?:theo|đơn vị|bao nhiêu|mấy|tính bằng)\s+(ms|s|[µμun]s)\b"
)
_SCALAR_LEFT_BOUNDARY = r"(?<![0-9A-Za-z_.])"
_SCALAR_RIGHT_BOUNDARY = rf"(?:(?![0-9A-Za-z_]|\.[0-9A-Za-z_.])|(?={_MEASUREMENT_SUFFIX}))"
_SCALAR_NUM_RE = re.compile(rf"{_SCALAR_LEFT_BOUNDARY}({_SCALAR_LITERAL}){_SCALAR_RIGHT_BOUNDARY}")
_UNIT_QUANTITY_RE = re.compile(
    rf"(?<![\w.,+−-])(?P<value>{_UNIT_SCALAR})\s*(?P<unit>{_UNIT_PATTERN})"
    r"(?![\w/]|\.\w)"
)
_UNEQUAL_QUANTITY_RE = re.compile(
    r"\b(?:không\s+(?:bằng|tương\s+đương)|not\s+(?:equal|equivalent))\b|≠", re.IGNORECASE
)
_NON_EQUIVALENCE_RE = re.compile(
    r"\b(?:(?:lớn|nhỏ|cao|thấp|nhiều|ít)\s+hơn|ít\s+nhất|không\s+quá|"
    r"(?:greater|less|higher|lower)\s+than|at\s+(?:least|most)|"
    r"gấp\s+(?:đôi|ba|bốn|\d+)|một\s+nửa|nhân\s+với|chia\s+cho|tổng\s+của|hiệu\s+của|"
    r"twice|half\s+of|multiplied\s+by|divided\s+by)\b|[<>≤≥]",
    re.IGNORECASE,
)

_DECIMAL_PREFIX_FACTOR = r"(?:1000|10\s*\^\s*[369])\b"
_BINARY_PREFIX_FACTOR = r"(?:1024|2\s*\^\s*(?:10|20|30))\b"
_DECIMAL_PREFIX_RE = re.compile(
    r"\b(?:(?:bội số|tiền tố|hệ)\s+thập phân|chuẩn\s+si|(?:decimal|si)\s+prefix(?:es)?)\b",
    re.IGNORECASE,
)
_BINARY_PREFIX_RE = re.compile(
    r"\b(?:(?:bội số|tiền tố|hệ)\s+nhị phân|binary\s+prefix(?:es)?|binary_legacy)\b",
    re.IGNORECASE,
)
_PREFIX_EQUATION_RE = re.compile(
    r"\b(?:1\s*)?(?P<prefix>[kmg](?:i)?)(?:b(?:it|yte)?)?(?:/s)?\s*"
    rf"(?:=|bằng|là)\s*(?P<factor>{_DECIMAL_PREFIX_FACTOR}|{_BINARY_PREFIX_FACTOR})",
    re.IGNORECASE,
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "và",
        "của",
        "là",
        "các",
        "trong",
        "cho",
        "với",
        "một",
        "được",
        "theo",
        "khi",
        "từ",
        "đến",
        "trên",
        "dưới",
        "về",
        "có",
        "không",
        "này",
        "đó",
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
    }
)

_AFFIRMATIVE_RE = re.compile(
    r"(?<![0-9A-Za-zÀ-ỹ_])(?:cùng\s+(?:mạng|subnet)|có|đúng|true|yes|same\s+subnet|hợp\s+lệ|valid)"
    r"(?![0-9A-Za-zÀ-ỹ_])",
    flags=re.IGNORECASE,
)
_NEGATIVE_OPT_RE = re.compile(
    r"(?<![0-9A-Za-zÀ-ỹ_])(?:khác\s+(?:mạng|subnet)|không\s+(?:cùng|hợp\s+lệ)|không|sai|false|no|"
    r"different\s+subnet|invalid)(?![0-9A-Za-zÀ-ỹ_])",
    flags=re.IGNORECASE,
)


class DecisionFusionConfig(BaseModel):
    """Pydantic v2 validated weights for ``S(a)`` enforcing TDD §10.2 & ADR-008."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alpha: float = Field(default=DEFAULT_ALPHA, ge=0.45, le=1.0)
    beta: float = Field(default=DEFAULT_BETA, ge=0.0, le=0.25)
    gamma: float = Field(default=DEFAULT_GAMMA, ge=0.0, le=1.0)
    delta: float = Field(default=DEFAULT_DELTA, ge=0.0, le=1.0)
    evidence_flat_epsilon: float = Field(default=DEFAULT_EVIDENCE_FLAT_EPSILON, ge=0.0, le=0.5)
    evidence_softmax_temp: float = Field(default=DEFAULT_EVIDENCE_SOFTMAX_TEMP, gt=0.0, le=5.0)
    numeric_rel_tol: float = Field(default=DEFAULT_NUMERIC_REL_TOL, gt=0.0, le=0.1)

    @model_validator(mode="after")
    def validate_structural_invariants(self) -> DecisionFusionConfig:
        total = self.alpha + self.beta + self.gamma + self.delta
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"DecisionFusionConfig weights must sum to 1.0, got {total:.6f} "
                f"(alpha={self.alpha}, beta={self.beta}, gamma={self.gamma}, delta={self.delta})"
            )
        if self.alpha < 0.45:
            raise ValueError(f"alpha ({self.alpha}) must be >= 0.45 (TDD §10.2)")
        if self.beta > 0.25:
            raise ValueError(f"beta ({self.beta}) must be <= 0.25 (TDD §10.2)")
        if self.alpha <= self.beta:
            raise ValueError(
                f"Structural invariant violated: alpha ({self.alpha}) must be strictly "
                f"greater than beta ({self.beta}) (ADR-008 / RSK-006)"
            )
        return self

    @classmethod
    def from_verifier_config(cls, ver_cfg: VerifierConfig) -> DecisionFusionConfig:
        """Build ``DecisionFusionConfig`` directly from ``AppConfig.verifier``."""
        fw = ver_cfg.fusion_weights
        return cls(
            alpha=fw.alpha,
            beta=fw.beta,
            gamma=fw.gamma,
            delta=fw.delta,
        )


@dataclass(frozen=True)
class DecisionFusionBreakdown:
    """Detailed audit breakdown for a single ``DecisionFusionEngine`` evaluation."""

    fusion_scores: dict[AnswerLabel, float]
    effective_weights: dict[str, float]
    main_probs: dict[AnswerLabel, float]
    verifier_probs: dict[AnswerLabel, float] | None
    evidence_scores: dict[AnswerLabel, float] | None
    tool_scores: dict[AnswerLabel, float] | None


def _stable_softmax(
    raw_scores: Mapping[AnswerLabel, float],
    *,
    temperature: float = 1.0,
) -> dict[AnswerLabel, float]:
    ordered = sorted(raw_scores.keys(), key=lambda lbl: lbl.value)
    if not ordered:
        return {}
    temp = max(float(temperature), 1e-6)
    scaled = {lbl: float(raw_scores[lbl]) / temp for lbl in ordered}
    max_val = max(scaled.values())
    exps = {lbl: math.exp(scaled[lbl] - max_val) for lbl in ordered}
    denom = sum(exps.values())
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(ordered)
        return {lbl: uniform for lbl in ordered}
    return {lbl: exps[lbl] / denom for lbl in ordered}


def _normalize_distribution(
    probs: Mapping[AnswerLabel, float] | None,
    valid_labels: Sequence[AnswerLabel],
) -> dict[AnswerLabel, float] | None:
    if not probs or not valid_labels:
        return None
    cleaned: dict[AnswerLabel, float] = {}
    for lbl in valid_labels:
        raw_val = probs.get(lbl)
        if raw_val is None:
            raw_val = probs.get(lbl.value)  # type: ignore[arg-type]
        if raw_val is None:
            cleaned[lbl] = 0.0
            continue
        val = float(raw_val)
        if not math.isfinite(val) or val < 0.0:
            return None
        cleaned[lbl] = val
    total = sum(cleaned.values())
    if total <= 0.0 or not math.isfinite(total):
        return None
    return {lbl: cleaned[lbl] / total for lbl in valid_labels}


def _tokenize_technical_terms(text: str) -> list[str]:
    terms: list[str] = []
    for match in _TECH_TOKEN_RE.findall(text):
        tok = match.strip().lower()
        if len(tok) <= 1 and not tok.isdigit():
            continue
        if tok in _STOPWORDS:
            continue
        terms.append(tok)
    return terms


def _boundary_phrase_in_text(target: str, haystack: str) -> bool:
    cleaned = target.strip()
    if not cleaned:
        return False
    escaped = re.escape(cleaned)
    pattern = (
        rf"(?<![0-9A-Za-zÀ-ỹ_.]){escaped}"
        rf"(?![0-9A-Za-zÀ-ỹ_]|(?:\.[0-9A-Za-zÀ-ỹ_]))"
    )
    return bool(re.search(pattern, haystack, flags=re.IGNORECASE))


def _normalize_scalar_literal(raw: str, *, measured: bool = False) -> str:
    raw = "".join(raw.split()).replace("−", "-")
    # In a measurement a single comma denotes a VN decimal, even at precision 3.
    # Preserve English grouping for bare integers, multiple commas and mixed ",.".
    if raw.count(",") == 1 and "." not in raw and (measured or not _EN_THOUSANDS_RE.match(raw)):
        return raw.replace(",", ".")
    return raw.replace(",", "")


def _normalized_scalar_match(match: re.Match[str]) -> str:
    measured = _MEASUREMENT_AFTER_RE.match(match.string, match.end()) is not None
    return _normalize_scalar_literal(match.group(), measured=measured)


def _extract_scalar_numbers(text: str, *, compatible_unit: str | None = None) -> list[float]:
    """Extract numeric scalars (EN `.` or VN `,` decimals) while masking IPv4/hex literals."""
    masked = _REFERENCE_RE.sub(" ", normalize("NFC", text))
    masked = _IPV4_RE.sub(" ", masked)
    masked = _HEX_RE.sub(" ", masked)
    if compatible_unit is not None:
        masked = _UNIT_QUANTITY_RE.sub(
            lambda m: m[0] if _UNIT_TABLE[m["unit"]] == _UNIT_TABLE[compatible_unit] else " ",
            masked,
        )
    values: list[float] = []
    for match in _SCALAR_NUM_RE.finditer(masked):
        try:
            val = float(_normalized_scalar_match(match))
        except ValueError:
            continue
        if math.isfinite(val):
            values.append(val)
    return values


def _option_has_physical_unit(option_text: str) -> bool:
    """Recognize a measurement attached to a number, leaving base/count labels alone."""
    return bool(_OPTION_PHYSICAL_UNIT_RE.search(normalize("NFKC", option_text)))


def _numbers_match(expected: float, candidate: float, *, rel_tol: float) -> bool:
    if not (math.isfinite(expected) and math.isfinite(candidate)):
        return False
    if expected == 0.0:
        return abs(candidate) <= rel_tol
    return abs(candidate - expected) / max(abs(expected), 1e-12) <= rel_tol


def _unit_quantity(match: re.Match[str]) -> tuple[float, str]:
    value = float(_normalize_scalar_literal(match["value"], measured=True))
    return value, match["unit"]


def _parse_unit_option(text: str) -> tuple[float, str] | None:
    match = _UNIT_QUANTITY_RE.fullmatch(text.strip())
    if match is None:
        return None
    value, unit = _unit_quantity(match)
    return (value, unit) if math.isfinite(value) else None


def _finite_number(value: Any) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def _conversion_primary(data: Mapping[str, Any]) -> dict[str, float]:
    unit, value = data.get("to_unit"), _finite_number(data.get("converted_value"))
    if isinstance(unit, str) and unit in _UNIT_TABLE and value is not None:
        return {unit: value}
    return {}


def _unit_conversions(
    data: Mapping[str, Any],
    *,
    from_unit: str | None = None,
    include_primary: bool = False,
) -> dict[str, float] | None:
    """Read validated case-sensitive pairs. Conflicting primary and batch outputs are unusable."""
    conversions: dict[str, float] = {}
    raw_conversions = data.get("conversions")
    if isinstance(raw_conversions, Mapping):
        for unit, raw_value in raw_conversions.items():
            value = _finite_number(raw_value)
            if isinstance(unit, str) and unit in _UNIT_TABLE and value is not None:
                conversions[unit] = value
    if include_primary or not conversions:
        for unit, value in _conversion_primary(data).items():
            if unit in conversions and conversions[unit] != value:
                return None
            conversions[unit] = value
    if from_unit is not None:
        source = _UNIT_TABLE.get(from_unit.strip())
        if source is None:
            return {}
        dimension = source[0]
        conversions = {
            unit: value for unit, value in conversions.items() if _UNIT_TABLE[unit][0] == dimension
        }
    return conversions


def _question_prefix_standard(question_text: str, units: set[str]) -> str | None:
    """Return the required standard, or None when prefix interpretation is ambiguous."""
    decimal = bool(_DECIMAL_PREFIX_RE.search(question_text))
    legacy = bool(_BINARY_PREFIX_RE.search(question_text))
    for equation in _PREFIX_EQUATION_RE.finditer(question_text):
        if not equation["prefix"].lower().endswith("i"):
            decimal |= bool(re.fullmatch(_DECIMAL_PREFIX_FACTOR, equation["factor"]))
            legacy |= bool(re.fullmatch(_BINARY_PREFIX_FACTOR, equation["factor"]))
    # A unit quantity such as 1000 ms is not a prefix definition. IEC equations
    # can coexist with SI equations without implying legacy use of byte prefixes.
    without_definitions = _PREFIX_EQUATION_RE.sub(" ", question_text)
    bare_factors = _UNIT_QUANTITY_RE.sub(" ", without_definitions)
    decimal |= bool(re.search(rf"(?<![\w.,]){_DECIMAL_PREFIX_FACTOR}(?![.,]\d)", bare_factors))
    legacy |= bool(re.search(rf"(?<![\w.,]){_BINARY_PREFIX_FACTOR}(?![.,]\d)", bare_factors))
    if decimal and legacy:
        return None
    if legacy:
        return "binary_legacy"
    if not decimal:
        # When every relevant scale changes by the same factor (e.g. KB to kB),
        # the ratio and the choice stay the same under either convention.
        legacy_multipliers = {
            _BINARY_LEGACY_BYTE_SCALES.get(unit.removesuffix("/s"), _UNIT_TABLE[unit][1])
            / _UNIT_TABLE[unit][1]
            for unit in units
        }
        if len(legacy_multipliers) > 1:
            return None
    return "si_iec"


def _resolve_best_numeric_match(
    option_texts: Mapping[AnswerLabel, str],
    matched_map: Mapping[AnswerLabel, Sequence[tuple[str, float | None]]],
    *,
    target_unit: str | None = None,
) -> tuple[AnswerLabel, tuple[str, float]] | None:
    """Resolve a shared scalar only when the nearest choice is also its rounded value."""
    target: float | None = None
    option_context: tuple[str, str] | None = None
    ranked: list[tuple[Decimal, AnswerLabel, Decimal, tuple[str, float]]] = []
    for label, matches in matched_map.items():
        numeric_matches = [(display, value) for display, value in matches if value is not None]
        text = option_texts[label]
        literals = list(_SCALAR_NUM_RE.finditer(text))
        if len(numeric_matches) != 1 or len(literals) != 1:
            return None
        display, value = numeric_matches[0]
        literal = literals[0]
        context = (
            text[: literal.start()].strip(),
            text[literal.end() :].strip().removesuffix(".").rstrip(),
        )
        if target_unit and context[1] and context[1] != target_unit:
            return None
        if target is not None and (value != target or context != option_context):
            return None
        target, option_context = value, context
        try:
            displayed = Decimal(_normalized_scalar_match(literal))
            distance = abs(Decimal(str(value)) - displayed)
        except DecimalException:
            return None
        ranked.append((distance, label, displayed, (display, value)))

    if target is None or len(ranked) < 2:
        return None
    ranked.sort(key=lambda item: item[0])
    distance, label, displayed, matched_target = ranked[0]
    second_distance = ranked[1][0]
    if second_distance <= distance or second_distance < _NUMERIC_ALIGNMENT_MARGIN * distance:
        return None
    try:
        rounded = Decimal(str(target)).quantize(displayed, rounding=ROUND_HALF_UP)
    except DecimalException:
        return None
    return (label, matched_target) if rounded == displayed else None


def compute_evidence_support(
    question: QuestionInput,
    evidences: Sequence[Evidence],
    reranker: CrossEncoderScorer | None = None,
    *,
    flat_epsilon: float = DEFAULT_EVIDENCE_FLAT_EPSILON,
    softmax_temp: float = DEFAULT_EVIDENCE_SOFTMAX_TEMP,
) -> dict[AnswerLabel, float] | None:
    """Compute normalized Evidence Support Score ``E(a) in [0, 1]`` per TDD §10.2.

    Uses Cross-Encoder ``reranker.score_sigmoid([(question + option_a, top_evidences)])``
    when provided, or deterministic inverse-option-frequency lexical overlap + option-aware
    linkage otherwise. Inverts affirmative support scores when the question contains a
    negation cue (``KHÔNG``/``NGOẠI TRỪ``/``SAI``/``NOT``/``EXCEPT``). Returns ``None``
    when evidence is empty or raw support scores are flat (setting ``gamma_eff = 0``).
    """
    ordered_options = sorted(question.options, key=lambda opt: opt.label.value)
    if not evidences or len(ordered_options) < 2:
        return None

    top_evidences = sorted(
        evidences,
        key=lambda ev: float(ev.rerank_score),
        reverse=True,
    )[:5]
    if not any(ev.content.strip() for ev in top_evidences):
        return None

    raw_scores: dict[AnswerLabel, float] | None = None

    if reranker is not None:
        ev_chunks: list[str] = []
        used_chars = 0
        for ev in top_evidences:
            piece = ev.content.strip()
            if not piece:
                continue
            budget_left = 3200 - used_chars
            if budget_left <= 0:
                break
            ev_chunks.append(piece[:budget_left])
            used_chars += min(len(piece), budget_left)
        ev_context = "\n\n".join(ev_chunks)
        pairs = [
            (f"{question.question_text}\n{opt.label.value}. {opt.text}", ev_context)
            for opt in ordered_options
        ]
        try:
            scored = reranker.score_sigmoid(pairs)
            if len(scored) == len(ordered_options) and all(
                math.isfinite(float(val)) for val in scored
            ):
                raw_scores = {
                    opt.label: float(val)
                    for opt, val in zip(ordered_options, scored, strict=True)
                }
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Cross-encoder evidence support scoring failed; using lexical fallback: %s",
                exc,
            )

    if raw_scores is None:
        option_tokens: dict[AnswerLabel, set[str]] = {
            opt.label: set(_tokenize_technical_terms(opt.text))
            for opt in ordered_options
        }
        doc_freq: dict[str, int] = {}
        for tok_set in option_tokens.values():
            for tok in tok_set:
                doc_freq[tok] = doc_freq.get(tok, 0) + 1

        n_opts = len(ordered_options)
        raw_scores = {}
        for opt in ordered_options:
            tok_set = option_tokens[opt.label]
            # Weight distinctive tokens higher via smooth inverse-option-frequency
            token_weights = {
                tok: math.log((n_opts + 1.0) / doc_freq[tok]) + 0.1 for tok in tok_set
            }
            total_tok_weight = sum(token_weights.values()) or 1.0

            best_overlap = 0.0
            link_bonus = 0.0
            for ev in top_evidences:
                ev_weight = max(float(ev.rerank_score), 0.10)
                ev_lower = ev.content.lower()
                ev_toks = set(_tokenize_technical_terms(ev.content))
                matched_weight = 0.0
                for tok, w in token_weights.items():
                    if tok in ev_toks or (len(tok) >= 4 and tok in ev_lower):
                        matched_weight += w
                overlap = (matched_weight / total_tok_weight) * ev_weight
                if overlap > best_overlap:
                    best_overlap = overlap
                if opt.label in ev.linked_options:
                    link_bonus = max(link_bonus, 0.35 * ev_weight)
            raw_scores[opt.label] = best_overlap + link_bonus

    values = list(raw_scores.values())
    spread = max(values) - min(values)
    if spread < float(flat_epsilon):
        return None

    # For negation questions ("KHÔNG đúng / NGOẠI TRỪ / SAI"), invert affirmative support
    # before softmax so the unsupported/contradicted option receives highest E(a).
    if (
        _has_option_negation_question_cue(question.question_text)
        or has_negation_cue(question.question_text)
    ):
        effective_raw = {lbl: -val for lbl, val in raw_scores.items()}
    else:
        effective_raw = dict(raw_scores)

    probs = _stable_softmax(effective_raw, temperature=softmax_temp)
    return {lbl: round(probs[lbl], 6) for lbl in sorted(probs.keys(), key=lambda x: x.value)}


_SUBNET_CLAUSE_BREAK_RE = re.compile(r"[;,!?\n]|\.(?!\S)|\b(?:thì|then)\b")
_SUBNET_RESERVATION_RE = re.compile(
    r"\b(?:dành riêng|để dành|loại trừ|không tính|không kể|trừ đi|"
    r"exclude|excluding|reserve|reserving|not counting)\b"
)
_SUBNET_COUNT_QUESTION_RE = re.compile(r"\b(?:bao nhiêu|how many)\b")
_SUBNET_COUNT_RE = re.compile(
    r"\b(?:(?:bao nhiêu|số(?: lượng)?)\s+(?:địa chỉ|host)|"
    r"(?:how many|number of)\s+(?:usable\s+)?(?:ip\s+)?(?:addresses|hosts?))\b"
)


def _subnet_question_focus(question_lower: str) -> str:
    """Keep asked-for fields apart from the addresses reserved in the premise."""
    parts = []
    for clause in _SUBNET_CLAUSE_BREAK_RE.split(question_lower):
        reservation = _SUBNET_RESERVATION_RE.search(clause)
        if reservation is None:
            parts.append(clause)
            continue
        parts.append(clause[:reservation.start()])
        count_question = _SUBNET_COUNT_QUESTION_RE.search(clause, reservation.end())
        if count_question is not None:
            parts.append(clause[count_question.start():])
    return " ".join(parts)


def _extract_subnet_targets_with_cue(
    question_lower: str,
    data: dict[str, Any],
) -> tuple[list[str], list[float], bool]:
    """Extract question-intent-aligned targets and explicit cue flag from ``calculate_subnet``."""
    focus = _subnet_question_focus(question_lower)
    cue_fields = (
        (("broadcast", "quảng bá"), "broadcast_address"),
        (
            ("network address", "địa chỉ mạng", "địa chỉ mạng con", "subnet address"),
            "network_address",
        ),
        (("first usable", "host đầu", "đầu tiên", "nhỏ nhất"), "first_usable_ip"),
        (("last usable", "host cuối", "cuối cùng", "lớn nhất"), "last_usable_ip"),
        (("netmask", "subnet mask", "mặt nạ"), "netmask"),
        (("wildcard",), "wildcard_mask"),
    )
    requested_fields = [key for cues, key in cue_fields if any(cue in focus for cue in cues)]
    count_key = "usable_hosts"
    asks_count = bool(_SUBNET_COUNT_RE.search(focus))
    mentions_usable_addresses = any(
        cue in focus
        for cue in (
            "usable host", "usable address", "host khả dụng", "có thể gán", "gán cho thiết bị",
            "gán được", "địa chỉ khả dụng", "địa chỉ host",
        )
    )
    if not mentions_usable_addresses and any(
        cue in focus
        for cue in (
            "tổng số địa chỉ", "tổng cộng bao nhiêu địa chỉ", "số địa chỉ tổng cộng",
            "bao gồm cả địa chỉ mạng", "tính cả địa chỉ mạng",
            "total addresses", "total number of addresses",
        )
    ):
        asks_count = True
        count_key = "total_addresses"
    if asks_count or (mentions_usable_addresses and not requested_fields):
        requested_fields.append(count_key)

    matched_any_cue = bool(requested_fields)
    if not matched_any_cue:
        requested_fields = [key for _, key in cue_fields] + ["usable_hosts"]

    legacy_keys = {"first_usable_ip": "first_usable_host", "last_usable_ip": "last_usable_host"}
    strings: list[str] = []
    numbers: list[float] = []
    for field_name in requested_fields:
        val = data.get(field_name, data.get(legacy_keys.get(field_name, "")))
        if field_name in {"usable_hosts", "total_addresses"}:
            if isinstance(val, int | float) and not isinstance(val, bool):
                numbers.append(float(val))
        elif isinstance(val, str) and val.strip():
            strings.append(val.strip())

    return strings, numbers, matched_any_cue


def _extract_subnet_targets(
    question_lower: str,
    data: dict[str, Any],
) -> tuple[list[str], list[float]]:
    """Extract question-intent-aligned targets from ``calculate_subnet`` output."""
    strings, numbers, _ = _extract_subnet_targets_with_cue(question_lower, data)
    return strings, numbers


def _extract_modbus_targets_with_cue(
    question_lower: str,
    data: dict[str, Any],
) -> tuple[list[str], list[float], bool]:
    strings: list[str] = []
    numbers: list[float] = []
    explicit_cue = bool(data.get("is_exception"))

    if data.get("is_exception"):
        meaning = data.get("exception_meaning")
        if isinstance(meaning, str) and meaning.strip():
            strings.append(meaning.strip())
        exc_code = data.get("exception_code")
        if isinstance(exc_code, int) and not isinstance(exc_code, bool):
            strings.append(f"0x{exc_code:02X}")
            if any(
                cue in question_lower
                for cue in ("mã ngoại lệ", "exception code", "mã lỗi", "code")
            ):
                numbers.append(float(exc_code))
    if any(cue in question_lower for cue in ("function", "chức năng", "lệnh", "hàm")):
        explicit_cue = True
        fn_name = data.get("function_name")
        if isinstance(fn_name, str) and fn_name.strip():
            strings.append(fn_name.strip())
        fn_code = data.get("function_code")
        if isinstance(fn_code, int) and not isinstance(fn_code, bool):
            numbers.append(float(fn_code))
    if any(cue in question_lower for cue in ("slave", "unit id", "địa chỉ thiết bị")):
        explicit_cue = True
        slave_id = data.get("slave_id")
        if isinstance(slave_id, int) and not isinstance(slave_id, bool):
            numbers.append(float(slave_id))

    if not strings and not numbers:
        for key in ("exception_meaning", "function_name"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                strings.append(val.strip())
    return strings, numbers, explicit_cue


def _extract_modbus_targets(
    question_lower: str,
    data: dict[str, Any],
) -> tuple[list[str], list[float]]:
    strings, numbers, _ = _extract_modbus_targets_with_cue(question_lower, data)
    return strings, numbers


def _extract_base_conversion_targets_with_cue(
    question_lower: str,
    call: ToolCall,
    data: dict[str, Any],
) -> tuple[list[str], list[float], bool]:
    raw_input = str(call.arguments.get("value", "")).strip().lower()
    strings: list[str] = []
    numbers: list[float] = []

    wants_signed = any(_boundary_phrase_in_text(cue, question_lower) for cue in _SIGNED_BASE_CUES)
    wants_bin = any(cue in question_lower for cue in ("nhị phân", "binary", "cơ số 2", "base 2"))
    wants_hex = any(
        cue in question_lower for cue in ("thập lục phân", "hex", "cơ số 16", "base 16")
    )
    wants_oct = any(cue in question_lower for cue in ("bát phân", "octal", "cơ số 8", "base 8"))
    wants_dec = any(
        cue in question_lower for cue in ("thập phân", "decimal", "cơ số 10", "base 10")
    )
    explicit_cue = wants_signed or wants_bin or wants_hex or wants_oct or wants_dec

    if wants_signed and isinstance(data.get("dec_signed"), int):
        numbers.append(float(data["dec_signed"]))
    if wants_bin and isinstance(data.get("bin"), str):
        strings.append(data["bin"].strip())
    if wants_hex and isinstance(data.get("hex"), str):
        strings.append(data["hex"].strip())
    if wants_oct and isinstance(data.get("oct"), str):
        strings.append(data["oct"].strip())
    if wants_dec and not wants_signed and isinstance(data.get("dec_unsigned"), int):
        numbers.append(float(data["dec_unsigned"]))

    if not strings and not numbers:
        if isinstance(data.get("dec_signed"), int):
            numbers.append(float(data["dec_signed"]))
        elif isinstance(data.get("dec_unsigned"), int):
            numbers.append(float(data["dec_unsigned"]))
        for key in ("hex", "bin", "oct"):
            val = data.get(key)
            if isinstance(val, str) and val.strip() and val.strip().lower() != raw_input:
                strings.append(val.strip())

    # Never reward echoing the raw input string directly
    strings = [s for s in strings if s.lower() != raw_input]
    return strings, numbers, explicit_cue


def _extract_base_conversion_targets(
    question_lower: str,
    call: ToolCall,
    data: dict[str, Any],
) -> tuple[list[str], list[float]]:
    strings, numbers, _ = _extract_base_conversion_targets_with_cue(question_lower, call, data)
    return strings, numbers


_HMS_INPUTS = {
    "error_control_calculator": ErrorControlCalculatorInput,
    "bus_phy_calculator": BusPhyCalculatorInput,
}

# Select one requested result. Flattening the whole dictionary would allow operands,
# alternative models and reference constants to vote for unrelated answers.
_HMS_RESULT_FIELDS = {
    "csma_cd": ("n_min_simplified", "n_min_bits", "l_max_simplified", "l_max_m",
                "v_max_simplified", "v_max_bps", "satisfied_simplified"),
    "csma_ca": ("l_max_simplified", "l_max_m", "v_max_simplified", "v_max_bps",
                "satisfied_simplified"),
    "can_distance_table": ("can_max_length_m", "can_max_v_bps", "within_can_limit"),
    "parity_hamming": ("hamming_distance", "max_detectable_errors", "max_correctable_errors",
                       "encoded_bits", "parity_bits", "total_bits", "efficiency"),
    "rs485_electrical": ("v_cm", "v_od", "max_stations", "total_ul", "within_limit", "logic_state"),
    "mbp_power_budget": ("total_current_ma", "table_2_6_max_stations", "max_stations_by_current",
                         "max_stations_standard_segment", "within_budget", "fits", "margin_ma"),
    "frame_bus_timing": ("t_frame_s", "t_tt_s", "t_cycle_s", "efficiency"),
    "nyquist_shannon": ("nyquist_capacity_bps", "shannon_capacity_bps"),
    "propagation_bit_time": ("t_bit_s", "t_s_simplified_s", "t_s_physical_s", "v_p_m_s"),
    "data_efficiency": ("value_exact", "efficiency"),
}


def _hms_primary(question: QuestionInput, call: ToolCall, data: dict[str, Any]) -> Any:
    """Read scalar and structured HMS responses, taking direction from the stem."""
    stem = question.question_text.lower()
    op = data.get("operation") or call.arguments.get("operation")
    result = data.get("result")
    details = data.get("details") if isinstance(data.get("details"), dict) else {}
    fields = {**details, **result} if isinstance(result, dict) else details
    if op == "bit_stuffing":
        decode = asks_for_destuffing(stem)
        key = "decoded_result" if decode else "encoded_result"
        if key in data or key in fields:
            # A null decode indicates invalid stuffing. Never use the encoded fallback.
            return data.get(key, fields.get(key))
        if decode and not (call.arguments.get("decode") is True
                           or call.arguments.get("mode") == "decode"
                           or fields.get("operation") == "decode"):
            return None
        return result
    if op == "mtbf" and isinstance(result, dict):
        choices = " ".join(o.text.lower() for o in question.options)
        for text in (stem, choices):
            matches = [k for k, cue in (
                ("years", r"năm|years?"), ("days", r"ngày|days?"),
                ("hours", r"giờ|hours?"), ("seconds", r"giây|sec(?:onds?)?"),
            ) if re.search(rf"\b(?:{cue})\b", text)]
            if matches:
                return result.get(matches[0]) if len(matches) == 1 else None
        return None

    keys = _HMS_RESULT_FIELDS.get(op, ())
    if op == "mbp_power_budget":
        if re.search(r"(?:tối đa|max|bao nhiêu)\s*(?:\d+\s*)?trạm|số trạm (?:tối đa|lớn nhất)", stem):
            keys = ("max_stations_standard_segment", "table_2_6_max_stations",
                    "max_stations_by_current", "max_stations")
            if "theo dòng" in stem:
                keys = ("max_stations_by_current",)
        elif re.search(r"đủ|đáp ứng|vượt|cho phép", stem):
            keys = ("fits", "within_budget")
        elif re.search(r"\bdư\b|còn lại", stem):
            keys = ("margin_ma",)
        else:
            keys = ("total_current_ma",)
    elif op == "rs485_electrical":
        if re.search(r"v_?cm|đồng pha|chế độ chung", stem):
            keys = ("v_cm",)
        elif re.search(r"v_?od|vi sai", stem):
            keys = ("v_od",)
        elif "logic" in stem:
            keys = ("logic_state",)
        elif re.search(r"tối đa|bao nhiêu trạm", stem):
            keys = ("max_stations",)
    elif op == "parity_hamming":
        if re.search(r"phát hiện (?:được |chắc chắn )?(?:bao nhiêu|tối đa|mấy)", stem):
            keys = ("max_detectable_errors",)
        elif re.search(r"sửa (?:được |chắc chắn )?(?:bao nhiêu|tối đa|mấy)", stem):
            keys = ("max_correctable_errors",)
        elif "hiệu suất" in stem:
            keys = ("efficiency",)
        elif re.search(r"\bhd\b|khoảng cách", stem):
            keys = ("hamming_distance",)
    elif op == "nyquist_shannon":
        if details.get("inverse_solved") or (
            isinstance(result, dict) and ("signal_levels" in result or "snr_linear" in result)
        ):
            wants_shannon = any(cue in stem for cue in ("shannon", "s/n", "snr"))
            wants_nyquist = any(cue in stem for cue in ("nyquist", "mức", "trạng thái"))
            if data.get("unit") == "levels":
                return result
            if data.get("unit") == "ratio":
                keys = ("snr_db",) if re.search(r"\bdb\b", stem) else ("snr_linear",)
            elif wants_shannon and not wants_nyquist:
                keys = ("snr_db",) if re.search(r"\bdb\b", stem) else ("snr_linear",)
            elif wants_nyquist and not wants_shannon:
                keys = ("signal_levels",)
            else:
                return None
        elif ("shannon" in stem) != ("nyquist" in stem):
            keys = ("shannon_capacity_bps",) if "shannon" in stem else ("nyquist_capacity_bps",)
    elif op == "can_distance_table" and isinstance(result, dict):
        # A full speed -> length table can only vote for the actual requested row.
        if call.arguments.get("v_bps") is not None and call.arguments.get("length_m") is None:
            try:
                speed = hms_units.normalize_bitrate_bps(call.arguments["v_bps"])
            except (ValueError, TypeError, OverflowError):
                return None
            if speed.is_integer() and (speed in result or str(int(speed)) in result):
                return result.get(speed, result.get(str(int(speed))))
            keys = ("can_max_length_m", "max_length_m")
        elif call.arguments.get("length_m") is not None:
            keys = ("within_can_limit",) if call.arguments.get("v_bps") is not None else ("can_max_v_bps",)
    elif op in {"csma_cd", "csma_ca"} and isinstance(result, dict):
        if isinstance(result.get("simplified"), dict):
            fields = {**fields, **result["simplified"]}
        if call.arguments.get("n_bits") is None and op == "csma_cd":
            keys = ("n_min_simplified", "n_min_bits")
        elif call.arguments.get("length_m") is None:
            keys = ("l_max_simplified", "l_max_m")
        elif call.arguments.get("v_bps") is None:
            keys = ("v_max_simplified", "v_max_bps")
        else:
            keys = ("satisfied_simplified", "satisfied")
    if isinstance(result, dict) or keys != _HMS_RESULT_FIELDS.get(op, ()):
        for key in keys:
            if fields.get(key) is not None:
                return fields[key]
        if isinstance(result, dict):
            return None
    return result


def _extract_tool_targets_detailed(
    question: QuestionInput,
    call: ToolCall,
    data: dict[str, Any],
) -> tuple[list[str], list[float], bool | None, bool]:
    """Extract ``(string_targets, numeric_targets, bool_target, explicit_cue)`` from a tool."""
    q_lower = question.question_text.lower()
    name = call.tool_name
    strings: list[str] = []
    numbers: list[float] = []
    bool_target: bool | None = None
    explicit_cue = False

    if name == "calculate_subnet":
        strings, numbers, explicit_cue = _extract_subnet_targets_with_cue(q_lower, data)
    elif name == "modbus_decoder":
        strings, numbers, explicit_cue = _extract_modbus_targets_with_cue(q_lower, data)
    elif name == "convert_number_base":
        strings, numbers, explicit_cue = _extract_base_conversion_targets_with_cue(
            q_lower, call, data
        )
    elif name == "bitwise_calculator":
        op = call.arguments.get("operation")
        is_lrc = op == "LRC_MODBUS"
        if op in ("LRC_MODBUS", "EXTRACT_FIELD") and not _bitwise_input_grounded(
            call.arguments, question.question_text
        ):
            return [], [], None, False
        explicit_cue = True
        for key in ("result_hex", "result_bin"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                strings.append(val.strip())
        if is_lrc:
            result_hex = data.get("result_hex")
            if isinstance(result_hex, str) and not _boundary_phrase_in_text(
                result_hex, question.question_text
            ):
                bare = result_hex.lower().removeprefix("0x")
                # Accept E5 as hex, while a bare 25 may represent decimal 25.
                if re.fullmatch(r"[0-9a-f]{2}", bare) and any(c in "abcdef" for c in bare):
                    strings.append(bare)
        if isinstance(data.get("result_dec"), int | float) and not isinstance(
            data.get("result_dec"), bool
        ):
            numbers.append(float(data["result_dec"]))
        details = data.get("details")
        if not is_lrc and isinstance(details, str):
            for pair in _RTU_CRC_PAIR_RE.findall(details):
                strings.append(pair.strip())
    elif name in {"safe_calculator", "electrical_calculator"}:
        explicit_cue = name == "electrical_calculator" or bool(
            _ARITHMETIC_QUESTION_RE.search(q_lower)
        )
        res_val = data.get("result")
        if name == "safe_calculator":
            # TL-019 returns a scalar. Do not compare a bare magnitude across time scales
            # unless the question explicitly specifies one matching target duration unit.
            scales = {
                _UNIT_TABLE[m["unit"]][1]
                for option in question.options
                for m in _UNIT_QUANTITY_RE.finditer(option.text)
                if _UNIT_TABLE[m["unit"]][0] == "time"
            }
            requested = _REQUESTED_DURATION_UNIT_RE.search(q_lower)
            req_scale = _UNIT_TABLE[requested[1]][1] if requested else None
            if (len(scales) > 1 and (req_scale is None or req_scale not in scales)) or (
                scales and req_scale is not None and req_scale not in scales
            ):
                return [], [], None, False
            if scales:
                value = _finite_number(res_val)
                plan = build_serial_time_plan(question)
                if value is None or (
                    plan is not None
                    and (not plan.matches_duration(value) or not plan.has_unique_match())
                ):
                    return [], [], None, False
                # Never let the formatted number vote a second time or bypass unit checks.
                return [], [value], None, explicit_cue
        if isinstance(res_val, int | float) and not isinstance(res_val, bool):
            numbers.append(float(res_val))
        formatted = data.get("formatted")
        if isinstance(formatted, str) and formatted.strip():
            strings.append(formatted.strip())
    elif name == "unit_converter":
        conv = data.get("converted_value")
        if isinstance(conv, int | float) and not isinstance(conv, bool):
            numbers.append(float(conv))
    elif name in _HMS_INPUTS:
        explicit_cue = True
        res_val = _hms_primary(question, call, data)
        if isinstance(res_val, bool):
            bool_target = res_val
        elif (value := _finite_number(res_val)) is not None:
            numbers.append(value)
        elif isinstance(res_val, str) and res_val.strip():
            strings.append(res_val.strip())
    elif name == "check_same_subnet":
        explicit_cue = True
        if isinstance(data.get("same_subnet_mutual"), bool):
            bool_target = data["same_subnet_mutual"]
        for key in ("network_a", "network_b"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                strings.append(val.strip())
    elif name == "validate_ip_address":
        if isinstance(data.get("is_valid"), bool):
            bool_target = data["is_valid"]
        category = data.get("category")
        if isinstance(category, str) and category.strip():
            strings.append(category.strip())
        version = data.get("version")
        if version in (4, 6):
            strings.append(f"IPv{version}")
            if "phiên bản" in q_lower or "version" in q_lower:
                numbers.append(float(version))
    elif name == "lookup_protocol":
        wants_port = any(cue in q_lower for cue in ("port", "cổng"))
        wants_layer = any(cue in q_lower for cue in ("layer", "tầng", "lớp", "osi"))
        if wants_port or not wants_layer:
            for port in data.get("default_ports") or []:
                for num in re.findall(r"\b\d{1,5}\b", str(port)):
                    if 1 <= int(num) <= 65535 and float(num) not in numbers:
                        numbers.append(float(num))
        if wants_layer or not wants_port:
            for layer in data.get("osi_layers") or []:
                if isinstance(layer, str) and layer.strip():
                    strings.append(layer.strip())
                    # The catalogue spells layers as "Application (L7)" etc.
                    if match := re.search(r"\bL([1-7])\b", layer, re.IGNORECASE):
                        numbers.append(float(match[1]))
    elif name == "plc_logic_evaluator":
        explicit_cue = True
        if isinstance(data.get("output"), bool):
            bool_target = data["output"]
    else:
        # Generic deterministic tool output fallback
        for key, val in data.items():
            if key in {"status", "mode", "unit", "from_unit", "to_unit"}:
                continue
            if isinstance(val, bool):
                continue
            if isinstance(val, int | float):
                numbers.append(float(val))
            elif isinstance(val, str) and 3 <= len(val.strip()) <= 80:
                strings.append(val.strip())

    # Exclude targets that already appear verbatim in the question prompt (input echo guard)
    filtered_strings = [
        s for s in dict.fromkeys(strings) if not _boundary_phrase_in_text(s, question.question_text)
    ]
    return filtered_strings, numbers, bool_target, explicit_cue


def _extract_tool_targets(
    question: QuestionInput,
    call: ToolCall,
    data: dict[str, Any],
) -> tuple[list[str], list[float], bool | None]:
    """Extract ``(string_targets, numeric_targets, bool_target)`` from a tool result."""
    strings, numbers, bool_target, _ = _extract_tool_targets_detailed(question, call, data)
    return strings, numbers, bool_target


def compute_tool_consistency(
    question: QuestionInput,
    tool_history: Sequence[tuple[ToolCall, ToolResult]],
    *,
    rel_tol: float = DEFAULT_NUMERIC_REL_TOL,
) -> dict[AnswerLabel, float] | None:
    """Compute Tool Consistency Score ``T(a) in [0, 1]`` against deterministic tool outputs.

    Matches exact IP/subnet/hex/Modbus exception strings and numeric results within
    relative tolerance ``rel_tol`` (default ``1e-3``, TDD §10.2) against each option text.
    Returns ``None`` when no computational/decoding tool produced a discriminating match
    (setting ``delta_eff = 0``). A unique matching option ``a*`` receives ``T(a*) = 1.0``.
    """
    ordered_options = sorted(question.options, key=lambda opt: opt.label.value)
    if (
        not tool_history or len(ordered_options) < 2
        or _has_option_negation_question_cue(question.question_text)
    ):
        return None

    # CRC bit strings are width-sensitive. Never fall back to numeric voting
    # (including intermediate XORs) when the CRC cannot be verified.
    crc = _crc_polynomial_alignment(question, tool_history)
    if crc is not None:
        if crc.aligned_label is None:
            return None
        return {opt.label: float(opt.label == crc.aligned_label) for opt in ordered_options}

    hits: dict[AnswerLabel, float] = {opt.label: 0.0 for opt in ordered_options}
    option_numbers: dict[AnswerLabel, list[float]] = {
        opt.label: _extract_scalar_numbers(opt.text) for opt in ordered_options
    }

    req_time_match = _REQUESTED_DURATION_UNIT_RE.search(question.question_text.lower())
    req_time_scale = _UNIT_TABLE[req_time_match[1]][1] if req_time_match else None

    for call, res in tool_history:
        if (
            res.status != "ok"
            or not isinstance(res.data, dict)
            or call.tool_name in _NON_COMPUTATIONAL_TOOLS
        ):
            continue

        if call.tool_name in _HMS_INPUTS and not _hms_input_grounded(
            call, question.question_text, res.data.get("operation")
        ):
            continue
        if call.tool_name == "unit_converter":
            source_unit = res.data.get("from_unit", call.arguments.get("from_unit"))
            unit_values = _unit_conversions(
                res.data,
                from_unit=source_unit if isinstance(source_unit, str) else None,
            )
            if unit_values:
                for opt in ordered_options:
                    quantity = _parse_unit_option(opt.text)
                    if quantity is None:
                        continue
                    value, unit = quantity
                    if unit in unit_values and _numbers_match(
                        unit_values[unit], value, rel_tol=rel_tol
                    ):
                        hits[opt.label] += 1.0
            continue

        str_targets, num_targets, bool_target = _extract_tool_targets(
            question,
            call,
            res.data,
        )

        for opt in ordered_options:
            for target_str in str_targets:
                if _boundary_phrase_in_text(target_str, opt.text):
                    hits[opt.label] += 1.0

            opt_nums = (
                ()
                if call.tool_name == "convert_number_base" and _option_has_physical_unit(opt.text)
                else option_numbers[opt.label]
            )
            if call.tool_name == "safe_calculator" and req_time_scale is not None:
                opt_time_scales = {
                    _UNIT_TABLE[m["unit"]][1]
                    for m in _UNIT_QUANTITY_RE.finditer(opt.text)
                    if _UNIT_TABLE[m["unit"]][0] == "time"
                }
                if opt_time_scales and req_time_scale not in opt_time_scales:
                    opt_nums = ()
            if call.tool_name in _HMS_INPUTS:
                opt_nums = _hms_option_numbers(opt.text, res.data, opt_nums)
            for target_num in num_targets:
                if any(
                    _numbers_match(target_num, cand_num, rel_tol=rel_tol)
                    for cand_num in opt_nums
                ):
                    hits[opt.label] += 1.0

            if bool_target is not None:
                has_aff = bool(_AFFIRMATIVE_RE.search(opt.text))
                has_neg = bool(_NEGATIVE_OPT_RE.search(opt.text))
                if bool_target and has_aff and not has_neg:
                    hits[opt.label] += 1.0
                elif (not bool_target) and has_neg and not has_aff:
                    hits[opt.label] += 1.0

    total_hits = sum(hits.values())
    if total_hits <= 0.0:
        return None
    if max(hits.values()) - min(hits.values()) <= 1e-9:
        return None

    return {
        opt.label: round(hits[opt.label] / total_hits, 6)
        for opt in ordered_options
    }


@dataclass(frozen=True)
class ToolOptionAlignmentResult:
    """Auditable deterministic alignment between tool outputs and candidate letter."""

    applied: bool
    original_label: AnswerLabel | None
    aligned_label: AnswerLabel | None
    matched_tool: str | None = None
    matched_target: str | None = None
    corroborated_by_rationale: bool = False
    reason: str = "no_alignment_needed"
    original_labels: tuple[AnswerLabel, ...] = ()
    aligned_labels: tuple[AnswerLabel, ...] = ()


# Bind inputs to their roles in the stem. A substring in the other operand,
# the requested bit count, or the answer options is not evidence.
_CRC_BITS = r"(?:0b)?[01]+(?: [01]+)*"
_CRC_DATA_RE = re.compile(
    r"\b(?:[idm](?:\(x\))?\s*[:=]|(?:chuỗi(?: bit)?|dãy bit|thông tin|dữ liệu|bản tin|"
    r"cần truyền|data(?:[ _]bits)?|message|input|crc của|cho|for|of)\b\s*(?:[:=]|là\b|is\b)?)"
    rf"\s*({_CRC_BITS})(?!\w|[.,]\d)"
)
_CRC_GENERATOR_RE = re.compile(
    r"\b(?:g\b(?:\s*\(\s*x\s*\))?|đa thức (?:sinh|tạo)|generator(?:[ _](?:bits|polynomial))?)"
    r"\s*(?:[:=]|là\b|is\b)?\s*"
    rf"({_CRC_BITS}|[x1][x0-9⁰¹²³⁴⁵⁶⁷⁸⁹ ^*+\-]*)(?!\w|\s*[+*^/-])"
)
_CRC_TARGETS = {
    "remainder_bits": re.compile(
        r"\b(?:phần dư|số dư|chuỗi dư|bit kiểm tra|(?:bits?|r) (?:được )?(?:gắn |dán )?"
        r"(?:thêm|ghép|nối) vào cuối|remainder|check bits?|crc bits?|fcs)\b"
    ),
    "codeword": re.compile(
        r"\b(?:code ?word|từ mã|transmitted (?:bits?|frame|message)|"
        r"(?:chuỗi(?: bit)?|dãy bit|bản tin|khung) (?:(?:thực sự )?(?:được )?(?:truyền|gửi) đi"
        r"|thực sự (?:được )?(?:truyền|gửi)"
        r"|sau (?:khi )?(?:được )?(?:mã hóa|mã hoá|thêm|ghép|gắn|nối)))\b"
    ),
    "polynomial_degree": re.compile(
        r"\b(?:bậc (?:của )?(?:đa thức|g\b)|degree of (?:the )?(?:generator|polynomial|g\b))"
    ),
}
_CRC_UNSUPPORTED_RE = re.compile(
    r"\b(?:modbus|ccitt|crc[ -]?\d+|refin|refout|reflect\w*|xorout|init|lsb[- ]first|"
    r"phản chiếu|đảo bit|khởi tạo|xor cuối|sai|không|not|incorrect|false|"
    r"số bit|bao nhiêu bit|độ dài|number of bits|how many bits)\b"
)
_CRC_WIDTH_RE = re.compile(r"\b(?:r|phần dư|crc) (?:gồm |dài |có )?\(?(\d+) bits?\b")


def _crc_requested_field(stem: str) -> str | None:
    """Distinguish the check bits, encoded message and polynomial degree."""
    if _CRC_UNSUPPORTED_RE.search(stem) or _has_option_negation_question_cue(stem):
        return None
    fields = [field for field, pattern in _CRC_TARGETS.items() if pattern.search(stem)]
    if len(fields) == 1:
        return fields[0]
    if not fields and re.search(
        r"\b(?:(?:tính|tìm|xác định|calculate|find|compute) (?:mã |the )?crc"
        r"|crc (?:là|bằng|cần thêm)|giá trị crc)\b",
        stem,
    ):
        return "remainder_bits"
    return None


def _crc_check_result(
    call: ToolCall, res: ToolResult, data: str, generator: str,
) -> str | None:
    """Reject mismatched inputs, truncated observations and inconsistent codewords."""
    if (
        res.status != "ok" or res.truncated or not res.data
        or res.call_id != call.call_id or res.tool_name != call.tool_name
    ):
        return "crc_verification_failed"
    try:
        if normalize_binary_string(call.arguments.get("data_bits", "")) != data:
            return "crc_data_mismatch"
        if resolve_crc_generator(
            call.arguments.get("generator_bits"), call.arguments.get("generator_polynomial")
        ) != generator:
            return "crc_generator_mismatch"
    except ToolExecutionError:
        return "crc_verification_failed"

    result = res.data
    degree = len(generator) - 1
    bits = result.get("remainder_bits")
    if (
        result.get("verification_passed") is not True
        or result.get("verification_remainder") != "0" * degree
        or result.get("generator_bits") != generator
        or type(result.get("polynomial_degree")) is not int
        or result["polynomial_degree"] != degree
        or not isinstance(bits, str) or len(bits) != degree or not re.fullmatch("[01]+", bits)
        or result.get("result_bin") != bits
        or result.get("codeword") != data + bits
        or gf2_polynomial_remainder(int(data + bits, 2), int(generator, 2)) != 0
    ):
        return "crc_verification_failed"
    return None


def _crc_polynomial_alignment(
    question: QuestionInput,
    tool_history: Sequence[tuple[ToolCall, ToolResult]],
    candidate: AnswerLabel | None = None,
) -> ToolOptionAlignmentResult | None:
    """Share the exact same verified CRC match between alignment and T(a)."""
    calls = [
        (call, res) for call, res in tool_history
        if call.tool_name == "bitwise_calculator"
        and call.arguments.get("operation") == "CRC_POLYNOMIAL"
    ]
    if not calls:
        return None
    unchanged = ToolOptionAlignmentResult(False, candidate, candidate)
    stem = " ".join(normalize("NFC", question.question_text).lower().split()).replace("`", "")
    field = _crc_requested_field(stem)
    if question.question_type != QuestionType.SINGLE_CHOICE or field is None:
        return replace(unchanged, reason="crc_ambiguous_target")
    try:
        inputs = {normalize_binary_string(bits) for bits in _CRC_DATA_RE.findall(stem)}
    except ToolExecutionError:
        return replace(unchanged, reason="crc_data_mismatch")
    if len(inputs) != 1:
        return replace(unchanged, reason="crc_data_mismatch")
    try:
        generators = {
            resolve_crc_generator(None, expr) if "x" in expr else resolve_crc_generator(expr, None)
            for expr in _CRC_GENERATOR_RE.findall(stem)
        }
    except ToolExecutionError:
        return replace(unchanged, reason="crc_generator_mismatch")
    if len(generators) != 1:
        return replace(unchanged, reason="crc_generator_mismatch")
    data, generator = inputs.pop(), generators.pop()
    if any(width != str(len(generator) - 1) for width in _CRC_WIDTH_RE.findall(stem)):
        return replace(unchanged, reason="crc_ambiguous_target")
    # Every observation must agree with the same data and generator. A fixed
    # width remainder that makes the codeword divisible by G is unique.
    for call, result in calls:
        failure = _crc_check_result(call, result, data, generator)
        if failure:
            return replace(unchanged, reason=failure)
    result_data = calls[0][1].data
    assert result_data is not None
    target = str(result_data[field])
    matches: list[AnswerLabel] = []
    for option in question.options:
        text = option.text.strip()
        if field != "polynomial_degree":
            try:
                text = normalize_binary_string(text)
            except ToolExecutionError:
                continue
        if text == target:
            matches.append(option.label)
    if len(matches) != 1:
        return replace(unchanged, reason="crc_ambiguous_option_match")
    label = matches[0]
    return ToolOptionAlignmentResult(
        applied=candidate is not None and candidate != label,
        original_label=candidate,
        aligned_label=label,
        matched_tool="bitwise_calculator",
        matched_target=target,
        reason=(
            "crc_already_aligned"
            if label == candidate
            else "authoritative_crc_polynomial_alignment"
        ),
    )


def _grounded_unit_source(
    call: ToolCall, stated_quantities: Sequence[tuple[float, str]], *, rel_tol: float
) -> tuple[float, str] | None:
    value, raw_unit = _finite_number(call.arguments.get("value")), call.arguments.get("from_unit")
    if value is None or not isinstance(raw_unit, str):
        return None
    unit = raw_unit.strip()
    if any(
        unit == stated_unit and _numbers_match(stated, value, rel_tol=rel_tol)
        for stated, stated_unit in stated_quantities
    ):
        return value, unit
    return None


_CIDR_LITERAL_RE = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3}/\d{1,2})\b")
_STRICT_CIDR_OPTION_RE = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){3})/(\d{1,2})$")
_STANDALONE_PREFIX_RE = re.compile(r"(?<![0-9A-Za-z._/])/(\d{1,2})\b")
_MC_SUBNET_VALIDITY_RE = re.compile(
    r"(?:địa\s+chỉ\s+mạng\s+con|mạng\s+con|subnet(?:s)?|network\s+address(?:es)?)",
    re.IGNORECASE,
)
_MC_SUBNET_ACTION_RE = re.compile(
    r"\b(?:hợp\s+lệ|đúng|chính\s+xác|chia\s+(?:mạng|thành)|thuộc|"
    r"valid|correct|subnetting|subnetworks?|divided\s+into|split\s+into)\b"
    r"|\bchia\b[^.!?;]{0,40}\bthành\b",
    re.IGNORECASE,
)
_MC_SUBNET_DISQUALIFY_RE = re.compile(
    r"\b(?:broadcast|quảng\s+bá|host\s+đầu|host\s+cuối|first\s+usable|last\s+usable|"
    r"wildcard|usable\s+hosts?|gán\s+cho\s+thiết\s+bị|khả\s+dụng)\b",
    re.IGNORECASE,
)


def _parse_strict_cidr_option(option_text: str) -> ipaddress.IPv4Interface | None:
    """Parse a standalone IPv4 CIDR option (e.g. ``198.51.100.32/27``) strictly."""
    cleaned = option_text.strip().strip("`").strip()
    if not _STRICT_CIDR_OPTION_RE.fullmatch(cleaned):
        return None
    try:
        return ipaddress.IPv4Interface(cleaned)
    except ValueError:
        return None


def _extract_subnet_call_interface(call: ToolCall) -> ipaddress.IPv4Interface | None:
    """Resolve a ``calculate_subnet`` call's ``cidr`` or ``(ip, netmask)`` into an IPv4Interface."""
    args = call.arguments or {}
    raw_cidr = args.get("cidr")
    if isinstance(raw_cidr, str) and raw_cidr.strip():
        try:
            return ipaddress.IPv4Interface(raw_cidr.strip())
        except ValueError:
            return None
    raw_ip, raw_mask = args.get("ip"), args.get("netmask")
    if (
        isinstance(raw_ip, str)
        and isinstance(raw_mask, str)
        and raw_ip.strip()
        and raw_mask.strip()
    ):
        mask = raw_mask.strip().lstrip("/")
        try:
            return ipaddress.IPv4Interface(f"{raw_ip.strip()}/{mask}")
        except ValueError:
            return None
    return None


_MC_SHARED_MASK_RE = re.compile(r"\b(?:cả\s+hai|cùng\s+dùng|both|share)\b", re.IGNORECASE)
_MC_DOTTED_MASK_RE = re.compile(
    r"\b(?:mask|mặt\s+nạ)\s+(\d{1,3}(?:\.\d{1,3}){3})\b", re.IGNORECASE
)
_MC_SUBNET_OPTION_SCOPES = {
    "địa chỉ mạng": ("network", 1),
    "địa chỉ mạng con": ("network", 1),
    "network address": ("network", 1),
    "mạng của máy đầu": ("network", 2),
    "mạng của máy thứ nhất": ("network", 2),
    "quảng bá": ("broadcast", 1),
    "địa chỉ quảng bá": ("broadcast", 1),
    "broadcast": ("broadcast", 1),
    "broadcast address": ("broadcast", 1),
}
_MC_SAME_SUBNET_VALUES = {"có": True, "yes": True, "không": False, "no": False}


def _mc_subnet_inputs(stem: str) -> tuple[ipaddress.IPv4Interface, ...]:
    """Read one configured interface or an ordered pair with an unambiguous shared mask."""
    dotted_masks = set(_MC_DOTTED_MASK_RE.findall(stem))
    stem = _MC_DOTTED_MASK_RE.sub(" ", stem)
    addresses = tuple(dict.fromkeys(_IPV4_RE.findall(stem)))
    if not 1 <= len(addresses) <= 2 or len(dotted_masks) > 1:
        return ()
    standalone = _CIDR_LITERAL_RE.sub(" ", stem)
    masks = set(_STANDALONE_PREFIX_RE.findall(standalone)) | dotted_masks
    if len(masks) > 1:
        return ()
    mask = next(iter(masks), None)
    if any("/" not in address for address in addresses) and (
        mask is None or (len(addresses) == 2 and not _MC_SHARED_MASK_RE.search(stem))
    ):
        return ()
    try:
        interfaces = tuple(
            ipaddress.IPv4Interface(address if "/" in address else f"{address}/{mask}")
            for address in addresses
        )
        prefixes = {iface.network.prefixlen for iface in interfaces}
        if mask is not None:
            prefixes.add(ipaddress.IPv4Network(f"0.0.0.0/{mask}").prefixlen)
    except ValueError:
        return ()
    if len(prefixes) != 1 or len({iface.ip for iface in interfaces}) != len(interfaces):
        return ()
    return interfaces


def _mc_subnet_facts(
    interfaces: tuple[ipaddress.IPv4Interface, ...],
    tool_history: Sequence[tuple[ToolCall, ToolResult]],
) -> tuple[dict[str, str | bool], str] | None:
    """Collect only observed facts that agree with the corresponding grounded IPv4 inputs."""
    facts: dict[str, str | bool] = {}
    matched_tool = "calculate_subnet"
    for call, result in tool_history:
        if (
            result.status != "ok"
            or result.truncated
            or result.call_id != call.call_id
            or result.tool_name != call.tool_name
        ):
            continue
        data = result.data
        if call.tool_name == "calculate_subnet":
            iface = _extract_subnet_call_interface(call)
            if iface not in interfaces:
                continue
            assert iface is not None
            index = interfaces.index(iface)
            network, broadcast = data.get("network_address"), data.get("broadcast_address")
            if (
                data.get("prefix_length", iface.network.prefixlen) != iface.network.prefixlen
                or data.get("input_ip", "") not in ("", str(iface.ip))
                or (network is not None and network != str(iface.network.network_address))
                or (broadcast is not None and broadcast != str(iface.network.broadcast_address))
            ):
                return None
            if network is not None:
                facts[f"network_{index}"] = str(iface.network)
            if broadcast is not None:
                facts[f"broadcast_{index}"] = broadcast
        elif call.tool_name == "check_same_subnet" and len(interfaces) == 2:
            args = call.arguments
            ip_a, ip_b = args.get("ip_a"), args.get("ip_b")
            mask_a, mask_b = args.get("mask_a"), args.get("mask_b") or args.get("mask_a")
            if not all(isinstance(value, str) for value in (ip_a, ip_b, mask_a, mask_b)):
                continue
            try:
                left = ipaddress.IPv4Interface(f"{ip_a}/{mask_a.lstrip('/')}")
                right = ipaddress.IPv4Interface(f"{ip_b}/{mask_b.lstrip('/')}")
            except ValueError:
                continue
            if {left, right} != set(interfaces):
                continue
            same = data.get("same_subnet_mutual")
            if type(same) is not bool or same != (left.network == right.network):
                return None
            facts["same"] = same
            matched_tool = "check_same_subnet"
            for field, iface in (("network_a", left), ("network_b", right)):
                network = data.get(field, "")
                if network:
                    if network != str(iface.network):
                        return None
                    facts[f"network_{interfaces.index(iface)}"] = network
    if "network_0" in facts and "network_1" in facts:
        facts["same"] = facts["network_0"] == facts["network_1"]
    return facts, matched_tool


def _align_multi_choice_subnet_statements(
    question: QuestionInput,
    unchanged: ToolOptionAlignmentResult,
    tool_history: Sequence[tuple[ToolCall, ToolResult]],
) -> ToolOptionAlignmentResult | None:
    """Align simple address and same-subnet statements only with full option coverage."""
    stem = question.question_text
    if not _MC_SUBNET_VALIDITY_RE.search(stem) or not _MC_SUBNET_ACTION_RE.search(stem):
        return None
    if not any(
        call.tool_name in {"calculate_subnet", "check_same_subnet"} for call, _ in tool_history
    ):
        return None
    interfaces = _mc_subnet_inputs(stem)
    if not interfaces:
        return None
    evidence = _mc_subnet_facts(interfaces, tool_history)
    if evidence is None:
        return None
    facts, matched_tool = evidence
    matched: dict[AnswerLabel, str] = {}
    for option in question.options:
        heading, separator, value = option.text.partition(":")
        if not separator:
            return None
        heading, value = " ".join(heading.lower().split()), value.strip().lower()
        if heading in {"cùng mạng con", "same subnet"}:
            stated = _MC_SAME_SUBNET_VALUES.get(value)
            if len(interfaces) != 2 or stated is None:
                return None
            if "same" not in facts:
                return replace(unchanged, reason="incomplete_option_coverage")
            correct = stated == facts["same"]
        else:
            scope = _MC_SUBNET_OPTION_SCOPES.get(heading)
            if scope is None or scope[1] != len(interfaces) or not _IPV4_RE.fullmatch(value):
                return None
            expected = facts.get(f"{scope[0]}_0")
            if not isinstance(expected, str):
                return replace(unchanged, reason="incomplete_option_coverage")
            try:
                parsed = ipaddress.IPv4Interface(value)
            except ValueError:
                return None
            correct = str(parsed.ip) == expected.partition("/")[0] and (
                "/" not in value or parsed.network.prefixlen == interfaces[0].network.prefixlen
            )
        if correct:
            matched[option.label] = value

    aligned = tuple(canonicalize_answer_labels(list(matched)))
    if not aligned:
        return replace(unchanged, reason="no_matching_options")
    applied = aligned != unchanged.original_labels
    return replace(
        unchanged,
        applied=applied,
        aligned_label=aligned[0],
        aligned_labels=aligned,
        matched_tool=matched_tool,
        matched_target=", ".join(f"{label.value}={matched[label]}" for label in aligned)
        if applied else None,
        reason="authoritative_mc_subnet_alignment" if applied else "already_aligned",
    )


def _align_multi_choice_subnets(
    *,
    question: QuestionInput,
    orig: tuple[AnswerLabel, ...],
    unchanged: ToolOptionAlignmentResult,
    tool_history: Sequence[tuple[ToolCall, ToolResult]],
) -> ToolOptionAlignmentResult | None:
    """Align positive multi-choice IPv4 subnetting questions via exact IPv4Network checks."""
    subnet_calls = [
        call
        for call, result in tool_history
        if call.tool_name == "calculate_subnet"
        and result.status == "ok"
        and isinstance(result.data, dict)
    ]
    if not subnet_calls:
        return None

    stem = question.question_text
    if (
        not _MC_SUBNET_VALIDITY_RE.search(stem)
        or not _MC_SUBNET_ACTION_RE.search(stem)
        or _MC_SUBNET_DISQUALIFY_RE.search(stem)
    ):
        return None

    option_ifaces: dict[AnswerLabel, ipaddress.IPv4Interface] = {}
    for option in question.options:
        parsed = _parse_strict_cidr_option(option.text)
        if parsed is None:
            return None
        option_ifaces[option.label] = parsed

    parent_candidates: dict[tuple[str, int], ipaddress.IPv4Interface] = {}
    for match in _CIDR_LITERAL_RE.finditer(stem):
        try:
            iface = ipaddress.IPv4Interface(match.group(1))
        except ValueError:
            continue
        parent_candidates[(str(iface.ip), int(iface.network.prefixlen))] = iface
    if len(parent_candidates) != 1:
        return None
    parent_iface = next(iter(parent_candidates.values()))
    parent_net = parent_iface.network

    # Require at least one grounded calculate_subnet call targeting the parent network or an option
    option_keys = {
        (str(iface.ip), int(iface.network.prefixlen)) for iface in option_ifaces.values()
    }
    grounded_subnet_call = False
    for call in subnet_calls:
        call_iface = _extract_subnet_call_interface(call)
        if call_iface is None:
            continue
        call_key = (str(call_iface.ip), int(call_iface.network.prefixlen))
        if call_iface.network == parent_net or call_key in option_keys:
            grounded_subnet_call = True
            break
    if not grounded_subnet_call:
        return None

    stem_without_cidrs = _CIDR_LITERAL_RE.sub(" ", stem)
    explicit_prefixes = {
        int(m.group(1))
        for m in _STANDALONE_PREFIX_RE.finditer(stem_without_cidrs)
        if parent_net.prefixlen < int(m.group(1)) <= 32
    }
    if explicit_prefixes:
        if len(explicit_prefixes) != 1:
            return None
        target_prefix = next(iter(explicit_prefixes))
    else:
        opt_prefixes = {int(iface.network.prefixlen) for iface in option_ifaces.values()}
        if len(opt_prefixes) != 1:
            return None
        only_prefix = next(iter(opt_prefixes))
        if not (parent_net.prefixlen < only_prefix <= 32):
            return None
        target_prefix = only_prefix

    aligned = tuple(
        canonicalize_answer_labels(
            [
                label
                for label, iface in option_ifaces.items()
                if iface.network.prefixlen == target_prefix
                and iface.ip == iface.network.network_address
                and iface.network.subnet_of(parent_net)
            ]
        )
    )
    if not aligned:
        return replace(unchanged, reason="no_matching_options")
    applied = aligned != orig
    matched_target = ", ".join(f"{label.value}={option_ifaces[label]}" for label in aligned)
    return replace(
        unchanged,
        applied=applied,
        aligned_label=aligned[0],
        aligned_labels=aligned,
        matched_tool="calculate_subnet",
        matched_target=matched_target if applied else None,
        reason="authoritative_mc_subnet_alignment" if applied else "already_aligned",
    )


def align_multi_choice_with_tool_outputs(
    *,
    question: QuestionInput,
    candidate_labels: Sequence[AnswerLabel],
    tool_history: Sequence[tuple[ToolCall, ToolResult]],
    rel_tol: float = DEFAULT_NUMERIC_REL_TOL,
) -> ToolOptionAlignmentResult:
    """Align positive multi-choice conversion and subnet answers with full tool coverage."""
    orig = tuple(canonicalize_answer_labels(candidate_labels))
    unchanged = ToolOptionAlignmentResult(
        applied=False,
        original_label=orig[0] if orig else None,
        aligned_label=orig[0] if orig else None,
        original_labels=orig,
        aligned_labels=orig,
    )
    if question.question_type != QuestionType.MULTI_CHOICE:
        return replace(unchanged, reason="not_multi_choice")
    stem = question.question_text
    if _has_option_negation_question_cue(stem) or _UNEQUAL_QUANTITY_RE.search(stem):
        return replace(unchanged, reason="negation_question_guarded")
    if _NON_EQUIVALENCE_RE.search(stem):
        return replace(unchanged, reason="non_equivalence_question")
    if not tool_history:
        return replace(unchanged, reason="no_tool_history")

    if _crc_polynomial_alignment(question, tool_history) is not None:
        return replace(unchanged, reason="crc_ambiguous_target")

    subnet_statements = _align_multi_choice_subnet_statements(question, unchanged, tool_history)
    if subnet_statements is not None:
        return subnet_statements

    conversions = [
        (call, result.data)
        for call, result in tool_history
        if call.tool_name == "unit_converter"
        and result.status == "ok"
        and isinstance(result.data, dict)
    ]
    if not conversions:
        subnet_result = _align_multi_choice_subnets(
            question=question,
            orig=orig,
            unchanged=unchanged,
            tool_history=tool_history,
        )
        if subnet_result is not None:
            return subnet_result
        return replace(unchanged, reason="no_grounded_unit_conversion")

    options: dict[AnswerLabel, tuple[float, str]] = {}
    for option in question.options:
        parsed = _parse_unit_option(option.text)
        if parsed is None:
            return replace(unchanged, reason="incomplete_option_coverage")
        options[option.label] = parsed
    option_units = {unit for _, unit in options.values()}
    if len({_UNIT_TABLE[unit][0] for unit in option_units}) != 1:
        return replace(unchanged, reason="incomplete_option_coverage")
    quantities = [
        _unit_quantity(match)
        for match in _UNIT_QUANTITY_RE.finditer(_PREFIX_EQUATION_RE.sub(" ", stem))
    ]

    unit_maps: dict[tuple[float, str, str], dict[str, float]] = {}
    ambiguous = False
    for call, data in conversions:
        source = _grounded_unit_source(call, quantities, rel_tol=rel_tol)
        if source is None:
            continue
        value, from_unit = source
        if data.get("from_unit", from_unit) != from_unit:
            continue
        standard = _question_prefix_standard(stem, option_units | {from_unit})
        if standard is None:
            ambiguous = True
            continue
        if (
            call.arguments.get("prefix_standard", "si_iec") != standard
            or data.get("prefix_standard", standard) != standard
        ):
            continue

        targets = _unit_conversions(data, from_unit=from_unit, include_primary=True)
        if targets is None:
            return replace(unchanged, reason="conflicting_unit_conversions")
        if not targets:
            continue
        unit_map = unit_maps.setdefault((value, from_unit, standard), {from_unit: value})
        if any(
            unit in unit_map and unit_map[unit] != target for unit, target in targets.items()
        ):
            return replace(unchanged, reason="conflicting_unit_conversions")
        unit_map.update(targets)

    if not unit_maps:
        reason = "ambiguous_prefix_convention" if ambiguous else "no_grounded_unit_conversion"
        return replace(unchanged, reason=reason)
    complete = [unit_map for unit_map in unit_maps.values() if option_units <= unit_map.keys()]
    if not complete:
        return replace(unchanged, reason="incomplete_option_coverage")
    if len(complete) != 1:
        return replace(unchanged, reason="conflicting_unit_conversions")

    unit_map = complete[0]
    aligned = tuple(canonicalize_answer_labels([
        label
        for label, (value, unit) in options.items()
        if _numbers_match(unit_map[unit], value, rel_tol=rel_tol)
    ]))
    if not aligned:
        return replace(unchanged, reason="no_matching_options")
    applied = aligned != orig
    matched_target = ", ".join(
        f"{label.value}={unit_map[options[label][1]]:g} {options[label][1]}" for label in aligned
    )
    return replace(
        unchanged,
        applied=applied,
        aligned_label=aligned[0],
        aligned_labels=aligned,
        matched_tool="unit_converter",
        matched_target=matched_target if applied else None,
        reason="authoritative_mc_unit_alignment" if applied else "already_aligned",
    )


_ARITHMETIC_QUESTION_RE = re.compile(
    r"\b(?:tính|bao nhiêu|bao lâu|bằng mấy|calculate|compute|how (?:much|many))\b"
)
_ROUNDING_DIGITS_RE = re.compile(
    r"\blàm\s+tròn\s+(?:(?:đến|tới|với)\s+)?\d+\s+(?:chữ\s+)?số\s+"
    r"(?:thập\s+phân|sau\s+dấu\s+(?:phẩy|chấm))\b",
    re.IGNORECASE,
)
_ARITHMETIC_OPERATION_CUES = {
    ast.Add: r"\b(?:tổng|cộng với|sum|add)\b",
    ast.Sub: r"\b(?:hiệu của|trừ đi|subtract)\b",
    ast.Mult: r"\b(?:tích của|nhân với|multiply|product of)\b",
    ast.Div: r"\b(?:thương của|chia cho|divide|quotient)\b",
}
_RATIONALE_BINARY_OPERATORS = {
    "+": operator.add,
    "-": operator.sub,
    "−": operator.sub,
    "*": operator.mul,
    "×": operator.mul,
    "·": operator.mul,
    "/": operator.truediv,
    "÷": operator.truediv,
}
_RATIONALE_BINARY_STEP_RE = re.compile(
    rf"{_SCALAR_LEFT_BOUNDARY}(?P<left>{_SCALAR_LITERAL})\s*"
    rf"(?P<op>[{re.escape(''.join(_RATIONALE_BINARY_OPERATORS))}])\s*"
    rf"(?P<right>{_SCALAR_LITERAL})\s*=\s*(?P<result>{_SCALAR_LITERAL}){_SCALAR_RIGHT_BOUNDARY}"
)
_UNIT_CONVERSION_CONTEXT = {
    2: r"\b(?:bù hai|nhị phân|binary|two.s complement)\b",
    8: r"\b(?:bits?|bytes?|octets?)\b",
    100: r"%|\b(?:phần trăm|percent|t[ỉỷ] lệ|độ sẵn sàng|availability|efficiency)\b",
    1000: r"\b(?:ms|µs|μs|ns|kbits?|kbs?|mbits?|kilos?|khz|mhz|ghz|kg|mm|km)\b",
    1024: r"\b(?:[kmgt]i?b|bytes?|octets?)\b",
    256: r"\b8\s*-?\s*bits?\b",
    65536: r"\b16\s*-?\s*bits?\b",
}
_BITWISE_INT_RE = re.compile(
    r"(?<![\w.,])[+-]?"
    r"(?:0x[\da-f](?:_?[\da-f])*|0b[01](?:_?[01])*|0o[0-7](?:_?[0-7])*|\d(?:_?\d)*)"
    r"(?!\w|[.,]\d)",
    flags=re.IGNORECASE,
)
_BITWISE_BASE_PREFIXES = ("0x", "0b", "0o")
_HEX_FRAME_RE = re.compile(
    r"(?<!\w)(?:0x)?(?:[0-9a-f]{2})+"
    r"(?:[\s,:_\-]+(?:0x)?(?:[0-9a-f]{2})+)*(?!\w)",
    flags=re.IGNORECASE,
)
_HEX_FRAME_SEPARATORS_RE = re.compile(r"0x|[\s,:_\-]+", flags=re.IGNORECASE)
_BITWISE_WIDTH_RE = re.compile(r"\b(8|16|32)\s*-?\s*bits?\b", flags=re.IGNORECASE)
_BASE_CONVERSION_WIDTH_RE = re.compile(r"\b(\d+)\s*-?\s*bits?\b", flags=re.IGNORECASE)
_CRC_QUESTION_RE = re.compile(
    r"\b(?:(?:tính|calculate|compute|find)\s+(?:mã\s+)?crc(?:[\s-]*16)?\b|"
    r"crc(?:[\s-]*16)?\b[^?;.!]{0,96}\b(?:bao nhiêu|là gì|bằng mấy)\b|"
    r"(?:what|which)[^?;.!]{0,96}\bcrc(?:[\s-]*16)?\b)",
    flags=re.IGNORECASE,
)
_LRC_QUESTION_RE = re.compile(
    r"\b(?:(?:tính|calculate|compute|find)\s+(?:mã\s+|byte\s+|the\s+)?lrc\b|"
    r"lrc\b[^?;.!]{0,96}\b(?:bao nhiêu|là gì|bằng mấy|giá trị nào)\b|"
    r"(?:what|which)[^?;.!]{0,96}\blrc\b)",
    flags=re.IGNORECASE,
)
_BITWISE_OPERATION_CUES = {
    "AND": r"(?-i:\bAND\b)|\bbitwise\s+and\b|&",
    "OR": r"(?-i:\bOR\b)|\bbitwise\s+or\b|\|",
    "XOR": r"\bxor\b|\^",
    "NOT": r"(?-i:\bNOT\b)|\bbitwise\s+not\b|đảo bit|~",
    "SHL": r"\bshl\b|dịch trái|left shift|<<",
    "SHR": r"\bshr\b|dịch phải|right shift|>>",
    "GET_BIT": r"\bget_bit\b|(?:đọc|lấy) bit|read bit|bit (?:thứ|tại vị trí)",
    "PARITY_EVEN": r"\bparity_even\b|(?:parity|chẵn lẻ)\s+chẵn|even parity",
    "PARITY_ODD": r"\bparity_odd\b|(?:parity|chẵn lẻ)\s+lẻ|odd parity",
}
_EXTRACT_FIELD_RANGE_RE = re.compile(
    r"(?:\[\s*)?(?:b|bits?\s*)(\d{1,2})\s*(?:[-–—:]|\.\.|đến|tới|to)\s*(?:b|bits?\s*)?(\d{1,2})\b",
    flags=re.IGNORECASE,
)


def _signed_base_operands(
    previous_history: Sequence[tuple[ToolCall, ToolResult]],
    encoded_values: set[int],
    bit_width: int,
) -> dict[int, int]:
    """Resolve explicitly encoded operands using earlier successful signed conversions."""
    decoded: dict[int, int] = {}
    for call, result in previous_history:
        if (
            call.tool_name != "convert_number_base"
            or result.status != "ok"
            or not isinstance(result.data, dict)
            or call.arguments.get("signed") is not True
            or call.arguments.get("bit_width") != bit_width
        ):
            continue
        value = call.arguments.get("value")
        base = call.arguments.get("from_base")
        if not isinstance(value, str) or not isinstance(base, int) or base not in (2, 8, 16):
            continue
        try:
            encoded = int(re.sub(r"[\s_]+", "", value), base)
        except ValueError:
            continue
        signed = result.data.get("dec_signed")
        if (
            encoded in encoded_values
            and result.data.get("dec_unsigned") == encoded
            and isinstance(signed, int)
            and not isinstance(signed, bool)
        ):
            decoded[encoded] = signed
    return decoded


def _safe_calculator_input_grounded(
    expression: str,
    question_text: str,
    *,
    previous_history: Sequence[tuple[ToolCall, ToolResult]] = (),
) -> bool:
    """Check literal grounding and coverage without re-evaluating the expression."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return False
    nodes = list(ast.walk(tree))
    if not any(isinstance(node, ast.BinOp | ast.Call) for node in nodes):
        return False

    requested_ops = {
        operation
        for operation, cue in _ARITHMETIC_OPERATION_CUES.items()
        if re.search(cue, question_text, flags=re.IGNORECASE)
    }
    operations = {type(node.op) for node in nodes if isinstance(node, ast.BinOp)}
    if len(requested_ops) == 1 and requested_ops.isdisjoint(operations):
        return False

    negative_literals = {
        id(node.operand)
        for node in nodes
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
    }
    literals = {
        -node.value if id(node) in negative_literals else node.value
        for node in nodes
        if isinstance(node, ast.Constant)
        and isinstance(node.value, int | float)
        and not isinstance(node.value, bool)
    }
    question_text = _ROUNDING_DIGITS_RE.sub(" ", question_text.replace("−", "-"))
    # Grouped literals are extractable in any answer. Grant new calculator override
    # authority only for explicit operations or operands with a rate/time context.
    if not requested_ops and re.search(_GROUPED_INTEGER, question_text) and not any(
        _UNIT_TABLE[m["unit"]][0] in {"data_rate", "time"}
        for m in _UNIT_QUANTITY_RE.finditer(question_text)
    ):
        return False
    encoded_values = {
        int(value, 0)
        for value in _BITWISE_INT_RE.findall(question_text)
        if value.lower().lstrip("+-").startswith(_BITWISE_BASE_PREFIXES)
    }
    stated = set(_extract_scalar_numbers(question_text)) | encoded_values
    allowed_factors = {
        factor
        for factor, cue in _UNIT_CONVERSION_CONTEXT.items()
        if re.search(cue, question_text, flags=re.IGNORECASE)
    }
    encoded_widths = {
        int(width)
        for width in _BITWISE_WIDTH_RE.findall(question_text)
        if (1 << int(width)) in (literals & allowed_factors)
    }
    # Unused stated operands can indicate the tool computed an intermediate result.
    if bool(stated & literals) and stated <= literals | encoded_widths and (
        literals <= stated | allowed_factors
    ):
        return True

    if not previous_history or not encoded_values:
        return False
    # A prior conversion can ground a direct scaling of its signed result.
    product = tree.body
    if not isinstance(product, ast.BinOp) or not isinstance(product.op, ast.Mult):
        return False
    for operand in (product.left, product.right):
        if isinstance(operand, ast.UnaryOp) and isinstance(operand.op, ast.UAdd | ast.USub):
            operand = operand.operand
        if not isinstance(operand, ast.Constant):
            return False

    widths = {int(width) for width in _BASE_CONVERSION_WIDTH_RE.findall(question_text)}
    if len(widths) != 1 or not any(
        _boundary_phrase_in_text(cue, question_text) for cue in _SIGNED_BASE_CUES
    ):
        return False
    decoded = _signed_base_operands(previous_history, encoded_values, next(iter(widths)))
    if not decoded:
        return False

    # Width describes the encoding and is not an operand once the register is decoded.
    operands_text = _BASE_CONVERSION_WIDTH_RE.sub(" ", question_text)
    stated_scales = set(_extract_scalar_numbers(operands_text))
    converted_values = {decoded.get(value, value) for value in encoded_values}
    return bool(stated_scales) and stated_scales | converted_values == literals


def _bitwise_input_grounded(args: Mapping[str, Any], question_text: str) -> bool:
    """Ground the actual operands and operation used by TL-011."""
    operation = args.get("operation")
    if operation in ("CRC16_MODBUS", "LRC_MODBUS"):
        is_lrc = operation == "LRC_MODBUS"
        cue = _LRC_QUESTION_RE if is_lrc else _CRC_QUESTION_RE
        if cue.search(question_text) is None or "modbus" not in question_text.lower():
            return False
        frame = args.get("hex_bytes")
        if frame is None:
            frame = args.get("operand_a")
        if not isinstance(frame, str):
            return False
        normalized = _HEX_FRAME_SEPARATORS_RE.sub("", frame).lower()
        return len(normalized) >= (2 if is_lrc else 4) and any(
            _HEX_FRAME_SEPARATORS_RE.sub("", candidate.group()).lower() == normalized
            for candidate in _HEX_FRAME_RE.finditer(question_text)
        )

    if operation == "EXTRACT_FIELD":
        bit_width = args.get("bit_width", 16)
        high_bit = args.get("high_bit")
        low_bit = args.get("low_bit")
        if (
            type(bit_width) is not int
            or bit_width not in (8, 16, 32)
            or type(high_bit) is not int
            or type(low_bit) is not int
            or not 0 <= low_bit <= high_bit < bit_width
        ):
            return False
        widths = {int(width) for width in _BITWISE_WIDTH_RE.findall(question_text)}
        if widths and widths != {bit_width}:
            return False
        ranges = {
            (min(int(a), int(b)), max(int(a), int(b)))
            for a, b in _EXTRACT_FIELD_RANGE_RE.findall(question_text)
        }
        if (low_bit, high_bit) not in ranges:
            return False
        try:
            stated = set()
            for value in _BITWISE_INT_RE.findall(question_text.replace("−", "-")):
                base = 0 if value.lower().lstrip("+-").startswith(_BITWISE_BASE_PREFIXES) else 10
                stated.add(int(value, base))
            operand_a = int(re.sub(r"[\s_]+", "", str(args.get("operand_a", ""))), 0)
        except ValueError:
            return False
        return operand_a in stated

    cue = _BITWISE_OPERATION_CUES.get(str(operation))
    if cue is None or not re.search(cue, question_text, flags=re.IGNORECASE):
        return False
    widths = {int(width) for width in _BITWISE_WIDTH_RE.findall(question_text)}
    if widths and widths != {args.get("bit_width", 16)}:
        return False
    if operation in {"PARITY_EVEN", "PARITY_ODD"}:
        raw_arg = re.sub(r"[\s_]+", "", str(args.get("operand_a", "")))
        if re.fullmatch(r"(?:0b)?[01]{4,64}", raw_arg, flags=re.IGNORECASE):
            try:
                stated_bin = {
                    int(val, 2)
                    for val in re.findall(r"\b(?:0b)?([01]{4,64})\b", question_text, flags=re.IGNORECASE)
                }
                if int(raw_arg.lower().removeprefix("0b"), 2) in stated_bin:
                    return True
            except ValueError:
                return False
    try:
        stated = set()
        for value in _BITWISE_INT_RE.findall(question_text.replace("−", "-")):
            base = 0 if value.lower().lstrip("+-").startswith(_BITWISE_BASE_PREFIXES) else 10
            stated.add(int(value, base))
        keys = (
            ("operand_a",)
            if operation in {"NOT", "PARITY_EVEN", "PARITY_ODD"}
            else ("operand_a", "operand_b")
        )
        operands = {int(re.sub(r"[\s_]+", "", str(args.get(key, ""))), 0) for key in keys}
    except ValueError:
        return False
    return operands <= stated


def _rationale_verbatim_tokens(text: str) -> list[str]:
    return re.findall(r"[0-9a-zà-ỹ]+", normalize("NFC", text).lower())


_RATIONALE_GUARD_NEGATION_RE = re.compile(
    r"\b(?:không\s+(?:phải|đúng|chính\s+xác|hợp\s+lệ)|sai|loại|ngoại\s+trừ|incorrect|false|not)\b",
    re.IGNORECASE,
)


def _check_multi_value_safe_calculator(
    *,
    question: QuestionInput,
    ordered_options: Sequence[AnswerOption],
    option_numbers: Mapping[AnswerLabel, list[float]],
    candidate_label: AnswerLabel,
    tool_history: Sequence[tuple[ToolCall, ToolResult]],
    rel_tol: float,
) -> ToolOptionAlignmentResult | None:
    """Align when >=2 grounded safe_calculator results jointly match a single option."""
    q_text = _ROUNDING_DIGITS_RE.sub(" ", question.question_text.replace("−", "-"))
    stated = set(_extract_scalar_numbers(q_text))
    allowed_factors = {
        factor
        for factor, cue in _UNIT_CONVERSION_CONTEXT.items()
        if re.search(cue, q_text, flags=re.IGNORECASE)
    }
    distinct_vals: list[float] = []
    for idx, (call, res) in enumerate(tool_history):
        if (
            call.tool_name != "safe_calculator"
            or res.status != "ok"
            or not isinstance(res.data, dict)
        ):
            continue
        expr = call.arguments.get("expression")
        if not isinstance(expr, str):
            continue
        is_grounded = _safe_calculator_input_grounded(
            expr, question.question_text, previous_history=tool_history[:idx]
        )
        if not is_grounded:
            try:
                tree = ast.parse(expr.strip(), mode="eval")
                lits = {
                    node.value
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Constant)
                    and isinstance(node.value, int | float)
                    and not isinstance(node.value, bool)
                }
                is_grounded = bool(lits & stated) and (lits <= stated | allowed_factors)
            except (SyntaxError, ValueError, RecursionError):
                is_grounded = False
        if not is_grounded:
            continue
        val = _finite_number(res.data.get("result"))
        if val is None:
            continue
        if not any(_numbers_match(val, prev, rel_tol=rel_tol) for prev in distinct_vals):
            distinct_vals.append(val)
    if len(distinct_vals) < 2:
        return None

    joint_matches: list[tuple[AnswerLabel, list[float]]] = []
    ordered_matches: list[tuple[AnswerLabel, list[float]]] = []
    for opt in ordered_options:
        cands = option_numbers.get(opt.label) or []
        if len(cands) < 2:
            continue
        if all(any(_numbers_match(cand, gv, rel_tol=rel_tol) for gv in distinct_vals) for cand in cands):
            matched_distinct = sum(
                1 for gv in distinct_vals if any(_numbers_match(gv, cand, rel_tol=rel_tol) for cand in cands)
            )
            if matched_distinct >= 2:
                joint_matches.append((opt.label, cands))
                if len(cands) == len(distinct_vals) and all(
                    _numbers_match(cands[i], distinct_vals[i], rel_tol=rel_tol)
                    for i in range(len(distinct_vals))
                ):
                    ordered_matches.append((opt.label, cands))
    chosen = joint_matches if len(joint_matches) == 1 else ordered_matches
    if len(chosen) != 1:
        return None
    aligned_label, cands = chosen[0]
    if aligned_label == candidate_label:
        return None
    return ToolOptionAlignmentResult(
        applied=True,
        original_label=candidate_label,
        aligned_label=aligned_label,
        matched_tool="safe_calculator",
        matched_target=", ".join(f"{v:g}" for v in cands),
        reason="multi_value_safe_calculator_alignment",
    )


def _check_verbatim_rationale_guard(
    *,
    ordered_options: Sequence[AnswerOption],
    candidate_label: AnswerLabel,
    rationale: str,
) -> ToolOptionAlignmentResult | None:
    """Repair extreme label slips where rationale quotes one non-selected option verbatim."""
    clean_rat = rationale.strip()
    if not clean_rat or _RATIONALE_GUARD_NEGATION_RE.search(clean_rat):
        return None
    rat_tokens = _rationale_verbatim_tokens(clean_rat)
    if len(rat_tokens) < 6:
        return None
    rat_set = set(rat_tokens)
    scores: dict[AnswerLabel, float] = {}
    lengths: dict[AnswerLabel, int] = {}
    for opt in ordered_options:
        opt_tokens = _rationale_verbatim_tokens(opt.text)
        lengths[opt.label] = len(opt_tokens)
        if not opt_tokens:
            scores[opt.label] = 0.0
            continue
        opt_set = set(opt_tokens)
        union_sz = len(rat_set | opt_set)
        scores[opt.label] = (len(rat_set & opt_set) / union_sz) if union_sz else 0.0

    cand_sim = scores.get(candidate_label, 0.0)
    if cand_sim > 0.55:
        return None
    strong = [
        lbl
        for lbl, sim in scores.items()
        if lbl != candidate_label and lengths.get(lbl, 0) >= 6 and sim >= 0.88
    ]
    if len(strong) != 1:
        return None
    target_lbl = strong[0]
    return ToolOptionAlignmentResult(
        applied=True,
        original_label=candidate_label,
        aligned_label=target_lbl,
        matched_tool="rationale_guard",
        matched_target=target_lbl.value,
        corroborated_by_rationale=True,
        reason="rationale_verbatim_option_alignment",
    )


_HMS_OPERATION_CUES = {
    "bit_stuffing": r"nhồi|stuff|hdlc|chuỗi (?:bit )?gốc",
    "data_efficiency": r"hiệu suất|efficiency",
    "mtbf": r"mtbf|giữa (?:hai|2) (?:lần )?lỗi",
    "parity_hamming": r"parity|chẵn lẻ|hamming|\bhd\b",
    "csma_cd": r"csma[\s/_-]*cd|phát hiện xung đột",
    "csma_ca": r"csma[\s/_-]*ca|tránh xung đột",
    "can_distance_table": r"\bcan\b",
    "propagation_bit_time": r"lan truyền|điện môi|thời gian .{0,20}bit|tốc độ bit|t_?b\b",
    "nyquist_shannon": r"nyquist|shannon|băng thông|dung lượng kênh",
    "rs485_electrical": r"rs[\s-]*485|v_?cm|\bul\b|unit load",
    "mbp_power_budget": r"\bmbp\b|\bfde\b|profibus[- ]pa",
    "frame_bus_timing": r"khung|frame|t_?(?:sl|tt|cycle)|slot|chu kỳ|uart",
}
_HMS_NORMALIZERS = {
    "v_bps": hms_units.normalize_bitrate_bps,
    "capacity_bps": hms_units.normalize_bitrate_bps,
    "length_m": hms_units.normalize_length_m,
    "f_hz": hms_units.normalize_frequency_hz,
    "bandwidth_hz": hms_units.normalize_frequency_hz,
    **dict.fromkeys(("t_sl", "t_sli", "t_overhead", "station_times"), hms_units.normalize_time_s),
    **dict.fromkeys(("v_a", "v_b", "v_os", "v_noise", "v_gpd"), hms_units.normalize_voltage_v),
    **dict.fromkeys(("station_current_ma", "supply_limit_ma", "fde_reserve_ma"),
                    hms_units.normalize_current_ma),
}
_HMS_QUANTITY_RE = re.compile(
    r"(?<![\w.])([+-]?\d+(?:[.,]\d+)*(?:e[+-]?\d+)?)"
    r"(?:\s*([kmg]?(?:b(?:it|yte)?s?/s|bps|hz|baud)|[mcukµμ]?m|[nmuµμ]?s|[kmuµμ]?[va]|db|ul|%))?"
    r"(?!\w|\.\d)", re.IGNORECASE,
)


def _hms_operand_matches(key: str, expected: Any, literal: str, unit: str | None) -> bool:
    """Compare in the parameter's unit, so e.g. 1 MB/s cannot ground 1 Mbit/s."""
    try:
        convert = _HMS_NORMALIZERS.get(key)
        if convert:
            return math.isclose(convert(expected), convert(literal, unit))
        if unit and not (
            (key == "snr_db" and unit.lower() == "db")
            or (key == "unit_loads" and unit.lower() == "ul")
            or (key in {"p", "r_ber"} and unit == "%")
        ):
            return False
        actual = hms_units.parse_number_str(literal)
        return actual is not None and math.isclose(float(expected), actual / (100 if unit == "%" else 1))
    except (OverflowError, TypeError, ValueError):
        return False


def _hms_option_numbers(
    text: str, data: Mapping[str, Any], fallback: Sequence[float],
) -> Sequence[float]:
    """Compare an explicit measurement in the same units as the formula output."""
    unit = data.get("unit")
    converter = {
        "m": hms_units.normalize_length_m,
        "s": hms_units.normalize_time_s,
        "bps": hms_units.normalize_bitrate_bps,
        "V": hms_units.normalize_voltage_v,
        "mA": hms_units.normalize_current_ma,
    }.get(unit)
    quantities = _HMS_QUANTITY_RE.findall(_REFERENCE_RE.sub(" ", normalize("NFC", text)))
    if not any(suffix for _, suffix in quantities):
        return fallback
    if len(quantities) != 1:
        return ()
    literal, suffix = quantities[0]
    if unit == "ratio" and suffix == "%":
        value = hms_units.parse_number_str(literal)
        return (value / 100,) if value is not None else ()
    if converter is None:
        return fallback if not unit or suffix.lower() == str(unit).lower() else ()
    try:
        return (converter(literal, suffix),)
    except (TypeError, ValueError, OverflowError):
        return ()


def _hms_input_grounded(call: ToolCall, stem: str, result_op: str | None = None) -> bool:
    """Require the operation and non-default operands in the stem, never in options."""
    try:
        params = _HMS_INPUTS[call.tool_name].model_validate(call.arguments)
    except (ValueError, TypeError, OverflowError):
        return False
    if result_op is not None and result_op != params.operation:
        return False
    stem = _REFERENCE_RE.sub(" ", normalize("NFC", stem))
    if not re.search(_HMS_OPERATION_CUES[params.operation], stem, re.IGNORECASE):
        return False
    if params.operation == "bit_stuffing":
        standard = "CAN" if re.search(r"\bCAN\b", stem, re.IGNORECASE) else "HDLC"
        return bool(params.bits and params.standard == standard and any(
            re.sub(r"[\s_]", "", match) == params.bits
            for match in re.findall(r"\b(?:0b)?([01]+(?:[ _]+[01]+)*)\b", stem, re.IGNORECASE)
        ))

    args = params.model_dump(exclude_defaults=True, exclude_none=True)
    checked = False
    if mbp_type := args.pop("mbp_type", None):
        roman = mbp_type.removeprefix("type_")
        arabic = {"i": 1, "ii": 2, "iii": 3, "iv": 4}.get(roman)
        if not arabic or not re.search(
            rf"\b(?:type|loại|kiểu|mbp)[ _-]*(?:{roman}|{arabic})\b", stem, re.IGNORECASE
        ):
            return False
        checked = True
    # Normalise compact matrix dimensions and the fractional RS-485 UL notation.
    stem = re.sub(r"\bRS[\s-]*485\b", " ", stem, flags=re.IGNORECASE)
    stem = re.sub(r"(?<=\d)[xX×](?=\d)", " ", stem)
    stem = re.sub(r"\b1\s*/\s*([248])\b", lambda m: str(1 / int(m[1])), stem)
    stem = re.sub(r"\b10\s*\^\s*([+-]?\d+)\b", r"1e\1", stem)
    operands = _HMS_QUANTITY_RE.findall(_IPV4_RE.sub(" ", stem))
    for key, val in args.items():
        if key in {"operation", "sub_mode", "scheme", "frame_type"}:
            continue
        for expected in val if isinstance(val, list) else [val]:
            for index, (literal, unit) in enumerate(operands):
                if _hms_operand_matches(key, expected, literal, unit or None):
                    operands.pop(index)
                    checked = True
                    break
            else:
                return False
    return checked


def _tool_input_grounded_in_question(
    call: ToolCall,
    question_text: str,
    *,
    previous_history: Sequence[tuple[ToolCall, ToolResult]] = (),
) -> bool:
    """Verify key tool arguments appear in ``question_text`` before authoritative override."""
    name = call.tool_name
    q_lower = question_text.lower()
    args = call.arguments or {}

    if name in _HMS_INPUTS:
        return _hms_input_grounded(call, question_text)
    if name == "calculate_subnet":
        cidr = str(args.get("cidr", "")).strip().lower()
        return bool(cidr and cidr in q_lower)
    if name == "modbus_decoder":
        frame_norm = re.sub(r"(?:0x|\s+)", "", str(args.get("frame_hex", "")).lower())
        q_norm = re.sub(r"(?:0x|\s+)", "", q_lower)
        return bool(len(frame_norm) >= 4 and frame_norm in q_norm)
    if name == "convert_number_base":
        val = str(args.get("value", "")).strip().lower()
        return bool(val and val in q_lower)
    if name == "check_same_subnet":
        ip_a = str(args.get("ip_a", "")).strip().lower()
        ip_b = str(args.get("ip_b", "")).strip().lower()
        return bool((ip_a and ip_a in q_lower) or (ip_b and ip_b in q_lower))
    if name == "safe_calculator":
        expression = args.get("expression")
        return isinstance(expression, str) and _safe_calculator_input_grounded(
            expression, question_text, previous_history=previous_history
        )
    if name == "bitwise_calculator":
        return _bitwise_input_grounded(args, question_text)
    if name in {"plc_logic_evaluator", "electrical_calculator"}:
        q_nums = _extract_scalar_numbers(question_text)
        checked_any = False
        for key, val in args.items():
            if isinstance(val, bool) or val is None:
                continue
            if isinstance(val, int | float):
                checked_any = True
                if not any(
                    _numbers_match(float(val), qn, rel_tol=DEFAULT_NUMERIC_REL_TOL)
                    for qn in q_nums
                ):
                    return False
            elif isinstance(val, str):
                s = val.strip().lower()
                if key in {"expression", "a", "b", "value", "hex_value", "inputs"} and s:
                    checked_any = True
                    if s not in q_lower:
                        return False
        return checked_any
    return False


def _rationale_supports_candidate(
    candidate_text: str,
    aligned_text: str,
    candidate_numbers: Sequence[float],
    aligned_numbers: Sequence[float],
    rationale: str,
    rationale_numbers: Sequence[float],
    *,
    rel_tol: float,
) -> bool:
    """Require rationale evidence specific to the existing option."""
    if any(
        _numbers_match(value, number, rel_tol=rel_tol)
        and all(abs(value - number) < abs(other - number) for other in aligned_numbers)
        for value in candidate_numbers
        for number in rationale_numbers
    ):
        return True
    distinctive_strings = _IPV4_RE.findall(candidate_text) + _HEX_RE.findall(candidate_text)
    if not candidate_numbers:
        distinctive_strings.append(candidate_text)
    return any(
        not _boundary_phrase_in_text(value, aligned_text)
        and _boundary_phrase_in_text(value, rationale)
        for value in distinctive_strings
    )


def _rationale_derives_candidate_from_tool_result(
    rationale: str, tool_value: float | None, candidate_numbers: Sequence[float],
) -> bool:
    """Check a complete arithmetic equality that uses the tool result as an operand."""
    if tool_value is None or len(candidate_numbers) != 1:
        return False
    candidate = candidate_numbers[0]
    if math.isclose(tool_value, candidate):
        return False

    arithmetic_operators = (*_RATIONALE_BINARY_OPERATORS, "^")
    for step in _RATIONALE_BINARY_STEP_RE.finditer(rationale):
        # A matched fragment of a longer expression cannot prove the follow-up step.
        if rationale[: step.start()].rstrip().endswith(arithmetic_operators) or (
            rationale[step.end() :].lstrip().startswith((*arithmetic_operators, "="))
        ):
            continue
        try:
            measured = _MEASUREMENT_AFTER_RE.match(rationale, step.end()) is not None
            left, right, stated = (
                float(_normalize_scalar_literal(text, measured=measured))
                for text in step.group("left", "right", "result")
            )
            if (
                tool_value in (left, right)
                and math.isfinite(left)
                and math.isfinite(right)
                and math.isclose(stated, candidate)
                and math.isclose(_RATIONALE_BINARY_OPERATORS[step["op"]](left, right), stated)
            ):
                return True
        except (ValueError, ZeroDivisionError):
            continue
    return False


_REPEATER_COUNT_QUESTION_RE = re.compile(
    r"\b(?:tính\s+số|bao\s+nhiêu)\s+bộ\s+lặp\b", re.IGNORECASE
)
_SEGMENT_COUNT_BINDING_RE = re.compile(
    r"\bsố\s+đoạn(?:\s+tối\s+thiểu)?\s*(?:bằng|=)\s*"
    rf"(?P<expression>ceil\s*\([^()]+\))\s*=\s*(?P<count>\d+){_SCALAR_RIGHT_BOUNDARY}"
    r"(?=\s*(?:[.;\n]|$))",
    re.IGNORECASE,
)
_NAMED_REPEATER_STEP_RE = re.compile(
    r"\bsố\s+bộ\s+lặp(?:\s+tối\s+thiểu)?\s*(?:bằng|=)\s*"
    rf"số\s+đoạn\s*[−-]\s*1\s*=\s*(?P<count>\d+){_SCALAR_RIGHT_BOUNDARY}(?:\s+bộ)?"
    r"(?=\s*(?:[.;\n]|$))",
    re.IGNORECASE,
)


def _rationale_derives_repeater_count(
    question_text: str,
    rationale: str,
    expression: object,
    segment_count: float | None,
    candidate_numbers: Sequence[float],
) -> bool:
    """Resolve a named segment count only when bound to the actual calculator expression."""
    if (
        not _REPEATER_COUNT_QUESTION_RE.search(question_text)
        or not isinstance(expression, str)
        or segment_count is None
        or segment_count < 1
        or len(candidate_numbers) != 1
    ):
        return False
    bindings = list(_SEGMENT_COUNT_BINDING_RE.finditer(rationale))
    steps = list(_NAMED_REPEATER_STEP_RE.finditer(rationale))
    if len(bindings) != 1 or len(steps) != 1:
        return False
    binding, step = bindings[0], steps[0]
    return (
        binding.end() < step.start()
        and "".join(binding["expression"].split()) == "".join(expression.split())
        and float(binding["count"]) == segment_count
        and float(step["count"]) == segment_count - 1 == candidate_numbers[0]
    )


def align_answer_with_tool_outputs(
    *,
    question: QuestionInput,
    candidate_label: AnswerLabel | None,
    tool_history: Sequence[tuple[ToolCall, ToolResult]],
    rationale: str = "",
    rel_tol: float = DEFAULT_NUMERIC_REL_TOL,
) -> ToolOptionAlignmentResult:
    """Detect and repair single-choice letter slips against verified deterministic tool outputs."""
    if question.question_type != QuestionType.SINGLE_CHOICE:
        return ToolOptionAlignmentResult(
            applied=False,
            original_label=candidate_label,
            aligned_label=candidate_label,
            reason="not_single_choice",
        )
    if candidate_label is None:
        return ToolOptionAlignmentResult(
            applied=False,
            original_label=None,
            aligned_label=None,
            reason="no_candidate",
        )
    if not tool_history:
        return ToolOptionAlignmentResult(
            applied=False,
            original_label=candidate_label,
            aligned_label=candidate_label,
            reason="no_tool_history",
        )
    if _has_option_negation_question_cue(question.question_text):
        return ToolOptionAlignmentResult(
            applied=False,
            original_label=candidate_label,
            aligned_label=candidate_label,
            reason="negation_question_guarded",
        )

    ordered_options = sorted(question.options, key=lambda opt: opt.label.value)
    if len(ordered_options) < 2:
        return ToolOptionAlignmentResult(
            applied=False,
            original_label=candidate_label,
            aligned_label=candidate_label,
            reason="insufficient_options",
        )

    crc = _crc_polynomial_alignment(question, tool_history, candidate_label)
    if crc is not None:
        return crc

    option_numbers: dict[AnswerLabel, list[float]] = {
        opt.label: _extract_scalar_numbers(opt.text) for opt in ordered_options
    }
    option_texts = {opt.label: opt.text for opt in ordered_options}
    any_ms_option = any("ms" in opt.text.lower() for opt in ordered_options)
    req_time_match = _REQUESTED_DURATION_UNIT_RE.search(question.question_text.lower())
    req_time_scale = _UNIT_TABLE[req_time_match[1]][1] if req_time_match else None
    rationale_numbers = _extract_scalar_numbers(rationale) if rationale else []
    saw_uncorroborated_mismatch = False
    preserved_rationale_candidate = False

    for index in reversed(range(len(tool_history))):
        call, res = tool_history[index]
        if (
            res.status != "ok"
            or not isinstance(res.data, dict)
            or call.tool_name in _NON_COMPUTATIONAL_TOOLS
        ):
            continue

        if call.tool_name in _HMS_INPUTS and not _hms_input_grounded(
            call, question.question_text, res.data.get("operation")
        ):
            continue
        str_targets, num_targets, bool_target, explicit_cue = _extract_tool_targets_detailed(
            question, call, res.data
        )
        unit_values: dict[str, float] | None = None
        if call.tool_name == "unit_converter":
            source_unit = res.data.get("from_unit", call.arguments.get("from_unit"))
            unit_values = _unit_conversions(
                res.data,
                from_unit=source_unit if isinstance(source_unit, str) else None,
                include_primary=True,
            )
            if not unit_values:
                continue
        if not str_targets and not num_targets and bool_target is None and unit_values is None:
            continue

        matched_map: dict[AnswerLabel, list[tuple[str, float | None]]] = {}
        for opt in ordered_options:
            matches_for_opt: list[tuple[str, float | None]] = []
            for target_str in str_targets:
                if _boundary_phrase_in_text(target_str, opt.text):
                    matches_for_opt.append((target_str, None))
            opt_nums = (
                ()
                if call.tool_name == "convert_number_base" and _option_has_physical_unit(opt.text)
                else option_numbers[opt.label]
            )
            if call.tool_name == "safe_calculator" and req_time_scale is not None:
                opt_time_scales = {
                    _UNIT_TABLE[m["unit"]][1]
                    for m in _UNIT_QUANTITY_RE.finditer(opt.text)
                    if _UNIT_TABLE[m["unit"]][0] == "time"
                }
                if opt_time_scales and req_time_scale not in opt_time_scales:
                    opt_nums = ()
            option_targets = num_targets
            if call.tool_name in _HMS_INPUTS:
                opt_nums = _hms_option_numbers(opt.text, res.data, opt_nums)
            if unit_values is not None:
                quantity = _parse_unit_option(opt.text)
                if quantity is not None:
                    value, unit = quantity
                    opt_nums = (value,)
                    option_targets = [unit_values[unit]] if unit in unit_values else []
                elif re.fullmatch(_UNIT_SCALAR, opt.text.strip()) is None:
                    # Preserve legacy unitless scalars while rejecting unsupported unit text.
                    opt_nums = ()
            for target_num in option_targets:
                if any(
                    _numbers_match(target_num, cand_num, rel_tol=rel_tol)
                    for cand_num in opt_nums
                ):
                    matches_for_opt.append((f"{target_num:g}", float(target_num)))
            if bool_target is not None:
                has_aff = bool(_AFFIRMATIVE_RE.search(opt.text))
                has_neg = bool(_NEGATIVE_OPT_RE.search(opt.text))
                if (bool_target and has_aff and not has_neg) or (
                    (not bool_target) and has_neg and not has_aff
                ):
                    matches_for_opt.append((str(bool_target), None))
            if matches_for_opt:
                matched_map[opt.label] = matches_for_opt

        # Guarded ms scaling fallback for safe_calculator (e.g. 0.024 s -> 24 ms)
        if not matched_map and call.tool_name == "safe_calculator" and any_ms_option:
            for opt in ordered_options:
                if "ms" not in opt.text.lower():
                    continue
                opt_nums = option_numbers[opt.label]
                for target_num in num_targets:
                    if 0.0 < target_num < 1.0:
                        scaled_ms = target_num * 1000.0
                        if any(
                            _numbers_match(scaled_ms, cand_num, rel_tol=rel_tol)
                            for cand_num in opt_nums
                        ):
                            matched_map.setdefault(opt.label, []).append(
                                (f"{scaled_ms:g} ms", float(scaled_ms))
                            )

        if len(matched_map) == 1:
            aligned_label, targets = next(iter(matched_map.items()))
            target_disp, target_num_val = targets[0]
        elif len(matched_map) > 1 and call.tool_name in _NUMERIC_ALIGNMENT_TOOLS:
            target_unit = None if unit_values else res.data.get("to_unit") or res.data.get("unit")
            best_match = _resolve_best_numeric_match(
                option_texts,
                matched_map,
                target_unit=target_unit if isinstance(target_unit, str) else None,
            )
            if best_match is None:
                continue
            aligned_label, (target_disp, target_num_val) = best_match
        else:
            continue

        if aligned_label == candidate_label:
            return ToolOptionAlignmentResult(
                applied=False,
                original_label=candidate_label,
                aligned_label=aligned_label,
                matched_tool=call.tool_name,
                matched_target=target_disp,
                reason="already_aligned",
            )

        corroborated = False
        if rationale:
            if target_num_val is not None:
                evidence = rationale_numbers
                quantity = _parse_unit_option(option_texts[aligned_label].removesuffix("."))
                if (
                    call.tool_name == "safe_calculator" and quantity is not None
                    and _UNIT_TABLE[quantity[1]][0] == "time"
                ):
                    evidence = _extract_scalar_numbers(rationale, compatible_unit=quantity[1])
                corroborated = any(
                    _numbers_match(target_num_val, rn, rel_tol=rel_tol)
                    for rn in evidence
                )
            elif target_disp:
                corroborated = _boundary_phrase_in_text(target_disp, rationale)

        authoritative = explicit_cue and _tool_input_grounded_in_question(
            call, question.question_text, previous_history=tool_history[:index]
        )
        candidate_numbers: Sequence[float] = option_numbers.get(candidate_label) or ()
        uses_intermediate_result = False
        if authoritative and call.tool_name == "safe_calculator":
            tool_value = _finite_number(res.data.get("result"))
            uses_intermediate_result = _rationale_derives_candidate_from_tool_result(
                rationale, tool_value, candidate_numbers
            ) or _rationale_derives_repeater_count(
                question.question_text, rationale, call.arguments.get("expression"),
                tool_value, candidate_numbers,
            )
        if uses_intermediate_result or (
            corroborated
            and not authoritative
            and _rationale_supports_candidate(
                option_texts.get(candidate_label, ""),
                option_texts[aligned_label],
                candidate_numbers,
                option_numbers[aligned_label],
                rationale,
                rationale_numbers,
                rel_tol=rel_tol,
            )
        ):
            preserved_rationale_candidate = True
            continue
        if corroborated or authoritative:
            return ToolOptionAlignmentResult(
                applied=True,
                original_label=candidate_label,
                aligned_label=aligned_label,
                matched_tool=call.tool_name,
                matched_target=target_disp,
                corroborated_by_rationale=corroborated,
                reason=(
                    "rationale_corroborated_tool_alignment"
                    if corroborated
                    else "authoritative_tool_alignment"
                ),
            )
        saw_uncorroborated_mismatch = True

    joint_res = _check_multi_value_safe_calculator(
        question=question,
        ordered_options=ordered_options,
        option_numbers=option_numbers,
        candidate_label=candidate_label,
        tool_history=tool_history,
        rel_tol=rel_tol,
    )
    if joint_res is not None:
        return joint_res

    verbatim_res = _check_verbatim_rationale_guard(
        ordered_options=ordered_options,
        candidate_label=candidate_label,
        rationale=rationale,
    )
    if verbatim_res is not None:
        return verbatim_res

    return ToolOptionAlignmentResult(
        applied=False,
        original_label=candidate_label,
        aligned_label=candidate_label,
        reason=(
            "rationale_supported_candidate_preserved"
            if preserved_rationale_candidate
            else "uncorroborated_tool_mismatch"
            if saw_uncorroborated_mismatch
            else "no_alignment_needed"
        ),
    )


class DecisionFusionEngine:
    """Evidence- and tool-weighted multi-signal fusion engine computing ``S(a)`` (TDD §10.2)."""

    def __init__(
        self,
        config: DecisionFusionConfig | None = None,
        *,
        reranker: CrossEncoderScorer | None = None,
    ) -> None:
        self.config = config or DecisionFusionConfig()
        self.reranker = reranker

    @classmethod
    def from_verifier_config(
        cls,
        ver_cfg: VerifierConfig,
        *,
        reranker: CrossEncoderScorer | None = None,
    ) -> DecisionFusionEngine:
        """Construct ``DecisionFusionEngine`` directly from ``AppConfig.verifier``."""
        return cls(
            config=DecisionFusionConfig.from_verifier_config(ver_cfg),
            reranker=reranker,
        )

    def effective_weights(
        self,
        *,
        has_verifier: bool,
        has_evidence: bool,
        has_tool: bool,
    ) -> dict[str, float]:
        """Compute active weights renormalized to sum strictly to ``1.0`` (TDD §10.2)."""
        raw = {
            "alpha": self.config.alpha,
            "beta": self.config.beta if has_verifier else 0.0,
            "gamma": self.config.gamma if has_evidence else 0.0,
            "delta": self.config.delta if has_tool else 0.0,
        }
        total = sum(raw.values())
        return {key: val / total for key, val in raw.items()}

    def fuse_components(
        self,
        valid_labels: Sequence[AnswerLabel],
        *,
        main_probs: Mapping[AnswerLabel, float],
        verifier_probs: Mapping[AnswerLabel, float] | None = None,
        evidence_scores: Mapping[AnswerLabel, float] | None = None,
        tool_scores: Mapping[AnswerLabel, float] | None = None,
    ) -> tuple[dict[AnswerLabel, float], dict[str, float]]:
        """Pure combination of precomputed component distributions into ``S(a)``.

        Absent components (``None``) are dropped and the remaining weights renormalized to
        sum to ``1.0``. Shared by the runtime engine and the dev-only offline weight tuner
        (``scripts/tune_fusion_dev.py``) so both use the identical formula.
        """
        weights = self.effective_weights(
            has_verifier=verifier_probs is not None,
            has_evidence=evidence_scores is not None,
            has_tool=tool_scores is not None,
        )
        scores: dict[AnswerLabel, float] = {}
        for lbl in valid_labels:
            total = weights["alpha"] * float(main_probs[lbl])
            if verifier_probs is not None:
                total += weights["beta"] * float(verifier_probs[lbl])
            if evidence_scores is not None:
                total += weights["gamma"] * float(evidence_scores[lbl])
            if tool_scores is not None:
                total += weights["delta"] * float(tool_scores[lbl])
            scores[lbl] = round(min(1.0, max(0.0, total)), 6)
        return scores, weights

    def compute_scores_with_details(
        self,
        question: QuestionInput,
        main_probs: Mapping[AnswerLabel, float],
        ver_result: VerificationResult | None = None,
        evidences: Sequence[Evidence] = (),
        tool_history: Sequence[tuple[ToolCall, ToolResult]] = (),
    ) -> DecisionFusionBreakdown:
        """Compute ``S(a)`` along with normalized component distributions and weights."""
        valid_labels = sorted((opt.label for opt in question.options), key=lambda lbl: lbl.value)
        if not valid_labels:
            raise ValueError("QuestionInput must declare at least one option")

        norm_main = _normalize_distribution(main_probs, valid_labels)
        if norm_main is None:
            uniform = 1.0 / len(valid_labels)
            norm_main = {lbl: uniform for lbl in valid_labels}

        norm_ver: dict[AnswerLabel, float] | None = None
        if (
            ver_result is not None
            and ver_result.triggered
            and ver_result.verdict not in {"SKIPPED", "ERROR"}
            and ver_result.verifier_option_probs
        ):
            norm_ver = _normalize_distribution(ver_result.verifier_option_probs, valid_labels)

        ev_scores = compute_evidence_support(
            question,
            evidences,
            reranker=self.reranker,
            flat_epsilon=self.config.evidence_flat_epsilon,
            softmax_temp=self.config.evidence_softmax_temp,
        )
        tool_scores = compute_tool_consistency(
            question,
            tool_history,
            rel_tol=self.config.numeric_rel_tol,
        )

        scores, weights = self.fuse_components(
            valid_labels,
            main_probs=norm_main,
            verifier_probs=norm_ver,
            evidence_scores=ev_scores,
            tool_scores=tool_scores,
        )

        return DecisionFusionBreakdown(
            fusion_scores=scores,
            effective_weights=weights,
            main_probs=norm_main,
            verifier_probs=norm_ver,
            evidence_scores=ev_scores,
            tool_scores=tool_scores,
        )

    def compute_scores(
        self,
        question: QuestionInput,
        main_probs: Mapping[AnswerLabel, float],
        ver_result: VerificationResult | None = None,
        evidences: Sequence[Evidence] = (),
        tool_history: Sequence[tuple[ToolCall, ToolResult]] = (),
    ) -> dict[AnswerLabel, float]:
        """Compute final decision fusion scores ``S(a) in [0, 1]`` for every option."""
        return self.compute_scores_with_details(
            question=question,
            main_probs=main_probs,
            ver_result=ver_result,
            evidences=evidences,
            tool_history=tool_history,
        ).fusion_scores

    def fuse_answer_set(
        self,
        *,
        question: QuestionInput,
        main_candidates: Sequence[AnswerLabel],
        main_probs: Mapping[AnswerLabel, float],
        ver_result: VerificationResult | None = None,
        evidences: Sequence[Evidence] = (),
        tool_history: Sequence[tuple[ToolCall, ToolResult]] = (),
        membership_threshold: float = 0.50,
    ) -> tuple[list[AnswerLabel], dict[AnswerLabel, float]]:
        """Apply Decision Fusion at the label-set level for ``multi_choice`` (S2-03).

        - For ``SINGLE_CHOICE`` / ``TRUE_FALSE``: delegates directly to ``compute_scores``
          and selects ``argmax S(a)`` (zero regression).
        - For ``MULTI_CHOICE``: builds per-label membership probabilities in ``[0, 1]`` from
          Main candidates/probs, Verifier ``independent_answers``/probs, Evidence support
          ``E(a)``, and Tool consistency ``T(a)``, then combines them with renormalized
          ``(alpha, beta, gamma, delta)`` (preserving ``alpha > beta``). Supports all 4
          set operations: keep, add, drop, and replace while guaranteeing a non-empty
          canonical sorted label set.
        """
        valid_labels = sorted((opt.label for opt in question.options), key=lambda lbl: lbl.value)
        if not valid_labels:
            raise ValueError("QuestionInput must declare at least one option")

        if question.question_type != QuestionType.MULTI_CHOICE:
            scores = self.compute_scores(
                question=question,
                main_probs=main_probs,
                ver_result=ver_result,
                evidences=evidences,
                tool_history=tool_history,
            )
            best = min(scores.keys(), key=lambda lbl: (-scores[lbl], lbl.value))
            return [best], scores

        main_set = set(canonicalize_answer_labels(main_candidates))
        norm_main = _normalize_distribution(main_probs, valid_labels) or {
            lbl: (1.0 / len(valid_labels)) for lbl in valid_labels
        }
        # Main membership in [0, 1] modulated by actual Main confidence:
        # confident Main stays dominant (alpha > beta); uncertain Main can be refined
        # when Verifier + Evidence/Tool agree.
        main_member: dict[AnswerLabel, float] = {}
        for lbl in valid_labels:
            p = min(1.0, max(0.0, float(norm_main[lbl])))
            if lbl in main_set:
                main_member[lbl] = round(min(1.0, 0.35 + p), 6)
            else:
                main_member[lbl] = round(p, 6)

        ver_member: dict[AnswerLabel, float] | None = None
        if (
            ver_result is not None
            and ver_result.triggered
            and ver_result.verdict not in {"SKIPPED", "ERROR"}
            and (ver_result.independent_answers or ver_result.independent_answer is not None)
        ):
            ver_set = set(
                canonicalize_answer_labels(
                    ver_result.independent_answers
                    if ver_result.independent_answers
                    else [ver_result.independent_answer]  # type: ignore[list-item]
                )
            )
            norm_ver = _normalize_distribution(ver_result.verifier_option_probs, valid_labels)
            max_ver = max(norm_ver.values()) if norm_ver else 1.0
            max_ver = max_ver or 1.0
            ver_member = {}
            for lbl in valid_labels:
                if lbl in ver_set:
                    rel_v = (norm_ver[lbl] / max_ver) if norm_ver else 1.0
                    ver_member[lbl] = round(0.80 + 0.20 * min(1.0, rel_v), 6)
                else:
                    ver_member[lbl] = 0.0

        ev_raw = compute_evidence_support(
            question,
            evidences,
            reranker=self.reranker,
            flat_epsilon=self.config.evidence_flat_epsilon,
            softmax_temp=self.config.evidence_softmax_temp,
        )
        ev_member: dict[AnswerLabel, float] | None = None
        if ev_raw is not None:
            max_ev = max(ev_raw.values()) or 1.0
            ev_member = {lbl: round(ev_raw[lbl] / max_ev, 6) for lbl in valid_labels}

        tool_raw = compute_tool_consistency(
            question,
            tool_history,
            rel_tol=self.config.numeric_rel_tol,
        )
        tool_member: dict[AnswerLabel, float] | None = None
        if tool_raw is not None:
            max_t = max(tool_raw.values()) or 1.0
            tool_member = {lbl: round(tool_raw[lbl] / max_t, 6) for lbl in valid_labels}

        set_scores, _ = self.fuse_components(
            valid_labels,
            main_probs=main_member,
            verifier_probs=ver_member,
            evidence_scores=ev_member,
            tool_scores=tool_member,
        )
        selected = canonicalize_answer_labels(
            [lbl for lbl in valid_labels if set_scores[lbl] >= membership_threshold]
        )
        if not selected:
            best = min(valid_labels, key=lambda lbl: (-set_scores[lbl], lbl.value))
            selected = [best]
        return selected, set_scores
