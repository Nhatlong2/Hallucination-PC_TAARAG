"""Strict, deterministic check for single-choice propagation-delay/bit-period ratios."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from unicodedata import normalize

from src.contracts.models import AnswerLabel, Evidence, QuestionInput, QuestionType
from src.contracts.question_cues import has_option_negation_question_cue
from src.tools.hms_formulas.units import normalize_bitrate_bps

_C_M_PER_S = Decimal(300_000_000)
_MICROSECONDS = Decimal(1_000_000)
_RATIO_FORMULA = re.compile(
    r"\b(?:t_?s\s*/\s*t_?b|(?:tỷ|tỉ)\s+số\b"
    r"(?:(?!chu\s+kỳ).){0,80}thời\s+gian\s+lan\s+truyền"
    r".{0,100}chu\s+kỳ\s+(?:của\s+)?(?:(?:một|1)\s+)?bit)\b"
)
_RATIO_ASK_PREFIX = re.compile(r"\b(?:tính|xác\s+định)\s+(?:(?:tỷ|tỉ)\s+số\s+)?$")
_RATIO_ASK_SUFFIX = re.compile(r"\s*(?:\(t_?b\)\s*)?(?:(?:là|bằng)\s+)?bao\s+nhiêu\b")
_ROUND_TRIP = re.compile(r"\b(?:khứ\s+hồi|đi\s*[-–—]\s*về|đi\s+và\s+về)\b")
_ONE_WAY = re.compile(r"\b(?:một|1)\s+chiều\b")
_UNSUPPORTED = re.compile(
    r"\b(?:ngoại\s+trừ|(?<!chân\s)không\s+(?:đúng|chính\s+xác|bằng|phải|khớp)|"
    r"(?:phát\s+biểu|giá\s+trị|đáp\s+án|phương\s+án)\s+(?:nào\s+)?sai|"
    r"nhiều\s+đáp\s+án|nhiều\s+tuyến|nhiều\s+đoạn|trễ\s+xử\s+lý)\b"
)
_DISTANCE_CUE = re.compile(r"\b(?:dài|chiều\s+dài|khoảng\s+cách)\b")
_MATERIAL = re.compile(r"\bpoly(?:eth|et)ylen(?:e)?\b")
_EXACT_CUE = re.compile(r"\b(?:không\s+làm\s+tròn|tính\s+chính\s+xác)\b")
_NUMBER = r"(?:[1-9]\d{0,2}(?:[ .]\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)(?:e[+-]?\d+)?"
_QUANTITY = rf"(?<![\w.,+−-])({_NUMBER})\s*"
_LENGTH = re.compile(_QUANTITY + r"(km|m)(?![\w/])")
_RATE = re.compile(
    rf"(?<![\w.,+−-])([1-9]\d{{0,2}}(?:,\d{{3}})+|{_NUMBER})\s*"
    r"([gmk]?(?:bits?|bytes?|b)/s|[gmk]?bps)\b", re.IGNORECASE,
)
_SPEED = re.compile(_QUANTITY + r"(km/s|m/s)\b")
_VACUUM_SPEED_CUE = re.compile(
    r"(?:\bc\s*=|\b(?:vận\s+tốc|tốc\s+độ)\s+ánh\s+sáng(?:\s+trong\s+chân\s+không)?"
    r"\s*(?:là|bằng|=)?)\s*$"
)
_CABLE_SPEED_CUE = re.compile(
    r"\b(?:vận\s+tốc|tốc\s+độ\s+lan\s+truyền)\b[^,;]{0,45}$"
)
_PERMITTIVITY = re.compile(
    rf"(?:ε(?:\s*_?r)?|hằng\s+số\s+điện\s+môi)\s*(?:=|là)\s*({_NUMBER})(?!\w|[.,]\d)"
)
_SOURCE_MATERIAL_EPSILON = re.compile(
    _MATERIAL.pattern + r"\s*(?:\(pe\)\s*)?(?:với\s+hằng\s+số\s+điện\s+môi\s+|\(\s*)?"
    + _PERMITTIVITY.pattern
)
_SOURCE_RATE = re.compile(
    r"\bt_?s\s*\(giây\)\s*=\s*l\s*\(mét\)\s*/\s*(" + _NUMBER + r")(?!\w|[.,]\d)"
)
_DISPLAY_NUMBER = r"\d{1,12}(?:[.,]\d{1,6})?"
_OPTION = re.compile(
    rf"(?:t_?s\s*/\s*t_?b\s*=\s*)?(?P<ratio>{_DISPLAY_NUMBER})"
    rf"(?:\s*\(\s*(?:nghĩa\s+là\s+)?t_?s\s*=\s*(?P<ts>{_DISPLAY_NUMBER})"
    rf"\s*(?P<ts_unit>μs|us|ms|ns|s)\s*(?:và|,|;)\s*t_?b\s*=\s*"
    rf"(?P<tb>{_DISPLAY_NUMBER})\s*(?P<tb_unit>μs|us|ms|ns|s)\s*\))?"
)
_TIME_TO_US = {
    "s": _MICROSECONDS,
    "ms": Decimal(1000),
    "μs": Decimal(1),
    "us": Decimal(1),
    "ns": Decimal("0.001"),
}


def _normalized(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split())


def _read_quantity(literal: str) -> Decimal:
    whole, exponent_marker, exponent = literal.lower().partition("e")
    if re.fullmatch(r"[1-9]\d{0,2}(?:[ .]\d{3})+(?:,\d+)?", whole):
        whole = whole.replace(".", "").replace(" ", "")
    value = Decimal(whole.replace(",", ".") + exponent_marker + exponent)
    if not Decimal("0.000001") <= value <= Decimal(10**12):
        raise ValueError("Unsupported quantity magnitude")
    return value


def _one_quantity(pattern: re.Pattern[str], text: str) -> tuple[Decimal, str] | None:
    matches = tuple(pattern.finditer(text))
    if len(matches) != 1:
        return None
    literal, unit = matches[0].groups()
    # The rate uses the same thousands grouping as UART. Do not reinterpret
    # lengths, times or answer choices displayed to three decimal places.
    if pattern is _RATE and re.fullmatch(r"[1-9]\d{0,2}(?:,\d{3})+", literal):
        literal = literal.replace(",", "")
    return _read_quantity(literal), unit


def _decimal(literal: str) -> Decimal:
    return Decimal(literal.replace(",", "."))


def _matches_display(value: Decimal, literal: str, factor: Decimal = Decimal(1)) -> bool:
    displayed = _decimal(literal)
    return (value / factor).quantize(
        Decimal(1).scaleb(displayed.as_tuple().exponent), rounding=ROUND_HALF_UP
    ) == displayed


def _display(value: Decimal) -> str:
    rounded = value.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)
    return format(rounded.normalize(), "f").replace(".", ",")


def _textbook_speed(
    evidences: Sequence[Evidence], epsilon: Decimal, physical_speed: Decimal
) -> tuple[Decimal, str] | None:
    grounded: dict[Decimal, str] = {}
    for evidence in evidences:
        if evidence.retrieval_channel != "mandatory_hybrid":
            continue
        source = _normalized(evidence.content)
        # A retrieved chunk can contain the explicit speed formula without the
        # derivation. Reject conflicting material data and check the physical speed.
        if any(_decimal(m[1]) != epsilon for m in _SOURCE_MATERIAL_EPSILON.finditer(source)):
            continue
        for speed_match in _SOURCE_RATE.finditer(source):
            approx = _read_quantity(speed_match[1])
            if abs(approx / physical_speed - 1) <= Decimal("0.02"):
                grounded.setdefault(approx, evidence.evidence_id)
    return next(iter(grounded.items())) if len(grounded) == 1 else None


@dataclass(frozen=True)
class PropagationRatioPlan:
    expression: str
    bit_period_us: Decimal
    expected_ratio: Decimal
    options: tuple[tuple[AnswerLabel, re.Match[str]], ...]
    evidence_id: str | None = None
    precision: int = 10

    def has_unique_match(self) -> bool:
        """Check whether the grounded inputs can distinguish the answer options."""
        return self._unique_match(self.expected_ratio) is not None

    def resolve(self, result: float) -> tuple[AnswerLabel, str] | None:
        """Use the checked calculator result only when it supports exactly one option."""
        value = Decimal(str(result))
        if (
            not value.is_finite()
            or value <= 0
            or abs(value - self.expected_ratio) > max(
                Decimal("0.000000000051"), self.expected_ratio * Decimal("0.00000000001")
            )
        ):
            return None
        label = self._unique_match(value)
        if label is None or label != self._unique_match(self.expected_ratio):
            return None
        basis = "Theo xấp xỉ vận tốc lan truyền trong giáo trình. " if self.evidence_id else ""
        return label, (
            f"{basis}TS = {_display(value * self.bit_period_us)} µs, "
            f"TB = {_display(self.bit_period_us)} µs, TS/TB = {_display(value)}. "
            f"Chọn {label.value}."
        )

    def _unique_match(self, value: Decimal) -> AnswerLabel | None:
        delay = value * self.bit_period_us
        matches = []
        for label, option in self.options:
            if not _matches_display(value, option["ratio"]):
                continue
            if option["ts"] is not None and (
                not _matches_display(delay, option["ts"], _TIME_TO_US[option["ts_unit"]])
                or not _matches_display(
                    self.bit_period_us, option["tb"], _TIME_TO_US[option["tb_unit"]]
                )
            ):
                continue
            matches.append(label)
        return matches[0] if len(matches) == 1 else None


def build_propagation_ratio_plan(
    question: QuestionInput, evidences: Sequence[Evidence]
) -> PropagationRatioPlan | None:
    """Construct an expression from explicit quantities and verified source context."""
    text = _normalized(question.question_text)
    ratio = _RATIO_FORMULA.search(text)
    round_trip = _ROUND_TRIP.search(text)
    if (
        question.question_type != QuestionType.SINGLE_CHOICE
        or has_option_negation_question_cue(text)
        or ratio is None
        or not _DISTANCE_CUE.search(text)
        or _UNSUPPORTED.search(text)
        or (round_trip and _ONE_WAY.search(text))
    ):
        return None
    if not (
        _RATIO_ASK_SUFFIX.match(text, ratio.end())
        or _RATIO_ASK_PREFIX.search(text, 0, ratio.start())
    ):
        return None
    options = []
    for option in question.options:
        parsed = _OPTION.fullmatch(_normalized(option.text))
        if parsed is None:
            return None
        options.append((option.label, parsed))

    try:
        rate = _one_quantity(_RATE, normalize("NFKC", question.question_text))
        if rate is None:
            return None
        # Preserve B/s vs b/s until after resolving the rate unit. Keep the
        # displayed number as Decimal so option matching does not lose precision.
        bits_per_second = rate[0] * Decimal(normalize_bitrate_bps(1, rate[1]))
        return _build_plan(text, bits_per_second, round_trip is not None, tuple(options), evidences)
    except (InvalidOperation, ValueError, OverflowError):
        return None


def _build_plan(
    text: str,
    bits_per_second: Decimal,
    round_trip: bool,
    options: tuple[tuple[AnswerLabel, re.Match[str]], ...],
    evidences: Sequence[Evidence],
) -> PropagationRatioPlan | None:
    length = _one_quantity(_LENGTH, text)
    if length is None:
        return None
    distance = length[0] * (1000 if length[1] == "km" else 1)
    if round_trip:
        distance *= 2
    vacuum_speed = _C_M_PER_S
    cable_speed = None
    vacuum_speed_seen = False
    for found in _SPEED.finditer(text):
        literal, unit = found.groups()
        stated = _read_quantity(literal) * (1000 if unit == "km/s" else 1)
        preceding = text[max(0, found.start() - 80):found.start()]
        if _VACUUM_SPEED_CUE.search(preceding):
            if vacuum_speed_seen:
                return None
            vacuum_speed, vacuum_speed_seen = stated, True
        elif _CABLE_SPEED_CUE.search(preceding) and cable_speed is None:
            cable_speed = stated
        else:
            return None
    evidence_id = None
    if cable_speed is None:
        epsilons = _PERMITTIVITY.findall(text)
        if len(epsilons) != 1:
            return None
        epsilon = _decimal(epsilons[0])
        if not 1 <= epsilon <= Decimal(10**12):
            return None
        cable_speed = vacuum_speed / epsilon.sqrt()
        speed_expression = f"({vacuum_speed:f} / sqrt({epsilon:f}))"
        if _MATERIAL.search(text) and not vacuum_speed_seen and not _EXACT_CUE.search(text):
            approximation = _textbook_speed(evidences, epsilon, cable_speed)
            if approximation is not None:
                cable_speed, evidence_id = approximation
                speed_expression = f"{cable_speed:f}"
    else:
        speed_expression = f"{cable_speed:f}"
    expected = distance * bits_per_second / cable_speed
    bit_period_us = _MICROSECONDS / bits_per_second
    if not Decimal("0.000001") <= expected <= Decimal(10**12):
        return None
    if expected * bit_period_us > Decimal(10**12):
        return None
    return PropagationRatioPlan(
        expression=f"{distance:f} * {bits_per_second:f} / {speed_expression}",
        bit_period_us=bit_period_us,
        expected_ratio=expected,
        options=options,
        evidence_id=evidence_id,
    )
