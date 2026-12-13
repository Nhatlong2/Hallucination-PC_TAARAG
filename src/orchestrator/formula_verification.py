"""Independent dimensional checks for scalar calculations in the ReAct loop."""

from __future__ import annotations

import re
from decimal import Decimal
from fractions import Fraction
from unicodedata import normalize

from src.contracts.models import AnswerLabel, QuestionInput, QuestionType
from src.orchestrator.verified_calculation import VerifiedPlan, scalar_plan
from src.tools.industrial import _BINARY_LEGACY_BYTE_SCALES, _UNIT_TABLE

# At most 18 significant digits before scaling by at most 10 digits.
_NUMBER = r"(?:[0-9]{1,3}(?: [0-9]{3}){1,3}|[0-9]{1,12})(?:[.,][0-9]{1,6})?"
_UNITS = "|".join(re.escape(unit) for unit in sorted(_UNIT_TABLE, key=len, reverse=True))
_QUANTITY = re.compile(rf"(?<![\w.,+\-−])({_NUMBER})\s*({_UNITS})(?!\w|\s*/)")
_COMPOUND = re.compile(
    r"\b(?:không|sai|ngoại trừ|trừ đi|lớn hơn|nhỏ hơn|ít nhất|tối đa|tối thiểu|"
    r"làm tròn|khứ hồi|hai chiều|truyền lại|khoảng nghỉ|tiêu đề|dữ liệu hữu ích|"
    r"phần dư|đệm|lan truyền|xử lý|hiệu suất|mỗi giây|gấp|nửa|parity|overhead|"
    r"nhiều khung|các khung|song song|liên tiếp|mỗi khung|tỉ số|tỷ số|"
    r"cộng thêm|bớt|dư|mỗi lần|lặp lại|hai lượt|cả hai|đi và về|"
    r"loại trừ|trái với|ngoại lệ|except|not|gần nhất|xấp xỉ|"
    r"(?:hai|ba|bốn|năm|sáu|bảy|tám|chín|mười) (?:khung|gói|bản tin|lần|trạm))\b"
    r"|[<>≤≥≠+−×*]|-\s*\d",
    re.I,
)
_TARGETS = {
    "time": r"thời gian truyền|mất bao lâu|truyền trong bao lâu|thời gian phát",
    "data_rate": r"tốc độ truyền|tốc độ bit|thông lượng",
    "data_size": r"số (?:bit|byte)|bao nhiêu (?:bit|byte)|dung lượng|lượng dữ liệu",
}
_BASE_UNIT = {"time": "s", "data_rate": "bit/s", "data_size": "bit"}


def _quantity(number: str) -> Decimal:
    return Decimal(number.replace(",", ".").replace(" ", ""))


def _rate_plan(question: QuestionInput, stem: str) -> VerifiedPlan | None:
    """Check the two distinct meanings of a frequency in a bit-rate calculation."""
    frequencies = list(re.finditer(rf"(?<![\w.,])({_NUMBER})\s*([kMG]?Hz)\b", stem))
    if len(frequencies) != 1:
        return None
    hz = frequencies[0]
    frequency = _quantity(hz[1]) * _UNIT_TABLE[hz[2]][1]
    if frequency <= 0 or not re.search(r"tốc độ (?:truyền|bit)", stem, re.I):
        return None
    rest = stem[:hz.start()] + stem[hz.end():]
    nyquist = re.search(r"\bNyquist\b", stem, re.I)
    if nyquist:
        if not (
            re.search(r"băng thông|băng tần", stem, re.I)
            and re.search(r"lý tưởng|bỏ qua nhiễu", stem, re.I)
            and re.search(r"tối đa|cực đại", stem, re.I)
        ):
            return None
        rest = re.sub(r"thay vì nhị phân(?: \(\w+ *= *2\))?", "", rest, flags=re.I)
        operand = re.search(r"(?<![\w.,])([1-9]\d{0,6}) mức\b", rest)
        if not operand or re.search(r"nhịp|chu kỳ bit|lấy mẫu|Shannon|SNR", rest, re.I):
            return None
        levels = int(operand[1])
        if levels < 2 or levels & (levels - 1):
            return None
        rate = 2 * frequency * (levels.bit_length() - 1)
        calculation = f"2*{frequency}*log2({levels})"
        explanation = f"Nyquist, R = 2 × {frequency} × log₂({levels}) = {rate} bit/s."
    else:
        operand = re.search(
            r"(?<![\w.,])([1-9]\d{0,3}) bit (?:trong |trên )?mỗi nhịp\b", rest, re.I,
        )
        if not operand or not re.search(r"tần số nhịp", stem, re.I):
            return None
        rate = frequency * int(operand[1])
        calculation = f"{frequency}*{operand[1]}"
        explanation = f"R = {frequency} × {operand[1]} = {rate} bit/s."
    if re.search(r"\d", rest[:operand.start()] + rest[operand.end():]):
        return None
    asks_period = bool(re.search(r"chu k[ỳì] bit|thời gian (?:một|mỗi) bit", stem, re.I))
    if asks_period:
        explanation += f" Chu kỳ mỗi bit T = 1/R = {float(1 / rate):.10g} s."
    checks = {}
    for option in question.options:
        parts = re.split(r"\s+và\s+|\s*;\s*", option.text.strip().removesuffix("."))
        if len(parts) != 1 + int(asks_period):
            return None
        values = {}
        for part in parts:
            reading = _QUANTITY.fullmatch(part)
            if not reading or reading[2].removesuffix("/s") in _BINARY_LEGACY_BYTE_SCALES:
                return None
            dim, scale = _UNIT_TABLE[reading[2]]
            values[dim] = _quantity(reading[1]) * scale
        if set(values) != ({"data_rate", "time"} if asks_period else {"data_rate"}):
            return None
        checks[option.label] = values["data_rate"] == rate and (
            not asks_period or Fraction(values["time"]) * Fraction(rate) == 1
        )
    return scalar_plan(
        "nyquist_rate" if nyquist else "clock_bit_rate", calculation, float(rate),
        [label for label, yes in checks.items() if yes], explanation, checks=checks,
    )


def _ratio_plan(question: QuestionInput, stem: str) -> VerifiedPlan | None:
    # The denominator must count the same population as the numerator.
    pair = re.search(
        rf"(?<![\w.,+\-−])({_NUMBER}) (bit|khung|gói|bản tin) (?:bị )?(lỗi|mất)"
        rf" (?:trên|trong) (?:tổng (?:số )?)?({_NUMBER}) \2\b", stem, re.I,
    )
    if (
        not pair or re.search(r"\d", stem[:pair.start()] + stem[pair.end():])
        or not re.search(
            rf"\b(?:tỉ lệ|tỷ lệ|phần trăm) (?:{pair[2]} )?(?:bị )?{pair[3]}\b", stem, re.I,
        )
        or re.search(
            r"thành công|còn lại|nhận được|hợp lệ|bổ sung|bù|(?:bit|khung|gói|bản tin) đúng",
            stem, re.I,
        )
    ):
        return None
    bad, total = _quantity(pair[1]), _quantity(pair[4])
    if not (0 <= bad <= total and total > 0 and int(bad) == bad and int(total) == total):
        return None
    percent = Fraction(bad) * 100 / Fraction(total)
    checks = {}
    for option in question.options:
        value = re.fullmatch(rf"({_NUMBER})\s*%", option.text.strip())
        if not value:
            return None
        checks[option.label] = _quantity(value[1]) == percent
    return scalar_plan(
        "error_percentage", f"{bad}/{total}*100", float(percent),
        [label for label, yes in checks.items() if yes],
        f"Tỉ lệ {pair[3]} = {bad}/{total} × 100% = {float(percent):.10g}%.", checks=checks,
    )


def build_formula_check(question: QuestionInput) -> VerifiedPlan | None:
    """Derive the complete expression and expected quantity independently of LLM output."""
    if question.question_type == QuestionType.TRUE_FALSE:
        return None
    stem = " ".join(normalize("NFC", question.question_text).split())
    if re.search(r"\b(?:Nyquist|tần số nhịp)\b", stem, re.I):
        context = re.sub(r"\btối đa\b", "", stem, flags=re.I)
        if _COMPOUND.search(context) or re.search(r"%|sau khi|tăng|giảm|thay đổi", stem, re.I):
            return None
        plan = _rate_plan(question, stem)
        return plan if plan and plan.covers(question) else None
    if _COMPOUND.search(stem):
        return None
    if all(opt.text.strip().endswith("%") for opt in question.options):
        plan = _ratio_plan(question, stem)
        return plan if plan and plan.covers(question) else None
    if "%" in stem or not re.search(r"\b(?:truyền|gửi|phát)\b", stem, re.I):
        return None
    readings = list(_QUANTITY.finditer(stem))
    if len(readings) != 2 or re.search(r"\d", _QUANTITY.sub(" ", stem)):
        return None
    dimensions: dict[str, Decimal] = {}
    for reading in readings:
        unit = reading[2]
        if unit.removesuffix("/s") in _BINARY_LEGACY_BYTE_SCALES:
            return None
        dim, scale = _UNIT_TABLE[unit]
        dimensions[dim] = _quantity(reading[1]) * scale
    missing = set(_TARGETS) - dimensions.keys()
    if len(missing) != 1 or min(dimensions.values()) <= 0:
        return None
    target = missing.pop()
    if not re.search(rf"\b(?:{_TARGETS[target]})\b", stem, re.I):
        return None
    # Express every option in the base unit before comparing; a bare number is
    # insufficient, even if another option happens to use the requested unit.
    options: dict[AnswerLabel, Fraction] = {}
    units: set[str] = set()
    for option in question.options:
        match = _QUANTITY.fullmatch(option.text.strip().removesuffix("."))
        if (
            match is None or _UNIT_TABLE[match[2]][0] != target
            or match[2].removesuffix("/s") in _BINARY_LEGACY_BYTE_SCALES
        ):
            return None
        units.add(match[2])
        options[option.label] = Fraction(_quantity(match[1])) * Fraction(_UNIT_TABLE[match[2]][1])
    requested = re.findall(rf"(?i:\btheo|đơn vị|tính bằng) ({_UNITS})(?![\w/])", stem)
    if requested and (len(requested) != 1 or requested[0] not in units):
        return None
    unit = requested[0] if requested else (units.pop() if len(units) == 1 else _BASE_UNIT[target])
    # Work in bit, bit/s, second. Match exact values before output formatting.
    if target == "data_size":
        left, right, op = dimensions["data_rate"], dimensions["time"], "*"
        result = Fraction(left) * Fraction(right)
    else:
        divisor = "data_rate" if target == "time" else "time"
        left, right, op = dimensions["data_size"], dimensions[divisor], "/"
        result = Fraction(left) / Fraction(right)
    checks = {label: result == value for label, value in options.items()}
    scale = _UNIT_TABLE[unit][1]
    result /= Fraction(scale)
    expression = f"{left}{op}{right}"
    if scale != 1:
        expression += f"/{scale}"
    plan = scalar_plan(
        "transfer_quantity", expression, float(result),
        [label for label, yes in checks.items() if yes],
        f"Quy về bit, bit/s và giây. {expression} = {float(result):.10g} {unit}.",
        checks=checks,
    )
    return plan if plan.covers(question) else None
