"""Single, explicitly specified UART/Modbus RTU character-time calculations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from unicodedata import normalize

from src.contracts.models import AnswerLabel, QuestionInput, QuestionType
from src.contracts.question_cues import has_option_negation_question_cue
from src.tools.hms_formulas.units import normalize_bitrate_bps

_SERIAL = re.compile(r"\b(?:uart|modbus[ -]+rtu|rs[ -]?(?:232|485))\b", re.IGNORECASE)
_ASK = re.compile(
    r"\b(?:bao lâu|bao nhiêu|tính (?:khoảng|thời gian)|how long|calculate the time)\b"
)
_DURATION = re.compile(
    r"\b(?:im lặng|khoảng (?:lặng|nghỉ)|thời gian (?:để )?(?:truyền|gửi)|"
    r"(?:truyền|gửi) .{0,36}(?:mất|cần)|silent interval|transmission time)\b"
)
_UNSUPPORTED = re.compile(
    r"\b(?:sai|không(?! đồng bộ\b)|ngoại trừ|tối đa|ít nhất|nhiều nhất|tổng cộng|"
    r"khứ hồi|hai chiều|độ trễ|xử lý|lan truyền|baud|tần số|tỉ lệ|tỷ lệ|"
    r"gấp đôi|một nửa|cộng thêm|trừ đi|chênh lệch|tăng|giảm|mất bao nhiêu lần|"
    r"not|except|incorrect|round trip|processing delay)\b"
)
_RATE = re.compile(
    r"(?<![\w.,+−-])([1-9]\d{0,2}(?:(?: \d{3}){1,3}|(?:\.\d{3}){1,3}|(?:,\d{3}){1,3})"
    r"|[1-9]\d{0,9}(?:[.,]\d{1,6})?)"
    r" *([kmg]?(?:bits?/s|bytes?/s|bps|b/s))\b", re.IGNORECASE,
)
_COUNT = re.compile(r"(?<![\w.,+−-])(\d{1,6}(?:[.,]\d{1,6})?|một) *(?:k[ýí] tự|characters?)\b")
_PRECISION = re.compile(r"\blàm tròn (?:(?:đến|tới) )?(\d) (?:chữ số|số) thập phân\b")
_FORMAT = re.compile(r"\b([5-9]) *([neo]) *([12])\b")
_CHAR_BITS = re.compile(
    r"\b(?:(\d{1,2}) *bit(?:/k[ýí] tự| mỗi k[ýí] tự)\b|"
    r"mỗi k[ýí] tự (?:gồm|có|chiếm|dài) (\d{1,2}) *bit(?=[.,;]|$))"
)
_PARITY = r"(?:chẵn[ /]lẻ|parity)"
_NO_PARITY = re.compile(rf"\b(?:không (?:(?:có|dùng|sử dụng) )?(?:bit )?{_PARITY}|no parity)\b")
_FIELDS = (
    re.compile(r"\b(1) *bit (?:bắt đầu|khởi đầu|start)\b"),
    re.compile(r"\b([5-9]) *bit (?:dữ liệu|data)\b"),
    re.compile(rf"\b([01]) *bit {_PARITY}\b"),
    re.compile(r"\b(1(?:[.,]5)?|2) *bit (?:dừng|kết thúc|stop)\b"),
)
_TIME_SCALE = {"s": 1, "ms": 1_000, "μs": 1_000_000, "us": 1_000_000, "ns": 1_000_000_000}
_UNIT = r"(?:μs|us|ns|ms|s)"
_TIME_OPTION = re.compile(rf"(\d{{1,12}}(?:[.,]\d{{1,9}})?) *({_UNIT})\.?")


def _number(text: str, *, rate: bool = False) -> Decimal:
    # Only rates use digit groups. Option strings such as "1.000 ms" carry precision.
    if rate and re.fullmatch(r"[1-9]\d{0,2}([ .,])\d{3}(?:\1\d{3})*", text):
        return Decimal(re.sub(r"[ .,]", "", text))
    return Decimal(text.replace(" ", "").replace(",", "."))


def _framing(text: str) -> tuple[tuple[Decimal, ...], str] | None:
    """Consume one complete description. Only UART shorthand implies a start bit."""
    shorthand = _FORMAT.search(text)
    if shorthand:
        data, parity, stop = shorthand.groups()
        if parity == "n":
            text = _NO_PARITY.sub(" ", text)
        bits = (Decimal(1), Decimal(data), Decimal(int(parity != "n")), Decimal(stop))
        return bits, _FORMAT.sub(" ", text, count=1)
    total = _CHAR_BITS.search(text)
    if total and 7 <= int(total[1] or total[2]) <= 13:
        return (Decimal(total[1] or total[2]),), _CHAR_BITS.sub(" ", text, count=1)
    fields = []
    text = _NO_PARITY.sub("0 bit parity", text)
    for pattern in _FIELDS:
        match = pattern.search(text)
        if not match:
            return None
        fields.append(_number(match[1]))
        text = pattern.sub(" ", text, count=1)
    return tuple(fields), text


@dataclass(frozen=True)
class SerialTimePlan:
    characters: Decimal
    frame_bits: tuple[Decimal, ...]
    rate: Decimal
    unit: str
    precision: int
    options: tuple[tuple[AnswerLabel, Decimal], ...]

    @property
    def expression(self) -> str:
        bits = " + ".join(f"{value:f}" for value in self.frame_bits)
        return f"{self.characters:f} * ({bits}) / {self.rate:f} * {_TIME_SCALE[self.unit]}"

    def _rounded(self, duration: Decimal) -> Decimal:
        return duration.quantize(Decimal(1).scaleb(-self.precision), rounding=ROUND_HALF_UP)

    def _expected(self) -> Decimal:
        duration = self.characters * sum(self.frame_bits) * _TIME_SCALE[self.unit] / self.rate
        return self._rounded(duration)

    def matches_duration(self, result: float) -> bool:
        """Check a calculator observation in the requested unit at the stated precision."""
        value = Decimal(str(result))
        return (
            value.is_finite()
            and 0 < value < 10**12
            and self._rounded(value) == self._expected()
        )

    def _matches(self) -> list[AnswerLabel]:
        expected = self._expected()
        return [label for label, value in self.options if value == expected and value > 0]

    def has_unique_match(self) -> bool:
        return len(self._matches()) == 1

    def resolve(self, result: float) -> tuple[AnswerLabel, str] | None:
        """Require agreement between the actual TL-019 result and decimal arithmetic."""
        matches = self._matches()
        if len(matches) != 1 or not self.matches_duration(result):
            return None
        label = matches[0]
        bits = sum(self.frame_bits)
        breakdown = " + ".join(f"{value:f}" for value in self.frame_bits)
        if len(self.frame_bits) > 1:
            breakdown += f" = {bits:f}"
        scale = _TIME_SCALE[self.unit]
        factor = f" × {scale}" if scale != 1 else ""
        rationale = (
            f"Mỗi ký tự có {breakdown} bit. "
            f"Thời gian truyền {self.characters:f} ký tự ở {self.rate:f} bit/s "
            f"là {self.characters:f} × {bits:f}{factor} / {self.rate:f} "
            f"≈ {self._rounded(Decimal(str(result))):f} {self.unit}. Chọn {label.value}."
        )
        return label, re.sub(r"(?<=\d)\.(?=\d)", ",", rationale)


def build_serial_time_plan(question: QuestionInput) -> SerialTimePlan | None:
    """Decline incomplete, conflicting or multi-stage questions before spending a tool call."""
    if question.question_type != QuestionType.SINGLE_CHOICE or has_option_negation_question_cue(
        question.question_text
    ):
        return None
    text = " ".join(normalize("NFKC", question.question_text).split())
    if not _SERIAL.search(text):
        return None
    rates = _RATE.findall(text)
    if len(rates) != 1:
        return None
    literal, unit = rates[0]
    rate = _number(literal, rate=True) * Decimal(normalize_bitrate_bps(1, unit))
    if rate != rate.to_integral_value() or not 1 <= rate <= 10**10:
        return None
    high_rate_modbus = rate > 19_200 and re.search(r"\bmodbus\b", text, re.IGNORECASE)
    text = " ".join(_SERIAL.sub(" ", _RATE.sub(" ", text)).casefold().split())
    if not _ASK.search(text):
        return None
    counts = _COUNT.findall(text)
    if len(counts) != 1:
        return None
    characters = Decimal(1) if counts[0] == "một" else _number(counts[0])
    if characters <= 0:
        return None
    layout = _framing(_COUNT.sub(" ", text))
    if layout is None:
        return None
    bits, unused = layout
    if not _DURATION.search(" ".join(unused.split())):
        return None
    rounding = _PRECISION.search(unused)
    unused = _PRECISION.sub(" ", unused, count=1).replace("giữa 2 khung", "giữa hai khung")
    if _UNSUPPORTED.search(unused) or re.search(r"\d|\b(?:làm tròn|parity|bit|chẵn lẻ)\b", unused):
        return None

    options = []
    units = set()
    for option in question.options:
        match = _TIME_OPTION.fullmatch(normalize("NFKC", option.text).strip())
        if not match:
            return None
        value = _number(match[1])
        # The fixed RTU interval and 3.5 character times may give different choices.
        if high_rate_modbus and match[2] == "ms" and value == Decimal("1.75"):
            return None
        options.append((option.label, value))
        units.add(match[2])
    if len(units) != 1 or not set(re.findall(rf"\b{_UNIT}\b", unused)) <= units:
        return None
    # Without a rounding instruction, use the finest resolution shown in the choices.
    places = (
        int(rounding[1]) if rounding
        else max(-int(value.as_tuple().exponent) for _, value in options)
    )
    return SerialTimePlan(characters, bits, Decimal(int(rate)), units.pop(), places, tuple(options))
