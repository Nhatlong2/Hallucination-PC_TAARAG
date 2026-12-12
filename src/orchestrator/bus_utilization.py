"""Verified occupancy of a shared bus with explicitly periodic, full-frame traffic."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from unicodedata import normalize

from src.contracts.models import AnswerLabel, QuestionInput, QuestionType
from src.tools.industrial import _UNIT_TABLE
from src.tools.safe_math import MAX_EXPRESSION_LENGTH

_NETWORK = re.compile(r"\b(?:bus|CAN|Modbus|Ethernet|PROFIBUS|đường truyền)\b", re.I)
_LOAD = re.compile(
    r"\b(?:mức sử dụng|hệ số (?:sử dụng|chiếm dụng)|tải (?:của )?(?:bus|mạng|đường truyền)|"
    r"(?:t[ỉỷ] lệ|phần trăm|thời gian).{0,38}(?:chiếm|sử dụng|bận)|"
    r"(?:chiếm dụng|chiếm bao nhiêu phần trăm)|utili[sz]ation|bus (?:load|occupancy))\b", re.I
)
_ASK = re.compile(r"\b(?:tính|xác định|bao nhiêu|bằng mấy|calculate|what|find|determine)\b", re.I)
_NO_EXTRA = re.compile(
    r"\b(?:không (?:có |tính )?(?:lưu lượng khác|truyền lại|gửi lại|tải khác)"
    r"(?: (?:hay|hoặc|và) (?:truyền lại|gửi lại|lưu lượng khác))?|"
    r"no (?:other traffic|retransmissions?)(?: or retransmissions?)?)\b", re.I
)
_UNSUPPORTED = re.compile(
    r"\b(?:sai|không|ngoại trừ|riêng|còn lại|nhàn rỗi|rảnh|trống|tối đa|tối thiểu|"
    r"ít nhất|nhiều nhất|tăng|giảm|chênh lệch|tải khác|lưu lượng khác|truyền lại|"
    r"gửi lại|chưa|bỏ qua|hữu ích|payload|overhead|khoảng nghỉ|trễ|thêm|ngẫu nhiên|"
    r"hoặc|hay|luân phiên|ngừng|dừng|đều (?:gửi|phát|truyền)|"
    r"(?:hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|nhiều|mỗi) "
    r"(?:khung|gói|bản tin|trạm|nút|thiết bị)|"
    r"(?:trạm|nút|thiết bị) \w+ và (?:trạm |nút |thiết bị )?\w+ (?:gửi|phát|truyền)|"
    r"(?:bus|mạng|đường truyền) (?:của|do|cho)|"
    r"(?:của|do|cho|bởi) (?:riêng )?(?:trạm|nút|luồng|thiết bị)|chiếm bởi|"
    r"(?:trạm|nút|luồng|thiết bị) \w+ (?:chiếm|sử dụng)|"
    r"not|except|only|idle|remaining|retransmissions?|extra|other traffic|random|"
    r"either|or|each|both|two|three)\b", re.I
)
_NUM = r"(?:\d{1,3}(?: \d{3}){1,3}|\d{1,12})(?:[.,]\d{1,6})?"
_LEFT = r"(?<![\w.,+−-])"
_RATE_UNIT = r"(?:[kMG]?(?:bit/s|bps)|bits/s|b/s)"
_SIZE_UNIT = r"(?:[kMG]?bit|bits|bytes?|Byte|B)"
_TIME_UNIT = r"(?:ms|μs|us|ns|s)"
_RATE = re.compile(rf"{_LEFT}({_NUM}) *({_RATE_UNIT})(?![\w/])")
_SIZE = rf"{_LEFT}(?P<bits>{_NUM}) *(?P<size_unit>{_SIZE_UNIT})(?![\w/])"
_PERIOD = rf"{_LEFT}(?P<period>{_NUM}) *(?P<time_unit>{_TIME_UNIT})(?![\w/])"
_FRAME = r"(?i:(?:khung|gói(?: tin)?|bản tin|frame|packet)(?: (?:dài|gồm|có độ dài))?)"
_FORWARD = re.compile(
    rf"{_SIZE} *(?:, *)?(?i:mỗi|cứ|(?:với |có )?chu (?:kỳ|kì)|every|per) *{_PERIOD}"
)
_REVERSE = re.compile(
    rf"(?i:\b(?:cứ|mỗi|every) ){_PERIOD} *(?:, *)?"
    rf"(?i:(?:lại )?(?:gửi|phát|truyền|sends?) )?(?:(?:một|1|a) )?(?:{_FRAME} )?{_SIZE}"
)
_ROUND = re.compile(r"\blàm tròn (?:đến |tới )?([0-6]) (?:chữ )?số thập phân\b", re.I)
_PERCENT = re.compile(r"(\d{1,3}(?:[.,]\d{1,8})?) *%\.?")
_UNIT = rf"(?:{_SIZE_UNIT}|{_RATE_UNIT}|{_TIME_UNIT})"
_CONVENTION = re.compile(
    rf"{_LEFT}1 *({_UNIT}) *(?:=|bằng) *({_NUM}) *({_UNIT})(?![\w/]|[.,]\d)"
)


def _number(text: str) -> Decimal:
    return Decimal(text.replace(" ", "").replace(",", "."))


def strip_unit_conventions(text: str) -> str:
    """Only remove true unit identities. Preserve numbers in the actual calculation."""

    def checked(match: re.Match[str]) -> str:
        source, scale = _UNIT_TABLE[match[1]]
        target, factor = _UNIT_TABLE[match[3]]
        if source == target and scale > factor and scale == _number(match[2]) * factor:
            return " "
        return match[0]

    return _CONVENTION.sub(checked, text.replace("\u00a0", " ").replace("\u202f", " "))


def asks_bus_utilization(text: str) -> bool:
    text = " ".join(normalize("NFKC", text).split())
    return bool(_NETWORK.search(text) and _LOAD.search(text) and _ASK.search(text))


def _plain(value: Decimal) -> str:
    return format(value.normalize(), "f")


@dataclass(frozen=True)
class BusUtilizationPlan:
    # 1 kbit/s = 1 bit/ms. Only normalized, validated numbers reach the AST calculator.
    bits_per_ms: Decimal
    flows: tuple[tuple[int, Decimal], ...]
    options: tuple[tuple[AnswerLabel, Decimal], ...]
    rounding: int | None
    precision: int = 8

    @property
    def expression(self) -> str:
        terms = " + ".join(f"{bits} / {_plain(period)}" for bits, period in self.flows)
        return f"({terms}) / {_plain(self.bits_per_ms)} * 100"

    @property
    def shares(self) -> tuple[Decimal, ...]:
        return tuple(100 * bits / (self.bits_per_ms * period) for bits, period in self.flows)

    @property
    def total(self) -> Decimal:
        return sum(self.shares, Decimal(0))

    @property
    def target(self) -> Decimal:
        digits = self.precision if self.rounding is None else self.rounding
        return self.total.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)

    def matching_label(self) -> AnswerLabel | None:
        target = self.target
        labels = [label for label, value in self.options if value == target]
        return labels[0] if len(labels) == 1 and target > 0 else None

    def has_unique_match(self) -> bool:
        return self.matching_label() is not None

    def confirms(self, value: float, *, ratio: bool = False) -> bool:
        """Check the full unrounded load, never just an individual station's share."""
        observed = Decimal(str(value))
        if not observed.is_finite() or not 0 < observed <= 100:
            return False
        if ratio:
            observed *= 100
        total = self.total
        return abs(total - observed) <= min(Decimal("0.0000005"), total * Decimal("0.0001"))

    def resolve(self, result: float) -> tuple[AnswerLabel, str] | None:
        label = self.matching_label()
        if label is None or not self.confirms(result):
            return None
        return label, self.rationale(label)

    def rationale(self, label: AnswerLabel) -> str:
        parts = self.shares
        shown = [round(part, self.precision) for part in parts]
        shares = " + ".join(f"{_plain(part)}%" for part in shown)
        terms = " + ".join(f"{bits}/{_plain(period)}" for bits, period in self.flows)
        sign = "=" if tuple(shown) == parts and self.target == self.total else "≈"
        breakdown = f"{sign} {shares} " if len(shown) > 1 else ""
        rationale = (
            f"Tốc độ bus là {_plain(self.bits_per_ms)} bit/ms. "
            f"Mức sử dụng = ({terms}) / {_plain(self.bits_per_ms)} × 100% "
            f"{breakdown}{sign} {_plain(self.target)}%. Chọn {label.value}."
        )
        return re.sub(r"(?<=\d)\.(?=\d)", ",", rationale)


def build_bus_utilization_plan(question: QuestionInput) -> BusUtilizationPlan | None:
    """Accept only a single shared link and complete length/period pairs."""
    if question.question_type != QuestionType.SINGLE_CHOICE:
        return None
    if not asks_bus_utilization(question.question_text):
        return None
    text = " ".join(normalize("NFKC", question.question_text).split())
    text = strip_unit_conventions(_NO_EXTRA.sub(" ", text))
    if _UNSUPPORTED.search(text):
        return None
    rates = _RATE.findall(text)
    if len(rates) != 1:
        return None
    raw_rate, unit = rates[0]
    rate = _number(raw_rate) * _UNIT_TABLE[unit][1] / 1000
    if rate <= 0:
        return None
    text = _RATE.sub(" ", text)
    rounding = _ROUND.search(text)
    text = _ROUND.sub(" ", text, count=1)
    flows: list[tuple[int, Decimal]] = []
    # Pair adjacent quantities only. Never zip independent lists of sizes and periods.
    matches = sorted(
        (m for pattern in (_FORWARD, _REVERSE) for m in pattern.finditer(text)),
        key=lambda m: m.start(),
    )
    consumed = 0
    residual = []
    for match in matches:
        if match.start() < consumed:
            continue
        residual.append(text[consumed:match.start()])
        consumed = match.end()
        bits = _number(match["bits"]) * _UNIT_TABLE[match["size_unit"]][1]
        period = _number(match["period"]) * _UNIT_TABLE[match["time_unit"]][1] * 1000
        if bits <= 0 or bits != bits.to_integral_value() or period <= 0:
            return None
        flows.append((int(bits), period))
    text = " ".join([*residual, text[consumed:]])
    text = re.sub(rf"\b1 +{_FRAME}\b", " ", text)
    if not 1 <= len(flows) <= 8 or re.search(r"\d|\b(?:mỗi|chu kỳ|làm tròn|every)\b", text, re.I):
        return None
    options = []
    for opt in question.options:
        m = _PERCENT.fullmatch(normalize("NFKC", opt.text).strip())
        if not m:
            return None
        options.append((opt.label, _number(m[1])))
    plan = BusUtilizationPlan(
        rate, tuple(flows), tuple(options), int(rounding[1]) if rounding else None
    )
    if plan.total > 100 or len(plan.expression) > MAX_EXPRESSION_LENGTH:
        return None
    return plan
