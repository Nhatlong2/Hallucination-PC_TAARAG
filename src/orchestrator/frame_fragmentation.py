"""Total wire bytes for minimum-frame fragmentation without padding."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from unicodedata import normalize

from src.contracts.models import AnswerLabel, QuestionInput, QuestionType
from src.tools.safe_math import MAX_EXPRESSION_LENGTH

_FRAME = r"(?:khung(?: tin)?|gói(?: tin)?|frames?|packets?)"
_EACH_FRAME = rf"(?:mỗi|từng|each|every) {_FRAME}"
_COUNT = r"(?:[1-9][0-9]{0,2}(?: [0-9]{3}){1,3}|[0-9]{1,12})"
_BYTE = r"(?:bytes?|octets?|(?-i:B))(?![\w/])"
_QUANTITY = rf"(?<![\w.,+−-])(?<![+−-] )(?P<amount>{_COUNT}) *{_BYTE}"
_PAYLOAD = r"(?:dữ liệu(?: hữu ích)?|payload|(?:of )?data)"
_LIMIT = re.compile(
    rf"\b{_EACH_FRAME} (?:(?:có thể )?(?:chứa|mang|chở|có)|"
    r"(?:can )?(?:hold|holds|carry|carries|contain|contains)) "
    r"(?:(?P<before>phần dữ liệu|(?:phần )?payload) )?"
    rf"(?:tối đa|nhiều nhất|không quá|up to|at most|a maximum of) (?:là )?{_QUANTITY}"
    rf"(?: (?P<after>{_PAYLOAD})\b)?",
    re.I,
)
_TOTAL_PAYLOAD = re.compile(rf"{_QUANTITY} {_PAYLOAD}\b", re.I)
_TOTAL_PAYLOAD_PREFIX = re.compile(
    r"\b(?:tổng )?(?:(?:số|lượng) )?"
    rf"(?:dữ liệu(?: (?:cần|phải) (?:gửi|truyền))?|payload|data) (?:là |dài |is )?{_QUANTITY}",
    re.I,
)
_WIRE_TOTAL = re.compile(
    rf"\b(?:(?:tổng (?:cộng )?(?:số |lượng )?|bao nhiêu ){_BYTE} "
    r"(?:thực sự )?(?:(?:đã |sẽ |được |phải )?(?:truyền|gửi)|trên (?:đường dây|đường truyền))|"
    rf"(?:truyền|gửi) (?:tổng cộng )?bao nhiêu {_BYTE}|"
    r"(?:total (?:number of )?|how many )bytes (?:are )?(?:transmitted|sent|on the wire))\b",
    re.I,
)
_FRAMING = re.compile(rf"\b{_FRAME}\b", re.I)
_MIN_FRAMES = re.compile(
    rf"\b(?:số {_FRAME} (?:ít nhất|tối thiểu|nhỏ nhất)|"
    rf"(?:fewest|minimum(?: number of)?) {_FRAME})\b",
    re.I,
)
_NO_PADDING = re.compile(
    r"\b(?:(?:nếu |if )(?:khung cuối(?: cùng)? |the (?:last|final) frame )?)?"
    r"(?:không (?:chèn |thêm |có |dùng |cần |sử dụng )?(?:byte )?(?:đệm|padding)|"
    r"no padding|without padding|unpadded)\b",
    re.I,
)
_IGNORE_OTHER_COSTS = re.compile(
    r"\b(?:bỏ qua (?:(?:mọi|các|toàn bộ) )?chi phí khác|ignore all other overhead)\b",
    re.I,
)

_HEADER = r"(?:tiêu đề|đầu khung|header)"
_TRAILER = r"(?:kiểm tra(?: lỗi)?|checksum|crc|fcs|đuôi khung|trailer)"
_OVERHEAD = r"(?:chi phí(?: cố định)?|phụ trội|overhead)"
_ROLE = rf"(?:{_HEADER}|{_TRAILER}|{_OVERHEAD})"
_COST_TERM = rf"{_COUNT} *{_BYTE} {_ROLE}\b"
_COST_LIST = (
    rf"{_COST_TERM}(?:(?: *, *| (?:và|cùng(?: với)?|and|plus) ){_COST_TERM}){{0,3}}"
)
_ADDS = r"(?:(?:luôn |always )?(?:có thêm|có|kèm(?: theo)?|thêm|tốn thêm|adds?|includes?)|plus) "
_COST_AFTER_LIMIT = re.compile(rf" *,? *(?:(?:và|and) )?{_ADDS}(?P<costs>{_COST_LIST})", re.I)
_COST_PER_FRAME = re.compile(rf"\b{_EACH_FRAME} {_ADDS}(?P<costs>{_COST_LIST})", re.I)
_FLAT_COST = re.compile(
    rf"\b(?:chi phí(?: cố định)?|overhead) {_EACH_FRAME} (?:là |is )?{_QUANTITY}",
    re.I,
)
_COST_COMPONENT = re.compile(rf"{_QUANTITY} (?P<role>{_ROLE})\b", re.I)
_CHOICE = re.compile(rf"{_QUANTITY}\.?", re.I)
_UNSUPPORTED = re.compile(
    r"\b(?:không|not|ngoại trừ|except|sai|riêng|chỉ|only|khác nhau|khác|"
    r"đệm|padding|padded|pad|bội số|bội của|alignment|căn lề|đơn vị bit|"
    r"nếu|if|khi|when|trừ|hoặc|or|hay|bỏ|bớt|giảm|omit(?:s|ted)?|excludes?|"
    r"truyền lại|retransmissions?|nén|mã (?:hóa|hoá)|tách ghép|cộng thêm|"
    r"khung đầu|khung thứ|first frame|gói đầu|chung cho|cho cả (?:bản tin|thông điệp)|per message|"
    r"(?:trong|của|ở|cho) (?:các |một )?(?:khung|gói) (?:cuối|đầy|đủ)|"
    r"(?:in|of|for) (?:the )?(?:last|final|full) frames?|"
    r"(?:hai|ba|bốn|nhiều|mỗi|two|three|multiple|each) "
    r"(?:thiết bị|bản tin|thông điệp|messages?|devices?)|"
    r"(?:hai|ba|bốn|nhiều) lần|twice|multiple times|mỗi (?:giây|chu kỳ)|"
    r"(?:hai|ba|bốn|nhiều) (?:liên kết|chặng|tuyến)|"
    r"số khung (?:cố định|tối đa)|ít nhất|tối thiểu|tối đa|"
    r"khoảng|xấp xỉ|hơn|ước chừng|trung bình|approximately|about|on average|"
    r"bao gồm (?:cả )?(?:tiêu đề|phần kiểm tra)|overall frame size|"
    r"thông lượng|tốc độ|thời gian|payload only)\b",
    re.I,
)


def _stem(question: QuestionInput) -> str:
    return " ".join(normalize("NFKC", question.question_text).replace("\x60", "").split())


def asks_frame_fragmentation(question: QuestionInput) -> bool:
    """Detect the wire-total task even if the padding or frame layout is ambiguous."""
    text = _stem(question)
    return bool(
        _WIRE_TOTAL.search(text)
        and _FRAMING.search(text)
        and (_LIMIT.search(text) or _MIN_FRAMES.search(text) or _NO_PADDING.search(text))
    )


def _integer(text: str) -> int:
    return int(text.replace(" ", ""))


def _constant(node: ast.expr, value: int) -> bool:
    return (
        isinstance(node, ast.Constant)
        and type(node.value) in (int, float)
        and node.value == value
    )


def _pairs(node: ast.expr, op: type[ast.operator]) -> tuple[tuple[ast.expr, ast.expr], ...]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, op):
        return ((node.left, node.right), (node.right, node.left))
    return ()


def _sum_matches(node: ast.expr, terms: tuple[int, ...]) -> bool:
    if _constant(node, sum(terms)):
        return True
    values: list[int | float] = []
    pending = [node]
    while pending:
        term = pending.pop()
        if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Add):
            pending.extend((term.left, term.right))
        elif isinstance(term, ast.Constant) and type(term.value) in (int, float):
            values.append(term.value)
        else:
            return False
    return sorted(values) == sorted(terms)


@dataclass(frozen=True)
class FrameFragmentationPlan:
    payload: int
    capacity: int
    overhead_parts: tuple[int, ...]
    options: tuple[tuple[AnswerLabel, int], ...]
    precision: int = 0

    @property
    def frame_count(self) -> int:
        return (self.payload + self.capacity - 1) // self.capacity

    @property
    def last_payload(self) -> int:
        return self.payload - (self.frame_count - 1) * self.capacity

    @property
    def overhead(self) -> int:
        return sum(self.overhead_parts)

    @property
    def total_bytes(self) -> int:
        return self.payload + self.frame_count * self.overhead

    @property
    def expression(self) -> str:
        overhead = " + ".join(map(str, self.overhead_parts))
        return f"{self.payload} + ceil({self.payload} / {self.capacity}) * ({overhead})"

    def matching_label(self) -> AnswerLabel | None:
        labels = [label for label, value in self.options if value == self.total_bytes]
        return labels[0] if len(labels) == 1 else None

    def has_unique_match(self) -> bool:
        return self.matching_label() is not None

    def _matches_count(self, node: ast.expr) -> bool:
        if _constant(node, self.frame_count):
            return True
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "ceil"
            and not node.keywords
            and len(node.args) == 1
        ):
            return False
        quotient = node.args[0]
        return (
            isinstance(quotient, ast.BinOp)
            and isinstance(quotient.op, ast.Div)
            and _constant(quotient.left, self.payload)
            and _constant(quotient.right, self.capacity)
        )

    def matches_expression(self, expression: str) -> bool:
        """Bind the expression to the stated payload, frame count and per-frame costs."""
        expression = expression.strip()
        if not expression or len(expression) > MAX_EXPRESSION_LENGTH:
            return False
        try:
            root = ast.parse(expression, mode="eval").body
        except (SyntaxError, ValueError, RecursionError):
            return False
        for left, right in _pairs(root, ast.Add):
            if _constant(left, self.payload) and any(
                self._matches_count(count) and _sum_matches(cost, self.overhead_parts)
                for count, cost in _pairs(right, ast.Mult)
            ):
                return True
            if _sum_matches(right, (self.last_payload, *self.overhead_parts)) and any(
                _constant(count, self.frame_count - 1)
                and _sum_matches(frame, (self.capacity, *self.overhead_parts))
                for count, frame in _pairs(left, ast.Mult)
            ):
                return True
        # Multiplying by the maximum frame size adds padding unless all frames are full.
        return self.last_payload == self.capacity and any(
            self._matches_count(count)
            and _sum_matches(frame, (self.capacity, *self.overhead_parts))
            for count, frame in _pairs(root, ast.Mult)
        )

    def resolve_observation(
        self, expression: str, data: Mapping[str, Any],
    ) -> tuple[AnswerLabel, str] | None:
        label = self.matching_label()
        value = data.get("result")
        if (
            label is None
            or type(value) not in (int, float)
            or value != self.total_bytes
            or data.get("expression_parsed") != expression.strip()
            or not self.matches_expression(expression)
        ):
            return None
        rationale = (
            f"Cần {self.frame_count} khung, khung cuối mang {self.last_payload} byte dữ liệu. "
            f"Tổng truyền là {self.payload} + {self.frame_count} × {self.overhead} "
            f"= {self.total_bytes} byte. Chọn {label.value}."
        )
        return label, rationale


def _overhead_parts(cost_clauses: list[str], flat_costs: list[str]) -> tuple[int, ...]:
    parts: dict[str, int] = {}
    for clause in cost_clauses:
        for term in _COST_COMPONENT.finditer(clause):
            role = term["role"]
            if re.fullmatch(_HEADER, role, re.I):
                key = "header"
            elif re.fullmatch(_TRAILER, role, re.I):
                key = "trailer"
            else:
                key = "total"
            if key in parts:
                return ()
            parts[key] = _integer(term["amount"])
    if flat_costs:
        return (_integer(flat_costs[0]),) if len(flat_costs) == 1 and not parts else ()
    return () if len(parts) > 1 and "total" in parts else tuple(parts.values())


def build_frame_fragmentation_plan(question: QuestionInput) -> FrameFragmentationPlan | None:
    """Accept explicit payload limits, fixed per-frame overhead and unpadded transmission."""
    if question.question_type != QuestionType.SINGLE_CHOICE:
        return None
    text = _stem(question)
    if not (_WIRE_TOTAL.search(text) and _MIN_FRAMES.search(text) and _NO_PADDING.search(text)):
        return None

    limits = list(_LIMIT.finditer(text))
    if len(limits) != 1 or not (limits[0]["before"] or limits[0]["after"]):
        return None
    limit = limits[0]
    capacity = _integer(limit["amount"])
    attached = _COST_AFTER_LIMIT.match(text, limit.end())
    end = attached.end() if attached is not None else limit.end()
    remainder = text[:limit.start()] + " " + text[end:]
    overhead_clauses = _COST_PER_FRAME.findall(remainder)
    if attached is not None:
        overhead_clauses.insert(0, attached["costs"])
    flat_costs = _FLAT_COST.findall(remainder)
    overhead = _overhead_parts(overhead_clauses, flat_costs)
    if not overhead or capacity <= 0:
        return None
    remainder = _FLAT_COST.sub(" ", _COST_PER_FRAME.sub(" ", remainder))
    payloads = _TOTAL_PAYLOAD.findall(remainder) + _TOTAL_PAYLOAD_PREFIX.findall(remainder)
    if len(payloads) != 1 or (payload := _integer(payloads[0])) <= 0:
        return None
    remainder = _TOTAL_PAYLOAD_PREFIX.sub(" ", _TOTAL_PAYLOAD.sub(" ", remainder))
    for pattern in (_NO_PADDING, _MIN_FRAMES, _IGNORE_OTHER_COSTS):
        remainder = pattern.sub(" ", remainder)
    if re.search(r"\d", remainder) or _UNSUPPORTED.search(remainder):
        return None

    options = []
    for option in question.options:
        match = _CHOICE.fullmatch(" ".join(normalize("NFKC", option.text).split()))
        if not match:
            return None
        options.append((option.label, _integer(match["amount"])))
    plan = FrameFragmentationPlan(payload, capacity, overhead, tuple(options))
    # The calculator stores its result as a float. Require an exactly representable total.
    return plan if plan.total_bytes < 1 << 53 else None
