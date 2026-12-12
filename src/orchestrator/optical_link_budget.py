"""Verify the maximum length and all feasible options of a passive optical link."""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import ClassVar
from unicodedata import normalize

from pydantic import ValidationError

from src.contracts.models import (
    AnswerLabel,
    QuestionInput,
    QuestionType,
    ToolCall,
    ToolResult,
    canonicalize_answer_labels,
)
from src.tools.safe_math import MAX_EXPRESSION_LENGTH
from src.tools.schemas import SafeCalculatorInput
from src.tools.unit_verification import (
    GroundedQuantity,
    agrees_with_unit_value,
    convert_quantity,
    finite_decimal,
    tool_observation,
)

_NUMBER = r"(?:[0-9]{1,3}(?: [0-9]{3}){1,3}|[0-9]{1,12})(?:[.,][0-9]{1,10})?"
_COUNTS = dict(zip(
    ("một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười"),
    range(1, 11), strict=True,
))
_COUNT = rf"(?:{'|'.join(_COUNTS)}|[0-9]{{1,3}})"
_DB = r" *(?-i:dB)(?![\w/])"
_COMPONENTS = r"đầu nối|mối hàn"
_OPTICAL_RE = re.compile(r"\b(?:sợi|cáp|tuyến) quang\b", re.I)
_LENGTH_REQUEST_RE = re.compile(
    r"\b(?:chiều dài|độ dài)\b[^.!?;]{0,60}\b"
    r"(?:đáp ứng|thỏa(?: mãn)?|đạt|đảm bảo|bảo đảm)\b[^.!?;]{0,36}\b"
    r"(?:dự phòng|ngân sách)\b",
    re.I,
)
_BUDGET_RE = re.compile(
    rf"\bngân sách (?:công suất|suy hao)(?: (?:của tuyến|cho phép))?(?: là| bằng)? "
    rf"(?P<value>{_NUMBER}){_DB}",
    re.I,
)
_MARGIN_RE = re.compile(
    rf"\bdự phòng (?:tối thiểu|ít nhất|không dưới)(?: là)? (?P<value>{_NUMBER}){_DB}",
    re.I,
)
_RATE_RE = re.compile(
    r"\b(?:sợi(?: quang)? (?:có )?(?:hệ số )?suy hao|"
    r"(?:hệ số )?suy hao (?:của )?sợi(?: quang)?)(?: là| bằng)? "
    rf"(?P<value>{_NUMBER}) *(?-i:dB) */ *(?P<unit>(?-i:km|m))(?![\w/])",
    re.I,
)
_COMPONENT_RE = re.compile(
    rf"\b(?P<count>{_COUNT}) (?P<kind>{_COMPONENTS})(?: quang)? "
    rf"(?:gây |có )?suy hao (?P<value>{_NUMBER}) *(?-i:dB)(?!\w)"
    r"(?: +mỗi | */ *)(?P<per>đầu(?: nối)?|mối(?: hàn)?)\b",
    re.I,
)
_OPTION_RE = re.compile(rf"(?P<value>{_NUMBER}) *(?P<unit>km|m)\.?")
_IGNORED_LOSS_RE = re.compile(
    r"\b(?:bỏ qua|không tính) (?:mọi |các )?suy hao khác\b", re.I,
)
_UNSUPPORTED_RE = re.compile(
    rf"\b(?:{_COMPONENTS}|mối nối|dBm|dB|suy hao khác|không|ngoại trừ|sai|"
    r"làm tròn|xấp xỉ|khoảng|nếu|hoặc|thêm|phụ trội|mỗi đầu tuyến|mỗi phía|"
    r"khuếch đại|bộ chia|băng thông|độ trễ|tối đa|lớn hơn|nhỏ hơn|dưới|chỉ)\b",
    re.I,
)


def _text(value: str) -> str:
    return " ".join(normalize("NFKC", value).split())


def asks_optical_link_budget(question: QuestionInput) -> bool:
    """Identify questions asking which lengths meet an optical attenuation budget."""
    if question.question_type != QuestionType.MULTI_CHOICE:
        return False
    stem = _text(question.question_text)
    return bool(_OPTICAL_RE.search(stem) and _LENGTH_REQUEST_RE.search(stem))


def _decimal(value: str) -> Decimal:
    return Decimal(value.replace(" ", "").replace(",", "."))


def _number(value: Decimal) -> str:
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _display(value: Decimal) -> str:
    return _number(value).replace(".", ",")


def _constant(node: ast.expr) -> Decimal | None:
    return finite_decimal(node.value) if isinstance(node, ast.Constant) else None


def _signed_terms(node: ast.expr, sign: int = 1) -> Iterator[tuple[int, ast.expr]]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        yield from _signed_terms(node.left, sign)
        yield from _signed_terms(node.right, -sign if isinstance(node.op, ast.Sub) else sign)
    else:
        yield sign, node


@dataclass(frozen=True)
class VerifiedOpticalLimit:
    source_call_id: str
    verified_call_id: str


@dataclass(frozen=True)
class OpticalLinkBudgetPlan:
    budget_db: Decimal
    minimum_margin_db: Decimal
    losses: tuple[tuple[int, Decimal], ...]
    attenuation_db_per_km: Decimal
    options_km: tuple[tuple[AnswerLabel, Decimal], ...]
    precision: ClassVar[int] = 10

    @property
    def fixed_loss_db(self) -> Decimal:
        with localcontext() as context:
            context.prec = 64
            return sum((count * loss for count, loss in self.losses), Decimal(0))

    @property
    def fiber_loss_budget_db(self) -> Decimal:
        with localcontext() as context:
            context.prec = 64
            return self.budget_db - self.minimum_margin_db - self.fixed_loss_db

    @property
    def max_length_km(self) -> Decimal:
        with localcontext() as context:
            context.prec = 64
            return self.fiber_loss_budget_db / self.attenuation_db_per_km

    @property
    def expression(self) -> str:
        fixed = " + ".join(f"{count} * {_number(loss)}" for count, loss in self.losses)
        reserved = f"{_number(self.budget_db)} - {_number(self.minimum_margin_db)}"
        return f"({reserved} - ({fixed})) / {_number(self.attenuation_db_per_km)}"

    @property
    def eligible_labels(self) -> tuple[AnswerLabel, ...]:
        with localcontext() as context:
            context.prec = 64
            budget = self.fiber_loss_budget_db
            return tuple(canonicalize_answer_labels([
                label for label, length in self.options_km
                if length * self.attenuation_db_per_km <= budget
            ]))

    @property
    def displayed_limit(self) -> str:
        limit = self.max_length_km
        formatted = Decimal(format(limit, ".10g"))
        prefix = "≈ " if formatted != limit else ""
        return f"{prefix}{_display(formatted)} km"

    def rationale(self, labels: Sequence[AnswerLabel]) -> str:
        selected = ", ".join(label.value for label in labels)
        with localcontext() as context:
            context.prec = 64
            available = self.budget_db - self.fixed_loss_db
            margins = ", ".join(
                f"{label.value} còn {_display(available - length * self.attenuation_db_per_km)} dB"
                for label, length in sorted(self.options_km, key=lambda item: item[0].value)
                if label in labels
            )
        return (
            f"Suy hao cố định {_display(self.fixed_loss_db)} dB, "
            f"còn {_display(self.fiber_loss_budget_db)} dB cho sợi. "
            f"Chiều dài tối đa {self.displayed_limit}. Chọn {selected}. {margins}."
        )

    def _matches_fiber_loss_budget(self, node: ast.expr) -> bool:
        scalars: Counter[tuple[int, Decimal]] = Counter()
        products: Counter[tuple[Decimal, Decimal]] = Counter()
        for sign, term in _signed_terms(node):
            scalar = _constant(term)
            if scalar is not None:
                scalars[sign, scalar] += 1
                continue
            if sign != -1 or not isinstance(term, ast.BinOp) or not isinstance(term.op, ast.Mult):
                return False
            first, second = _constant(term.left), _constant(term.right)
            if first is None or second is None:
                return False
            products[min(first, second), max(first, second)] += 1
        return (
            scalars == Counter([(1, self.budget_db), (-1, self.minimum_margin_db)])
            and products == Counter(
                (min(Decimal(count), loss), max(Decimal(count), loss))
                for count, loss in self.losses
            )
        )

    def verify_limit(
        self, tool_history: Sequence[tuple[ToolCall, ToolResult]],
    ) -> VerifiedOpticalLimit | None:
        """Verify a complete calculation or a division using a previously verified dB value."""
        sources: list[tuple[int, GroundedQuantity]] = []
        for call, result in tool_history:
            data = tool_observation(call, result, tool_name="safe_calculator", tool_id="TL-019")
            if data is None or (value := finite_decimal(data.get("result"))) is None:
                continue
            try:
                args = SafeCalculatorInput.model_validate(call.arguments)
            except ValidationError:
                continue
            expression = args.expression.strip()
            if data.get("expression_parsed") != expression:
                continue
            try:
                body = ast.parse(expression, mode="eval").body
            except (SyntaxError, ValueError, RecursionError):
                continue

            if self._matches_fiber_loss_budget(body):
                if agrees_with_unit_value(self.fiber_loss_budget_db, value):
                    sources.append((call.step_index, GroundedQuantity(
                        value, "dB", "fiber_loss_budget", call.call_id,
                    )))
                continue
            if (
                not isinstance(body, ast.BinOp) or not isinstance(body.op, ast.Div)
                or _constant(body.right) != self.attenuation_db_per_km
            ):
                continue
            limit = self.max_length_km
            # The calculator rounds its float for display. Option coverage uses the
            # exact attenuation inequality, independently of this rounded observation.
            rounding = Decimal("0.5").scaleb(-args.precision)
            if value <= 0 or (
                abs(value - limit) > rounding and not agrees_with_unit_value(limit, value)
            ):
                continue
            if self._matches_fiber_loss_budget(body.left):
                return VerifiedOpticalLimit(call.call_id, call.call_id)
            numerator = _constant(body.left)
            for step_index, source in reversed(sources):
                if (
                    source.call_id is not None and source.call_id != call.call_id
                    and step_index < call.step_index and source.value == numerator
                ):
                    return VerifiedOpticalLimit(source.call_id, call.call_id)
        return None


def build_optical_link_budget_plan(question: QuestionInput) -> OpticalLinkBudgetPlan | None:
    """Parse an explicit inclusive margin and cover every option with a length."""
    if not asks_optical_link_budget(question):
        return None
    stem = _text(question.question_text)
    budgets = list(_BUDGET_RE.finditer(stem))
    margins = list(_MARGIN_RE.finditer(stem))
    rates = list(_RATE_RE.finditer(stem))
    components = list(_COMPONENT_RE.finditer(stem))
    if len(budgets) != 1 or len(margins) != 1 or len(rates) != 1 or not components:
        return None
    remainder = stem
    for pattern in (_BUDGET_RE, _MARGIN_RE, _RATE_RE, _COMPONENT_RE, _IGNORED_LOSS_RE):
        remainder = pattern.sub(" ", remainder)
    if re.search(r"\d", remainder) or _UNSUPPORTED_RE.search(remainder):
        return None
    if len({match["kind"].lower() for match in components}) != len(components):
        return None
    losses = []
    for match in components:
        count_text = match["count"].lower()
        count = int(count_text) if count_text.isdecimal() else _COUNTS[count_text]
        if count <= 0 or not match["kind"].lower().startswith(match["per"].lower()):
            return None
        losses.append((count, _decimal(match["value"])))
    rate = rates[0]
    units_per_km = convert_quantity(Decimal(1), "km", rate["unit"])
    if units_per_km is None or (attenuation := _decimal(rate["value"]) * units_per_km) <= 0:
        return None
    options = []
    for option in question.options:
        match = _OPTION_RE.fullmatch(_text(option.text))
        if match is None:
            return None
        length = convert_quantity(_decimal(match["value"]), match["unit"], "km")
        if length is None or length <= 0:
            return None
        options.append((option.label, length))
    plan = OpticalLinkBudgetPlan(
        _decimal(budgets[0]["value"]), _decimal(margins[0]["value"]),
        tuple(losses), attenuation, tuple(options),
    )
    if plan.fiber_loss_budget_db <= 0 or len(plan.expression) > MAX_EXPRESSION_LENGTH:
        return None
    return plan
