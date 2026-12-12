"""Verified total DC power for equal resistors across the same parallel nodes."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import ClassVar
from unicodedata import normalize

from src.contracts.models import AnswerLabel, QuestionInput, QuestionType, ToolCall, ToolResult
from src.tools.safe_math import MAX_EXPRESSION_LENGTH
from src.tools.unit_verification import (
    GroundedQuantity,
    agrees_with_unit_value,
    convert_quantity,
    finite_decimal,
    tool_observation,
)

_COUNTS = {
    word: i for i, word in enumerate(
        ("một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười"), 1
    )
}
_COUNTS.update({"one": 1, "two": 2, "three": 3, "four": 4})
_COUNT = rf"(?:{'|'.join(_COUNTS)}|[0-9]{{1,2}})"
_RESISTORS = r"(?:điện trở(?: kết thúc)?|(?:identical )?resistors?)"
_COUNT_RE = re.compile(rf"\b(?P<count>{_COUNT}) {_RESISTORS}\b", re.I)
_NUMBER = r"[+−-]?[0-9]{1,12}(?:[.,][0-9]{1,10})?"
_RESISTANCE = re.compile(
    rf"\b(?P<count>{_COUNT}) {_RESISTORS} "
    r"(?:(?:bằng nhau|giống nhau|mỗi cái|đều|each|of|có giá trị|có) )*"
    rf"(?P<value>{_NUMBER}) *(?P<unit>(?-i:k?Ω|k?ohms?))(?!\w)",
    re.I,
)
_VOLTAGE = re.compile(rf"(?<![\w.,+−-])(?P<value>{_NUMBER}) *(?P<unit>mV|kV|V)(?![\w/])")
_VOLTAGE_CONTEXT = re.compile(r"\b(?:điện áp|hiệu điện thế|voltage|potential difference)\b", re.I)
_PARALLEL = re.compile(r"\b(?:mắc song song|nối song song|in parallel)\b", re.I)
_TOTAL_POWER = re.compile(
    r"\b(?:tổng(?: cộng)? công suất|công suất(?: tiêu tán)? tổng(?: cộng)?|"
    r"total (?:dissipated )?power)\b",
    re.I,
)
_POWER_UNIT = r"(?:mW|kW|MW|W)"
_TARGET_UNIT = re.compile(
    rf"\b(?i:theo|bằng|đơn vị(?: là)?|bao nhiêu|in) (?P<unit>{_POWER_UNIT})(?!\w)"
)
_POWER_OPTION = re.compile(rf"(?P<value>{_NUMBER}) *(?P<unit>{_POWER_UNIT})\.?")
_PARTIAL = re.compile(
    r"\b(?:(?:(?:trên|của|qua|cho) )?(?:mỗi|từng|một|riêng) (?:điện trở|nhánh)|"
    r"per (?:resistor|branch)|one resistor|one branch)\b",
    re.I,
)
_IGNORABLE = re.compile(
    r"\b(?:RS[- ]?(?:232|422|485)|không đổi|"
    r"bỏ qua điện trở (?:đường )?dây(?: và (?:mọi|các) tải khác)?|"
    r"ignore (?:the )?wire resistance(?: and (?:all )?other loads)?)\b",
    re.I,
)
_UNSUPPORTED = re.compile(
    r"\b(?:không|ngoại trừ|not|except|nối tiếp|series|hỗn hợp|"
    r"xoay chiều|ac|rms|xung|hiệu dụng|đỉnh|peak|biên độ|"
    r"chia đôi|chia đều|một nửa|half|"
    r"thêm|bổ sung|riêng|chỉ|bỏ qua|tải khác|tụ điện|cuộn cảm|máy biến áp|"
    r"làm tròn|rounding|approximately|xấp xỉ|khoảng|"
    r"nếu|if|trường hợp|thay bằng|chuyển sang|hoặc|or|"
    r"sai|khác nhau|biến đổi|thay đổi)\b",
    re.I,
)


def _text(question: QuestionInput) -> str:
    return " ".join(normalize("NFKC", question.question_text).replace("\x60", "").split())


def asks_parallel_power(question: QuestionInput) -> bool:
    """Detect total-power requests, leaving per-branch questions to their own flow."""
    text = _text(question)
    ask = _TOTAL_POWER.search(text)
    return bool(ask and _PARALLEL.search(text) and not _PARTIAL.search(text[ask.start():]))


def _decimal(literal: str) -> Decimal:
    return Decimal(literal.replace("−", "-").replace(",", "."))


def _count(raw: str) -> int:
    return int(raw) if raw.isdecimal() else _COUNTS[raw.lower()]


def _plain(value: Decimal) -> str:
    return format(value.normalize(), "f")


def _display(value: Decimal) -> str:
    return _plain(value).replace(".", ",")


def _literal(node: ast.expr, value: Decimal) -> bool:
    if isinstance(node, ast.Constant):
        return finite_decimal(node.value) == value
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        number = finite_decimal(node.operand.value)
        if number is not None:
            if isinstance(node.op, ast.USub):
                return -number == value
            if isinstance(node.op, ast.UAdd):
                return number == value
    return False


def _factors(node: ast.expr) -> tuple[tuple[ast.expr, ast.expr], ...]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return ((node.left, node.right), (node.right, node.left))
    return ()


@dataclass(frozen=True)
class ParallelPowerPlan:
    count: int
    resistance: Decimal
    voltage: Decimal
    output_unit: str
    options_watts: tuple[tuple[AnswerLabel, Decimal, str], ...]
    precision: ClassVar[int] = 10

    @property
    def equivalent_resistance(self) -> Decimal:
        return self.resistance / self.count

    @property
    def watts(self) -> Decimal:
        return self.count * self.voltage**2 / self.resistance

    @property
    def expression(self) -> str:
        volts = _plain(self.voltage)
        voltage_operand = f"({volts})" if self.voltage < 0 else volts
        watts = f"({voltage_operand} ** 2) / ({_plain(self.resistance)} / {self.count})"
        factor = convert_quantity(Decimal(1), "W", self.output_unit)
        return f"({watts}) * {_plain(factor)}" if factor is not None and factor != 1 else watts

    def matching_label(self) -> AnswerLabel | None:
        matches = [
            (label, unit) for label, watts, unit in self.options_watts
            if agrees_with_unit_value(self.watts, watts)
        ]
        if len(matches) != 1:
            return None
        label, unit = matches[0]
        return label if unit == self.output_unit else None

    def has_unique_match(self) -> bool:
        return self.matching_label() is not None

    def _voltage_squared(self, node: ast.expr) -> bool:
        return (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Pow)
            and _literal(node.left, self.voltage)
            and _literal(node.right, Decimal(2))
        ) or any(
            _literal(left, self.voltage) and _literal(right, self.voltage)
            for left, right in _factors(node)
        )

    def _ohm_division(self, node: ast.expr) -> bool:
        return (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and _literal(node.left, self.resistance)
            and _literal(node.right, Decimal(self.count))
        )

    def _matches_watts(self, node: ast.expr) -> bool:
        count = Decimal(self.count)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            numerator, denominator = node.left, node.right
            if self._voltage_squared(numerator) and (
                self._ohm_division(denominator)
                or _literal(denominator, self.equivalent_resistance)
            ):
                return True
            if _literal(denominator, self.resistance):
                return any(
                    _literal(first, count) and self._voltage_squared(second)
                    for first, second in _factors(numerator)
                )
        for first, second in _factors(node):
            if (
                _literal(first, count)
                and isinstance(second, ast.BinOp)
                and isinstance(second.op, ast.Div)
                and self._voltage_squared(second.left)
                and _literal(second.right, self.resistance)
            ) or (
                self._voltage_squared(first)
                and isinstance(second, ast.BinOp)
                and isinstance(second.op, ast.Div)
                and _literal(second.left, count)
                and _literal(second.right, self.resistance)
            ):
                return True
        return False

    def matches_expression(self, expression: str, unit: str) -> bool:
        expression = expression.strip()
        if not expression or len(expression) > MAX_EXPRESSION_LENGTH:
            return False
        try:
            body = ast.parse(expression, mode="eval").body
        except (SyntaxError, ValueError, RecursionError):
            return False
        factor = convert_quantity(Decimal(1), "W", unit)
        if factor is None:
            return False
        if factor == 1:
            return self._matches_watts(body)
        return any(
            _literal(term, factor) and self._matches_watts(watts)
            for term, watts in _factors(body)
        ) or (
            isinstance(body, ast.BinOp)
            and isinstance(body.op, ast.Div)
            and _literal(body.right, Decimal(1) / factor)
            and self._matches_watts(body.left)
        )

    def verified_calculation(
        self, call: ToolCall, result: ToolResult, unit: str,
    ) -> GroundedQuantity | None:
        data = tool_observation(call, result, tool_name="safe_calculator", tool_id="TL-019")
        expression = call.arguments.get("expression")
        expected = convert_quantity(self.watts, "W", unit)
        if (
            data is None
            or not isinstance(expression, str)
            or data.get("expression_parsed") != expression.strip()
            or expected is None
            or not self.matches_expression(expression, unit)
            or not agrees_with_unit_value(expected, data.get("result"))
            or (value := finite_decimal(data.get("result"))) is None
        ):
            return None
        return GroundedQuantity(value, unit, "total_power", call.call_id)

    def resolve(self, quantity: GroundedQuantity) -> tuple[AnswerLabel, str] | None:
        label = self.matching_label()
        watts = convert_quantity(quantity.value, quantity.unit, "W")
        converted = convert_quantity(self.watts, "W", self.output_unit)
        if (
            label is None or quantity.role != "total_power" or watts is None or converted is None
            or not agrees_with_unit_value(self.watts, watts)
        ):
            return None
        target = f" = {_display(converted)} {self.output_unit}" if self.output_unit != "W" else ""
        rationale = (
            f"R_eq = {_display(self.equivalent_resistance)} Ω. "
            f"P_tổng = V² / R_eq = {_display(self.watts)} W{target}. Chọn {label.value}."
        )
        return label, rationale


def build_parallel_power_plan(question: QuestionInput) -> ParallelPowerPlan | None:
    """Use equal resistors and the shared voltage only for an explicit total-power target."""
    if question.question_type != QuestionType.SINGLE_CHOICE or not asks_parallel_power(question):
        return None
    text = _text(question)
    ask = _TOTAL_POWER.search(text)
    if ask is None:
        return None
    targets = set(_TARGET_UNIT.findall(text[ask.start():]))
    resistors = list(_RESISTANCE.finditer(text))
    voltages = list(_VOLTAGE.finditer(text))
    if (
        len(targets) != 1 or len(resistors) != 1 or len(voltages) != 1
        or not _VOLTAGE_CONTEXT.search(text)
    ):
        return None
    circuit, supply = resistors[0], voltages[0]
    topology = _PARALLEL.search(text, circuit.end())
    if topology is None or not re.fullmatch(
        r"[ ,]*(?:(?:được|đều|are|connected) )*", text[circuit.end():topology.start()], re.I,
    ):
        return None
    count = _count(circuit["count"])
    resistance = _decimal(circuit["value"])
    if circuit["unit"].lower().startswith("k"):
        resistance *= 1000
    voltage = convert_quantity(_decimal(supply["value"]), supply["unit"], "V")
    if count < 2 or resistance <= 0 or voltage is None or voltage == 0:
        return None
    counts = {_count(match["count"]) for match in _COUNT_RE.finditer(text)}
    if counts != {count}:
        return None
    remainder = _COUNT_RE.sub(" ", _VOLTAGE.sub(" ", _RESISTANCE.sub(" ", text)))
    remainder = _IGNORABLE.sub(" ", remainder)
    if re.search(r"\d", remainder) or _UNSUPPORTED.search(remainder):
        return None
    options = []
    for option in question.options:
        match = _POWER_OPTION.fullmatch(normalize("NFKC", option.text).strip())
        if match is None:
            return None
        watts = convert_quantity(_decimal(match["value"]), match["unit"], "W")
        if watts is None:
            return None
        options.append((option.label, watts, match["unit"]))
    return ParallelPowerPlan(count, resistance, voltage, targets.pop(), tuple(options))
