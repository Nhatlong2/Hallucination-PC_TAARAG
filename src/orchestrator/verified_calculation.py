"""Proof shared by bounded deterministic calculations and final tool alignment."""

from __future__ import annotations

import ast
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.contracts.models import (
    AnswerLabel,
    QuestionInput,
    QuestionType,
    ToolCall,
    ToolResult,
    canonicalize_answer_labels,
)
from src.tools.safe_math import MAX_EXPRESSION_LENGTH
from src.tools.schemas import P0_TOOL_SCHEMAS
from src.tools.unit_verification import tool_observation

_TOOL_IDS = {
    name: P0_TOOL_SCHEMAS[name][0] for name in (
        "safe_calculator", "bitwise_calculator", "convert_number_base",
        "unit_converter", "calculate_subnet", "check_same_subnet", "modbus_decoder",
    )
}


def _same_value(actual: Any, expected: Any) -> bool:
    """Compare JSON values strictly, including batched readings (True and 1.0 differ)."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same_value(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_value(a, e) for a, e in zip(actual, expected, strict=True)
        )
    if isinstance(expected, float) and not math.isfinite(expected):
        return False
    return actual == expected


def _calculator_output(value: float, precision: int) -> float:
    """Mirror TL-019 display precision only after deciding all options exactly."""
    if precision > 0 and 0 < abs(value) < 10 ** (-max(1, precision - 3)):
        return float(f"{value:.{max(precision, 6)}g}")
    return round(value, precision)


@dataclass(frozen=True)
class VerifiedPlan:
    """An independently derived answer, conditional on a specific P0 observation."""

    kind: str
    tool_name: str
    arguments: dict[str, Any]
    expected: dict[str, Any]
    labels: tuple[AnswerLabel, ...]
    rationale: str
    checks: dict[AnswerLabel, bool] | None = None
    unrounded_value: float | None = None

    def covers(self, question: QuestionInput) -> bool:
        """Require a verdict on every MC option, including the rejected ones."""
        available = {option.label for option in question.options}
        if (
            not self.labels or not self.rationale.strip()
            or self.labels != tuple(canonicalize_answer_labels(self.labels))
            or not available.issuperset(self.labels)
            or question.question_type == QuestionType.TRUE_FALSE
        ):
            return False
        if question.question_type == QuestionType.SINGLE_CHOICE and len(self.labels) != 1:
            return False
        if self.checks is None:
            return question.question_type == QuestionType.SINGLE_CHOICE
        return self.checks.keys() == available and all(
            verdict is (label in self.labels) for label, verdict in self.checks.items()
        )

    def matches(self, data: dict[str, Any]) -> bool:
        """Never accept a missing field, boolean-as-number or nonfinite result."""
        return bool(self.expected) and all(
            key in data and _same_value(data[key], expected)
            for key, expected in self.expected.items()
        )

    def _same_calculation(self, arguments: dict[str, Any], data: dict[str, Any]) -> bool:
        """Allow whitespace/parentheses and default precision on an E06 retry."""
        expression = arguments.get("expression")
        precision = arguments.get("precision", 6)
        if (
            self.unrounded_value is None or not math.isfinite(self.unrounded_value)
            or arguments.keys() - {"expression", "precision"}
            or type(precision) is not int or not 0 <= precision <= 10
            or not isinstance(expression, str) or len(expression) > MAX_EXPRESSION_LENGTH
            or data.get("expression_parsed") != expression.strip()
            or type(data.get("result")) is not float
        ):
            return False
        if expression.strip() != self.arguments["expression"]:
            try:
                submitted = ast.parse(expression.strip(), mode="eval")
                planned = ast.parse(self.arguments["expression"], mode="eval")
            except (ValueError, SyntaxError, RecursionError):
                return False
            if ast.dump(submitted) != ast.dump(planned):
                return False
        expected = _calculator_output(self.unrounded_value, precision)
        # A caller cannot force a coarse, ambiguous answer by lowering precision.
        return data["result"] == expected and expected == self.expected["result"]

    def verifies(self, call: ToolCall, result: ToolResult) -> bool:
        """Bind a result to the planned inputs, not just a coincidentally equal value."""
        tool_id = _TOOL_IDS.get(self.tool_name)
        if tool_id is None:
            return False
        data = tool_observation(call, result, tool_name=self.tool_name, tool_id=tool_id)
        if not isinstance(data, dict):
            return False
        if self.tool_name == "safe_calculator" and call.arguments != self.arguments:
            return self._same_calculation(call.arguments, data)
        return _same_value(call.arguments, self.arguments) and self.matches(data)


def scalar_plan(
    kind: str,
    expression: str,
    expected: float,
    labels: Sequence[AnswerLabel],
    rationale: str,
    precision: int = 10,
    *,
    checks: dict[AnswerLabel, bool] | None = None,
) -> VerifiedPlan:
    """Compare the independent value at TL-019 output precision; never round option tests."""
    value = _calculator_output(float(expected), precision)
    expression = expression.strip()
    return VerifiedPlan(
        kind=kind,
        tool_name="safe_calculator",
        arguments={"expression": expression, "precision": precision},
        expected={"result": value, "expression_parsed": expression},
        labels=tuple(canonicalize_answer_labels(labels)),
        rationale=rationale,
        checks=checks,
        unrounded_value=float(expected),
    )
