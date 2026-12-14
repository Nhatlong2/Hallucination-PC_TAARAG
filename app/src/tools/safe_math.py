"""AST-Based Safe Mathematical Calculator ``TL-019 safe_calculator`` (M4-T03).

Implements ``docs/TOOL_CALLING_SPEC.md §6`` and ``docs/TECHNICAL_DESIGN_DOCUMENT.md §17.1``
(``CON-011``, ``NFR-006``, ``TC-UNIT-003``) with **0 neural parameters**:
- Strictly uses ``ast.parse(expr, mode="eval")`` — ZERO ``eval()`` or ``exec()``.
- Allowlists ONLY arithmetic nodes (``+``, ``-``, ``*``, ``/``, ``//``, ``%``, ``**``),
  numeric constants (``int``/``float``, excluding ``bool``/``str``), safe math functions
  (``log``, ``log2``, ``log10``, ``ln``, ``sqrt``, ``abs``, ``ceil``, ``floor``, ``round``, ``min``,
  ``max``), and constants (``pi``, ``e``).
- Enforces hard anti-DoS caps: expression length ``<= 256``, AST depth ``<= 16``,
  AST node count ``<= 128``, exponent ``abs(exp) <= 100``, base ``abs(base) <= 1e12``.
  Positive exponents up to 100,000 are allowed for ``abs(base) <= 1``.
- Immediately rejects any disallowed syntax, attribute access, subscript, lambda, dunder
  token, unknown function, or excessive exponentiation with ``ERR_SECURITY_BLOCKED``
  in ``< 100 ms``.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable
from typing import Any

from src.tools.base import BaseTool, ToolErrorCode, ToolExecutionError
from src.tools.schemas import SafeCalculatorInput, SafeCalculatorOutput

MAX_EXPRESSION_LENGTH = 256
MAX_AST_DEPTH = 16
MAX_AST_NODES = 128
MAX_EXPONENT_ABS = 100.0
MAX_DECAY_EXPONENT = 100_000
MAX_POWER_BASE_ABS = 1e12
MAX_LOG10_MAGNITUDE = 300.0
MAX_CALL_ARGS = 16

ALLOWED_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_UNARY_FUNCTIONS: dict[str, Callable[[float], float]] = {
    "log2": math.log2,
    "log10": math.log10,
    "ln": math.log,
    "sqrt": math.sqrt,
    "abs": abs,
    "ceil": lambda x: float(math.ceil(x)),
    "floor": lambda x: float(math.floor(x)),
}

ALLOWED_FUNCTION_NAMES: frozenset[str] = frozenset(
    {*_UNARY_FUNCTIONS.keys(), "log", "round", "min", "max"}
)


def _ensure_finite_float(value: Any, *, context: str) -> float:
    if isinstance(value, complex):
        raise ToolExecutionError(
            ToolErrorCode.ERR_COMPUTATION_ERROR,
            f"Complex result not supported during {context}.",
        )
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ToolExecutionError(
            ToolErrorCode.ERR_COMPUTATION_ERROR,
            f"Numeric overflow/error during {context}: {exc}",
        ) from exc
    if not math.isfinite(out):
        raise ToolExecutionError(
            ToolErrorCode.ERR_COMPUTATION_ERROR,
            f"Non-finite numeric result ({out}) during {context}.",
        )
    return out


class SafeASTEvaluator:
    """Strict allowlist Python AST evaluator for deterministic engineering arithmetic."""

    def __init__(
        self,
        *,
        max_depth: int = MAX_AST_DEPTH,
        max_nodes: int = MAX_AST_NODES,
        max_exponent_abs: float = MAX_EXPONENT_ABS,
        max_power_base_abs: float = MAX_POWER_BASE_ABS,
    ) -> None:
        self.max_depth = int(max_depth)
        self.max_nodes = int(max_nodes)
        self.max_exponent_abs = float(max_exponent_abs)
        self.max_power_base_abs = float(max_power_base_abs)

    def evaluate(self, expression: str) -> tuple[float, str]:
        """Parse and safely evaluate ``expression``, returning ``(result_float, cleaned_expr)``."""
        cleaned = expression.strip()
        if not cleaned:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                "Expression must not be blank.",
            )
        if len(cleaned) > MAX_EXPRESSION_LENGTH:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Expression length ({len(cleaned)}) exceeds {MAX_EXPRESSION_LENGTH} characters.",
            )
        if "__" in cleaned:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                "Dunder tokens ('__') are strictly forbidden in safe_calculator (CON-011).",
            )

        try:
            tree = ast.parse(cleaned, mode="eval")
        except (RecursionError, MemoryError) as exc:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"Expression nesting rejected for safety: {exc}",
            ) from exc
        except SyntaxError as exc:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Invalid arithmetic syntax in expression: {exc.msg}",
            ) from exc

        node_count = sum(1 for _ in ast.walk(tree))
        if node_count > self.max_nodes:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"Expression AST node count ({node_count}) exceeds safety cap ({self.max_nodes}).",
            )

        result = self._eval_node(tree, depth=0)
        return _ensure_finite_float(result, context="final evaluation"), cleaned

    def _eval_node(self, node: ast.AST, *, depth: int) -> float:
        if depth > self.max_depth:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"Expression AST depth exceeds safety cap ({self.max_depth}).",
            )

        if isinstance(node, ast.Expression):
            return self._eval_node(node.body, depth=depth + 1)

        if isinstance(node, ast.Constant):
            val = node.value
            # bool is a subclass of int in Python; explicitly reject booleans, strings, bytes, None
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ToolExecutionError(
                    ToolErrorCode.ERR_SECURITY_BLOCKED,
                    f"Unsupported constant type {type(val).__name__!r} in safe_calculator.",
                )
            return _ensure_finite_float(val, context="constant")

        if isinstance(node, ast.Name):
            if node.id in ALLOWED_CONSTANTS:
                return ALLOWED_CONSTANTS[node.id]
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"Identifier {node.id!r} is not in the safe_calculator allowlist.",
            )

        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand, depth=depth + 1)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"Unary operator {type(node.op).__name__!r} is not allowed.",
            )

        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, depth=depth + 1)
            right = self._eval_node(node.right, depth=depth + 1)
            return self._apply_binop(node.op, left, right)

        if isinstance(node, ast.Call):
            return self._eval_call(node, depth=depth + 1)

        # Reject Attribute, Subscript, Lambda, Comprehensions, Containers, etc.
        raise ToolExecutionError(
            ToolErrorCode.ERR_SECURITY_BLOCKED,
            f"Disallowed AST node {type(node).__name__!r} in safe_calculator (CON-011).",
        )

    def _apply_binop(self, op: ast.operator, left: float, right: float) -> float:
        if isinstance(op, ast.Add):
            return _ensure_finite_float(left + right, context="addition")
        if isinstance(op, ast.Sub):
            return _ensure_finite_float(left - right, context="subtraction")
        if isinstance(op, ast.Mult):
            return _ensure_finite_float(left * right, context="multiplication")
        if isinstance(op, ast.Div):
            if right == 0.0:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_COMPUTATION_ERROR,
                    "Division by zero.",
                )
            return _ensure_finite_float(left / right, context="division")
        if isinstance(op, ast.FloorDiv):
            if right == 0.0:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_COMPUTATION_ERROR,
                    "Floor division by zero.",
                )
            return _ensure_finite_float(left // right, context="floor division")
        if isinstance(op, ast.Mod):
            if right == 0.0:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_COMPUTATION_ERROR,
                    "Modulo by zero.",
                )
            return _ensure_finite_float(left % right, context="modulo")
        if isinstance(op, ast.Pow):
            cap = self.max_exponent_abs
            # (1-p)**n stays bounded. Keep the tighter cap for reciprocals and growth.
            if abs(left) <= 1.0 and right > 0.0 and cap == MAX_EXPONENT_ABS:
                cap = MAX_DECAY_EXPONENT
            if abs(right) > cap:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_SECURITY_BLOCKED,
                    f"Exponent {right} exceeds safety cap (|exp| <= {int(cap)}).",
                )
            if abs(left) > self.max_power_base_abs:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_SECURITY_BLOCKED,
                    f"Power base {left} exceeds safety cap "
                    f"(|base| <= {self.max_power_base_abs:g}).",
                )
            if left == 0.0 and right < 0.0:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_COMPUTATION_ERROR,
                    "Zero cannot be raised to a negative power.",
                )
            if left < 0.0 and not float(right).is_integer():
                raise ToolExecutionError(
                    ToolErrorCode.ERR_COMPUTATION_ERROR,
                    "Negative base raised to non-integer exponent produces complex value.",
                )
            if abs(left) > 1.0 and right > 0.0:
                est_log10 = right * math.log10(abs(left))
                if est_log10 > MAX_LOG10_MAGNITUDE:
                    raise ToolExecutionError(
                        ToolErrorCode.ERR_SECURITY_BLOCKED,
                        "Exponentiation result magnitude exceeds float safety cap (10^300).",
                    )
            try:
                val = math.pow(left, right) if left >= 0.0 else (left ** int(right))
            except (OverflowError, ValueError) as exc:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_COMPUTATION_ERROR,
                    f"Power computation error: {exc}",
                ) from exc
            return _ensure_finite_float(val, context="exponentiation")

        if isinstance(op, ast.BitXor):
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                "Binary operator 'BitXor' ('^') is not allowed. "
                "Use '**' for exponentiation (e.g., 0.99 ** 60).",
            )

        raise ToolExecutionError(
            ToolErrorCode.ERR_SECURITY_BLOCKED,
            f"Binary operator {type(op).__name__!r} is not allowed.",
        )

    def _eval_call(self, node: ast.Call, *, depth: int) -> float:
        if not isinstance(node.func, ast.Name):
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                "Only direct allowlisted function calls are permitted (attribute calls blocked).",
            )
        func_name = node.func.id
        if func_name not in ALLOWED_FUNCTION_NAMES:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"Function {func_name!r} is not in the safe_calculator allowlist (CON-011).",
            )
        if node.keywords:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                "Keyword arguments are not permitted in safe_calculator calls.",
            )
        if len(node.args) > MAX_CALL_ARGS:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"Too many arguments ({len(node.args)}) passed to {func_name!r}.",
            )
        for raw_arg in node.args:
            if isinstance(raw_arg, ast.Starred):
                raise ToolExecutionError(
                    ToolErrorCode.ERR_SECURITY_BLOCKED,
                    "Starred argument unpacking is forbidden in safe_calculator.",
                )

        args = [self._eval_node(arg, depth=depth + 1) for arg in node.args]

        if func_name in _UNARY_FUNCTIONS:
            if len(args) != 1:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Function {func_name!r} requires exactly 1 argument, got {len(args)}.",
                )
            try:
                res = _UNARY_FUNCTIONS[func_name](args[0])
            except (ValueError, OverflowError) as exc:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_COMPUTATION_ERROR,
                    f"Math domain error in {func_name}({args[0]}): {exc}",
                ) from exc
            return _ensure_finite_float(res, context=f"call {func_name}")

        if func_name == "log":
            if len(args) not in (1, 2):
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    "log requires a value and an optional base.",
                )
            try:
                return _ensure_finite_float(math.log(*args), context="call log")
            except (ValueError, ZeroDivisionError) as exc:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_COMPUTATION_ERROR,
                    "log requires a positive value and a positive base different from 1.",
                ) from exc

        if func_name == "round":
            if len(args) == 1:
                return float(round(args[0]))
            if len(args) == 2:
                if not float(args[1]).is_integer() or abs(args[1]) > 12:
                    raise ToolExecutionError(
                        ToolErrorCode.ERR_INVALID_ARGS,
                        f"round() precision must be an integer in [-12, 12], got {args[1]}.",
                    )
                return float(round(args[0], int(args[1])))
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Function 'round' accepts 1 or 2 arguments, got {len(args)}.",
            )

        if func_name in ("min", "max"):
            if len(args) < 1:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Function {func_name!r} requires at least 1 argument.",
                )
            return float(min(args) if func_name == "min" else max(args))

        raise ToolExecutionError(
            ToolErrorCode.ERR_SECURITY_BLOCKED,
            f"Unsupported function call {func_name!r}.",
        )


class SafeCalculatorTool(BaseTool):
    """``TL-019 safe_calculator``: AST-sandboxed calculator with zero ``eval()``/``exec()``."""

    tool_id = "TL-019"
    name = "safe_calculator"
    priority = "P0"
    description = (
        "Máy tính biểu thức toán học tất định dựa trên Python AST an toàn (cấm eval/exec), "
        "hỗ trợ số học cơ bản, log(x), log(x, base), log2/log10/ln/sqrt/abs/ceil/floor/"
        "round/min/max, hằng pi/e."
    )
    timeout_s = 1.5
    input_model = SafeCalculatorInput
    output_model = SafeCalculatorOutput
    is_stub = False

    def __init__(self, evaluator: SafeASTEvaluator | None = None) -> None:
        self._evaluator = evaluator or SafeASTEvaluator()

    def execute(self, validated_input: SafeCalculatorInput) -> SafeCalculatorOutput:
        result_val, cleaned_expr = self._evaluator.evaluate(validated_input.expression)
        precision = int(validated_input.precision)
        if precision > 0 and 0.0 < abs(result_val) < 10 ** (-max(1, precision - 3)):
            # Keep significant digits when fixed decimal places would erase small results.
            sig_digits = max(precision, 6)
            rounded = float(f"{result_val:.{sig_digits}g}")
            formatted = f"{rounded:.{sig_digits}g}"
        else:
            rounded = round(result_val, precision)
            if rounded == 0.0:
                rounded = 0.0  # avoid '-0.0'
            formatted = f"{rounded:.{precision}f}"
        return SafeCalculatorOutput(
            result=rounded,
            formatted=formatted,
            expression_parsed=cleaned_expr,
        )


def create_safe_math_tools() -> list[BaseTool]:
    """Instantiate all P0 safe-math tools (``TL-019 safe_calculator``)."""
    return [SafeCalculatorTool()]
