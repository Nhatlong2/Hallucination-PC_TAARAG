"""Safe deterministic AST arithmetic evaluator (0B, zero eval/exec).

Uses ``ast.parse(..., mode="eval")`` with a strict whitelist of numeric
constants, basic arithmetic operators, and elementary math functions.
Rejects attributes, subscripts, lambdas, strings, unknown names, excessive
expression depth, and DoS exponentiation payloads.
"""

from __future__ import annotations

import ast
import math
from typing import Callable

from .units import SPEED_OF_LIGHT_M_S

MAX_EXPR_LENGTH = 256
MAX_AST_NODES = 64
MAX_AST_DEPTH = 16
MAX_EXPONENT_ABS = 300.0
MAX_RESULT_ABS = 1e300

_ALLOWED_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "c": SPEED_OF_LIGHT_M_S,
}


def _safe_pow(base: float, exp: float) -> float:
    if abs(exp) > MAX_EXPONENT_ABS:
        raise ValueError(f"Exponent magnitude {abs(exp)} exceeds safe limit {MAX_EXPONENT_ABS}.")
    if base == 0.0 and exp < 0.0:
        raise ValueError("Zero cannot be raised to a negative power.")
    if base < 0.0 and not float(exp).is_integer():
        raise ValueError("Negative base with fractional exponent produces complex number.")
    if abs(base) > 1.0 and exp > 0.0:
        # Guard against overflow before computing huge integer powers (e.g. 10**10000)
        if exp * math.log10(abs(base)) > 300.0:
            raise ValueError("Power result exceeds safe magnitude limit (1e300).")
    try:
        res = float(base) ** float(exp)
    except OverflowError as exc:
        raise ValueError("Arithmetic overflow in power operation.") from exc
    if not math.isfinite(res) or abs(res) > MAX_RESULT_ABS:
        raise ValueError("Power result is non-finite or exceeds safe magnitude limit.")
    return res


def _safe_log(x: float, base: float | None = None) -> float:
    if x <= 0.0:
        raise ValueError("Logarithm domain error: x must be > 0.")
    if base is None:
        return math.log(x)
    if base <= 0.0 or base == 1.0:
        raise ValueError("Logarithm base must be > 0 and != 1.")
    return math.log(x, base)


def _safe_log2(x: float) -> float:
    if x <= 0.0:
        raise ValueError("log2 domain error: x must be > 0.")
    return math.log2(x)


def _safe_log10(x: float) -> float:
    if x <= 0.0:
        raise ValueError("log10 domain error: x must be > 0.")
    return math.log10(x)


def _safe_sqrt(x: float) -> float:
    if x < 0.0:
        raise ValueError("sqrt domain error: x must be >= 0.")
    return math.sqrt(x)


def _safe_round(x: float, ndigits: float | None = None) -> float:
    if ndigits is None:
        return float(round(x))
    if not float(ndigits).is_integer() or abs(ndigits) > 15:
        raise ValueError("round ndigits must be an integer within [-15, 15].")
    return float(round(x, int(ndigits)))


_ALLOWED_FUNCTIONS: dict[str, tuple[Callable[..., float], int, int]] = {
    # name: (callable, min_args, max_args)
    "sqrt": (_safe_sqrt, 1, 1),
    "log": (_safe_log, 1, 2),
    "log2": (_safe_log2, 1, 1),
    "log10": (_safe_log10, 1, 1),
    "abs": (lambda x: float(abs(x)), 1, 1),
    "round": (_safe_round, 1, 2),
    "ceil": (lambda x: float(math.ceil(x)), 1, 1),
    "floor": (lambda x: float(math.floor(x)), 1, 1),
    "min": (lambda *xs: float(min(xs)), 1, 16),
    "max": (lambda *xs: float(max(xs)), 1, 16),
    "pow": (_safe_pow, 2, 2),
}


def _check_value(val: float) -> float:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        raise ValueError("Non-numeric result produced.")
    fval = float(val)
    if not math.isfinite(fval) or abs(fval) > MAX_RESULT_ABS:
        raise ValueError("Arithmetic result is non-finite or exceeds safe magnitude limit.")
    return fval


def _eval_node(node: ast.AST, depth: int) -> float:
    if depth > MAX_AST_DEPTH:
        raise ValueError(f"Expression nesting depth exceeds safe limit ({MAX_AST_DEPTH}).")

    if isinstance(node, ast.Expression):
        return _eval_node(node.body, depth + 1)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
        return _check_value(float(node.value))

    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_CONSTANTS:
            return _ALLOWED_CONSTANTS[node.id]
        raise ValueError(f"Disallowed identifier: {node.id!r}")

    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand, depth + 1)
        if isinstance(node.op, ast.UAdd):
            return _check_value(+operand)
        if isinstance(node.op, ast.USub):
            return _check_value(-operand)
        raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, depth + 1)
        right = _eval_node(node.right, depth + 1)
        if isinstance(node.op, ast.Add):
            return _check_value(left + right)
        if isinstance(node.op, ast.Sub):
            return _check_value(left - right)
        if isinstance(node.op, ast.Mult):
            return _check_value(left * right)
        if isinstance(node.op, ast.Div):
            if right == 0.0:
                raise ValueError("Division by zero.")
            return _check_value(left / right)
        if isinstance(node.op, ast.FloorDiv):
            if right == 0.0:
                raise ValueError("Floor division by zero.")
            return _check_value(left // right)
        if isinstance(node.op, ast.Mod):
            if right == 0.0:
                raise ValueError("Modulo by zero.")
            return _check_value(left % right)
        if isinstance(node.op, ast.Pow):
            return _check_value(_safe_pow(left, right))
        raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct whitelisted function calls are allowed.")
        if node.keywords:
            raise ValueError("Keyword arguments are not permitted in safe math expressions.")
        func_name = node.func.id
        if func_name not in _ALLOWED_FUNCTIONS:
            raise ValueError(f"Disallowed function call: {func_name!r}")
        fn, min_args, max_args = _ALLOWED_FUNCTIONS[func_name]
        if not (min_args <= len(node.args) <= max_args):
            raise ValueError(
                f"Function {func_name!r} expects {min_args}..{max_args} args, got {len(node.args)}."
            )
        eval_args = [_eval_node(arg, depth + 1) for arg in node.args]
        return _check_value(fn(*eval_args))

    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def safe_eval_math(expr: str) -> float:
    """Safely evaluate a pure mathematical expression using an AST whitelist.

    Strictly forbids ``eval()``, ``exec()``, ``__import__()``, attribute access,
    subscripts, lambdas, strings, and resource-exhaustion exponentiation.
    """
    if not isinstance(expr, str):
        raise ValueError("Expression must be a string.")
    cleaned = expr.strip()
    if not cleaned:
        raise ValueError("Expression must not be empty.")
    if len(cleaned) > MAX_EXPR_LENGTH:
        raise ValueError(f"Expression length exceeds safe limit ({MAX_EXPR_LENGTH}).")
    if "__" in cleaned:
        raise ValueError("Dunder tokens are strictly forbidden.")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid mathematical syntax: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        raise ValueError(f"Expression complexity ({node_count} nodes) exceeds limit ({MAX_AST_NODES}).")

    return _eval_node(tree, depth=0)
