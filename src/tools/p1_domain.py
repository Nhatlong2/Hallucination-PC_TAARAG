"""Conditional P1 Domain Engineering Tools (M6-T01 — 0 Neural Parameters).

Implements ``docs/TOOL_CALLING_SPEC.md §3–§4`` (kept disabled in MVP ``tools_policy.yaml``
until Public Set evidence justifies enabling):
- ``TL-008 analyze_routing_table``: IPv4 Longest Prefix Match -> lowest Administrative
  Distance -> lowest Metric.
- ``TL-013 plc_logic_evaluator``: AST-sandboxed boolean/ladder evaluator supporting
  ``AND``, ``OR``, ``NOT``, ``XOR``, ``NAND``, ``NOR``, and ``SR``/``RS`` latch gates
  over PLC tags (``I0.0``, ``M0.1``, ``I0_0``, ``Q0_0``). Strictly ZERO ``eval()``/``exec()``;
  rejects dunders, attribute access, and unauthorized calls with ``ERR_SECURITY_BLOCKED``
  (``TC-UNIT-003``).
- ``TL-014 electrical_calculator``: deterministic industrial electrical formulas (Ohm's law,
  DC power, 3-phase AC power, 4-20 mA current loop, parallel resistance, dB ratio).
"""

from __future__ import annotations

import ast
import ipaddress
import math
import re
from typing import Any

from src.tools.base import BaseTool, ToolErrorCode, ToolExecutionError
from src.tools.schemas import (
    AnalyzeRoutingTableInput,
    AnalyzeRoutingTableOutput,
    ElectricalCalculatorInput,
    ElectricalCalculatorOutput,
    PLCLogicEvaluatorInput,
    PLCLogicEvaluatorOutput,
)

MAX_PLC_EXPRESSION_LENGTH = 256
MAX_PLC_AST_DEPTH = 16
MAX_PLC_AST_NODES = 128

_PLC_TAG_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:\.[0-9]+)?$")
_PLC_ALLOWED_GATE_FUNCS: frozenset[str] = frozenset({"XOR", "NAND", "NOR", "SR", "RS"})
_PLC_FORBIDDEN_CHARS_RE = re.compile(r"[\[\]{}'\";:@\\]")
_PLC_CALL_NAME_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_PLC_SUSPICIOUS_IDENT_RE = re.compile(
    r"\b(?:import|eval|exec|compile|open|lambda|class|def|getattr|setattr|delattr|"
    r"globals|locals|builtins|vars|dir|input|breakpoint|subprocess|os|sys)\b",
    flags=re.IGNORECASE,
)


def _ensure_finite(value: float, *, label: str) -> float:
    if not math.isfinite(value):
        raise ToolExecutionError(
            ToolErrorCode.ERR_COMPUTATION_ERROR,
            f"Non-finite numeric result for {label}: {value}",
        )
    return value


# ---------------------------------------------------------------------------
# TL-008: analyze_routing_table (P1)
# ---------------------------------------------------------------------------


class AnalyzeRoutingTableTool(BaseTool):
    """``TL-008 analyze_routing_table``: IPv4 LPM -> AD -> Metric route selector."""

    tool_id = "TL-008"
    name = "analyze_routing_table"
    priority = "P1"
    description = (
        "Xác định tuyến đường IPv4 được chọn theo thứ tự chuẩn Longest Prefix Match (LPM) -> "
        "Administrative Distance thấp nhất -> Metric thấp nhất."
    )
    timeout_s = 1.5
    input_model = AnalyzeRoutingTableInput
    output_model = AnalyzeRoutingTableOutput
    is_stub = False

    def execute(self, validated_input: AnalyzeRoutingTableInput) -> AnalyzeRoutingTableOutput:
        try:
            dest_ip = ipaddress.IPv4Address(validated_input.destination_ip.strip())
        except ValueError as exc:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Invalid IPv4 destination_ip {validated_input.destination_ip!r}: {exc}",
            ) from exc

        matching: list[tuple[int, int, int, int, dict[str, Any]]] = []
        for idx, route in enumerate(validated_input.routes):
            raw_prefix = route.prefix.strip()
            try:
                network = ipaddress.IPv4Network(raw_prefix, strict=False)
            except ValueError as exc:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Invalid IPv4 CIDR prefix {route.prefix!r} at route[{idx}]: {exc}",
                ) from exc

            if dest_ip in network:
                route_dict: dict[str, Any] = {
                    "prefix": str(network),
                    "prefix_length": network.prefixlen,
                    "metric": int(route.metric),
                    "admin_distance": int(route.admin_distance),
                }
                if route.next_hop is not None:
                    route_dict["next_hop"] = route.next_hop.strip()
                if route.interface is not None:
                    route_dict["interface"] = route.interface.strip()
                matching.append(
                    (
                        -network.prefixlen,
                        int(route.admin_distance),
                        int(route.metric),
                        idx,
                        route_dict,
                    )
                )

        if not matching:
            return AnalyzeRoutingTableOutput(
                matched_route=None,
                all_matching_routes=[],
                reason=f"Không có tuyến phù hợp trong bảng định tuyến cho đích {dest_ip}.",
            )

        matching.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        ordered_routes = [item[4] for item in matching]
        winner = ordered_routes[0]

        same_prefix = [
            r for r in ordered_routes if r["prefix_length"] == winner["prefix_length"]
        ]
        if len(same_prefix) == 1:
            reason = (
                f"Chọn {winner['prefix']} (/{winner['prefix_length']}) "
                "theo quy tắc Longest Prefix Match."
            )
        else:
            same_ad = [
                r for r in same_prefix if r["admin_distance"] == winner["admin_distance"]
            ]
            if len(same_ad) == 1:
                reason = (
                    f"Đồng hạng /{winner['prefix_length']}; chọn {winner['prefix']} "
                    f"nhờ Administrative Distance thấp nhất ({winner['admin_distance']})."
                )
            else:
                reason = (
                    f"Đồng hạng /{winner['prefix_length']} và AD={winner['admin_distance']}; "
                    f"chọn {winner['prefix']} nhờ Metric thấp nhất ({winner['metric']})."
                )

        return AnalyzeRoutingTableOutput(
            matched_route=winner,
            all_matching_routes=ordered_routes,
            reason=reason,
        )


# ---------------------------------------------------------------------------
# TL-013: plc_logic_evaluator (P1 — AST-sandboxed, zero eval/exec)
# ---------------------------------------------------------------------------


class SafePLCLogicEvaluator:
    """AST-sandboxed boolean/ladder evaluator for industrial PLC expressions."""

    def __init__(
        self,
        *,
        max_depth: int = MAX_PLC_AST_DEPTH,
        max_nodes: int = MAX_PLC_AST_NODES,
    ) -> None:
        self.max_depth = int(max_depth)
        self.max_nodes = int(max_nodes)

    def evaluate(
        self,
        expression: str,
        inputs: dict[str, bool],
    ) -> tuple[bool, str, dict[str, bool]]:
        cleaned = expression.strip()
        if not cleaned:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                "PLC logic expression must not be blank.",
            )
        if len(cleaned) > MAX_PLC_EXPRESSION_LENGTH:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"PLC expression exceeds {MAX_PLC_EXPRESSION_LENGTH} characters.",
            )

        # 1. Immediate static security gate (CON-011 / TC-UNIT-003)
        if "__" in cleaned or _PLC_FORBIDDEN_CHARS_RE.search(cleaned):
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                "Forbidden token or dunder syntax blocked in plc_logic_evaluator (CON-011).",
            )
        for call_match in _PLC_CALL_NAME_RE.finditer(cleaned):
            callee = call_match.group(1).upper()
            if callee not in _PLC_ALLOWED_GATE_FUNCS:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_SECURITY_BLOCKED,
                    f"Unauthorized call {call_match.group(1)!r} blocked in plc_logic_evaluator.",
                )
        for ident_match in _PLC_SUSPICIOUS_IDENT_RE.finditer(cleaned):
            token = ident_match.group(0)
            if token not in inputs:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_SECURITY_BLOCKED,
                    f"Disallowed Python keyword/identifier {token!r} in plc_logic_evaluator.",
                )

        # Validate declared PLC variable names
        for key in inputs:
            if "__" in key or not _PLC_TAG_RE.match(key):
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Invalid PLC input tag name {key!r}.",
                )

        # 2. Rewrite declared dotted tags (e.g., I0.0 -> plc_tag_0) safely so real
        #    attribute access (e.g., foo.bar) still fails as ast.Attribute -> ERR_SECURITY_BLOCKED.
        alias_to_orig: dict[str, str] = {}
        alias_values: dict[str, bool] = {}
        rewritten = cleaned
        for idx, tag in enumerate(sorted(inputs.keys(), key=len, reverse=True)):
            if "." in tag:
                alias = f"plc_tag_{idx}"
                alias_to_orig[alias] = tag
                alias_values[alias] = bool(inputs[tag])
                pattern = rf"(?<![A-Za-z0-9_.]){re.escape(tag)}(?![A-Za-z0-9_.])"
                rewritten = re.sub(pattern, alias, rewritten)
            else:
                alias_to_orig[tag] = tag
                alias_values[tag] = bool(inputs[tag])

        # Normalize boolean operators (preserving gate calls like XOR(...), NAND(...), NOR(...))
        expr_py = self._normalize_operators(rewritten)

        try:
            tree = ast.parse(expr_py, mode="eval")
        except (RecursionError, MemoryError) as exc:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"Excessive expression nesting rejected: {exc}",
            ) from exc
        except SyntaxError as exc:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Invalid PLC boolean syntax: {exc.msg}",
            ) from exc

        node_count = sum(1 for _ in ast.walk(tree))
        if node_count > self.max_nodes:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"AST node count ({node_count}) exceeds limit ({self.max_nodes}).",
            )

        referenced_trace: dict[str, bool] = {}
        result = self._eval_node(
            tree,
            alias_values=alias_values,
            alias_to_orig=alias_to_orig,
            referenced_trace=referenced_trace,
            depth=0,
        )

        # Render human-readable normalized expression restoring dotted tag names
        display_expr = self._format_normalized(expr_py, alias_to_orig)
        return bool(result), display_expr, referenced_trace

    @staticmethod
    def _normalize_operators(expr: str) -> str:
        out = expr
        # Normalize boolean literals
        out = re.sub(r"\bTRUE\b", "True", out, flags=re.IGNORECASE)
        out = re.sub(r"\bFALSE\b", "False", out, flags=re.IGNORECASE)
        # Infix NAND / NOR / XOR (only when NOT immediately followed by '(')
        out = re.sub(r"\bNAND\b(?!\s*\()", "@", out, flags=re.IGNORECASE)
        out = re.sub(r"\bNOR\b(?!\s*\()", "%", out, flags=re.IGNORECASE)
        out = re.sub(r"\bXOR\b(?!\s*\()", "^", out, flags=re.IGNORECASE)
        # Standard boolean keywords
        out = re.sub(r"\bAND\b", "and", out, flags=re.IGNORECASE)
        out = re.sub(r"\bOR\b", "or", out, flags=re.IGNORECASE)
        out = re.sub(r"\bNOT\b", "not", out, flags=re.IGNORECASE)
        # C-style shorthand symbols: '!' unary not, '&&' and, '||' or
        out = out.replace("&&", " and ").replace("||", " or ")
        out = re.sub(r"!(?!=)", " not ", out)
        return " ".join(out.split())

    @staticmethod
    def _format_normalized(expr_py: str, alias_to_orig: dict[str, str]) -> str:
        pretty = expr_py.replace(" @ ", " nand ").replace(" % ", " nor ").replace(" ^ ", " xor ")
        for alias, orig in alias_to_orig.items():
            if alias != orig:
                pretty = re.sub(rf"\b{re.escape(alias)}\b", orig, pretty)
        return pretty

    def _eval_node(
        self,
        node: ast.AST,
        *,
        alias_values: dict[str, bool],
        alias_to_orig: dict[str, str],
        referenced_trace: dict[str, bool],
        depth: int,
    ) -> bool:
        if depth > self.max_depth:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"AST depth exceeds safety cap ({self.max_depth}).",
            )

        if isinstance(node, ast.Expression):
            return self._eval_node(
                node.body,
                alias_values=alias_values,
                alias_to_orig=alias_to_orig,
                referenced_trace=referenced_trace,
                depth=depth + 1,
            )

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return node.value
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"Non-boolean constant {type(node.value).__name__!r} is disallowed.",
            )

        if isinstance(node, ast.Name):
            if node.id in alias_values:
                val = alias_values[node.id]
                referenced_trace[alias_to_orig[node.id]] = val
                return val
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Undeclared PLC variable {node.id!r} (must be supplied in 'inputs').",
            )

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, (ast.Not, ast.Invert)):
                operand = self._eval_node(
                    node.operand,
                    alias_values=alias_values,
                    alias_to_orig=alias_to_orig,
                    referenced_trace=referenced_trace,
                    depth=depth + 1,
                )
                return not operand
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"Disallowed unary operator {type(node.op).__name__!r}.",
            )

        if isinstance(node, ast.BoolOp):
            # Evaluate every operand so truth_trace captures all referenced inputs
            vals = [
                self._eval_node(
                    v,
                    alias_values=alias_values,
                    alias_to_orig=alias_to_orig,
                    referenced_trace=referenced_trace,
                    depth=depth + 1,
                )
                for v in node.values
            ]
            if isinstance(node.op, ast.And):
                return all(vals)
            if isinstance(node.op, ast.Or):
                return any(vals)
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"Disallowed boolean operator {type(node.op).__name__!r}.",
            )

        if isinstance(node, ast.BinOp):
            left = self._eval_node(
                node.left,
                alias_values=alias_values,
                alias_to_orig=alias_to_orig,
                referenced_trace=referenced_trace,
                depth=depth + 1,
            )
            right = self._eval_node(
                node.right,
                alias_values=alias_values,
                alias_to_orig=alias_to_orig,
                referenced_trace=referenced_trace,
                depth=depth + 1,
            )
            if isinstance(node.op, ast.BitAnd):
                return left and right
            if isinstance(node.op, ast.BitOr):
                return left or right
            if isinstance(node.op, ast.BitXor):
                return left != right
            if isinstance(node.op, ast.MatMult):  # infix NAND
                return not (left and right)
            if isinstance(node.op, ast.Mod):  # infix NOR
                return not (left or right)
            raise ToolExecutionError(
                ToolErrorCode.ERR_SECURITY_BLOCKED,
                f"Disallowed binary operator {type(node.op).__name__!r}.",
            )

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_SECURITY_BLOCKED,
                    "Disallowed function call syntax in plc_logic_evaluator (CON-011).",
                )
            gate = node.func.id.upper()
            if gate not in _PLC_ALLOWED_GATE_FUNCS:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_SECURITY_BLOCKED,
                    f"Gate/function {node.func.id!r} is not allowlisted (CON-011).",
                )
            for arg in node.args:
                if isinstance(arg, ast.Starred):
                    raise ToolExecutionError(
                        ToolErrorCode.ERR_SECURITY_BLOCKED,
                        "Starred argument unpacking is forbidden.",
                    )
            args = [
                self._eval_node(
                    arg,
                    alias_values=alias_values,
                    alias_to_orig=alias_to_orig,
                    referenced_trace=referenced_trace,
                    depth=depth + 1,
                )
                for arg in node.args
            ]
            if gate == "XOR":
                if len(args) < 2:
                    raise ToolExecutionError(
                        ToolErrorCode.ERR_INVALID_ARGS, "XOR() requires >= 2 boolean arguments."
                    )
                acc = False
                for val in args:
                    acc = acc != val
                return acc
            if gate == "NAND":
                if len(args) < 2:
                    raise ToolExecutionError(
                        ToolErrorCode.ERR_INVALID_ARGS, "NAND() requires >= 2 boolean arguments."
                    )
                return not all(args)
            if gate == "NOR":
                if len(args) < 2:
                    raise ToolExecutionError(
                        ToolErrorCode.ERR_INVALID_ARGS, "NOR() requires >= 2 boolean arguments."
                    )
                return not any(args)
            if gate == "SR":
                # IEC 61131-3 Set-dominant latch: SR(set_in, reset_in, prev_q=False)
                if len(args) not in (2, 3):
                    raise ToolExecutionError(
                        ToolErrorCode.ERR_INVALID_ARGS,
                        "SR(set_in, reset_in[, prev_q]) requires 2 or 3 arguments.",
                    )
                s_in, r_in = args[0], args[1]
                prev_q = args[2] if len(args) == 3 else False
                return True if s_in else (False if r_in else prev_q)
            if gate == "RS":
                # IEC 61131-3 Reset-dominant latch: RS(set_in, reset_in, prev_q=False)
                if len(args) not in (2, 3):
                    raise ToolExecutionError(
                        ToolErrorCode.ERR_INVALID_ARGS,
                        "RS(set_in, reset_in[, prev_q]) requires 2 or 3 arguments.",
                    )
                s_in, r_in = args[0], args[1]
                prev_q = args[2] if len(args) == 3 else False
                return False if r_in else (True if s_in else prev_q)

        raise ToolExecutionError(
            ToolErrorCode.ERR_SECURITY_BLOCKED,
            f"Disallowed AST node {type(node).__name__!r} in plc_logic_evaluator (CON-011).",
        )


class PLCLogicEvaluatorTool(BaseTool):
    """``TL-013 plc_logic_evaluator``: AST-safe PLC boolean & latch evaluator."""

    tool_id = "TL-013"
    name = "plc_logic_evaluator"
    priority = "P1"
    description = (
        "Đánh giá biểu thức logic boolean/ladder PLC (AND, OR, NOT, XOR, NAND, NOR, chốt SR/RS) "
        "trên tập đầu vào bằng Python AST an toàn (tuyệt đối không dùng eval)."
    )
    timeout_s = 1.5
    input_model = PLCLogicEvaluatorInput
    output_model = PLCLogicEvaluatorOutput
    is_stub = False

    def __init__(self, evaluator: SafePLCLogicEvaluator | None = None) -> None:
        self._evaluator = evaluator or SafePLCLogicEvaluator()

    def execute(self, validated_input: PLCLogicEvaluatorInput) -> PLCLogicEvaluatorOutput:
        out, norm_expr, trace = self._evaluator.evaluate(
            validated_input.expression,
            validated_input.inputs,
        )
        return PLCLogicEvaluatorOutput(
            output=out,
            normalized_expression=norm_expr,
            truth_trace=trace,
        )


# ---------------------------------------------------------------------------
# TL-014: electrical_calculator (P1)
# ---------------------------------------------------------------------------


def _pick_param(params: dict[str, float], *aliases: str) -> float | None:
    lower_map = {k.strip().lower(): v for k, v in params.items()}
    for name in aliases:
        if name in lower_map:
            val = float(lower_map[name])
            if not math.isfinite(val):
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Parameter {name!r} must be finite, got {val!r}.",
                )
            return val
    return None


class ElectricalCalculatorTool(BaseTool):
    """``TL-014 electrical_calculator``: deterministic industrial electrical formulas."""

    tool_id = "TL-014"
    name = "electrical_calculator"
    priority = "P1"
    description = (
        "Tính các công thức điện/tín hiệu công nghiệp: Định luật Ohm, công suất DC/AC 3 pha, "
        "dòng vòng 4-20mA, điện trở mắc song song (RS-485 termination), và suy hao dB."
    )
    timeout_s = 1.5
    input_model = ElectricalCalculatorInput
    output_model = ElectricalCalculatorOutput
    is_stub = False

    def execute(self, validated_input: ElectricalCalculatorInput) -> ElectricalCalculatorOutput:
        formula = validated_input.formula
        params = validated_input.params

        if formula == "ohm":
            return self._calc_ohm(params)
        if formula == "power_dc":
            return self._calc_power_dc(params)
        if formula == "power_ac_3ph":
            return self._calc_power_ac_3ph(params)
        if formula == "loop_4_20ma":
            return self._calc_loop_4_20ma(params)
        if formula == "parallel_resistance":
            return self._calc_parallel_resistance(params)
        if formula == "db_ratio":
            return self._calc_db_ratio(params)

        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            f"Unsupported electrical formula {formula!r}.",
        )

    @staticmethod
    def _calc_ohm(params: dict[str, float]) -> ElectricalCalculatorOutput:
        v = _pick_param(params, "v", "u", "voltage", "voltage_v")
        i = _pick_param(params, "i", "current", "current_a")
        r = _pick_param(params, "r", "resistance", "resistance_ohm")
        if r is not None and r <= 0.0:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Resistance must be > 0 ohm, got {r}.",
            )
        if v is not None and r is not None and i is None:
            return ElectricalCalculatorOutput(
                result=round(_ensure_finite(v / r, label="ohm current"), 6),
                unit="A",
                formula_used="I = V / R",
            )
        if i is not None and r is not None and v is None:
            return ElectricalCalculatorOutput(
                result=round(_ensure_finite(i * r, label="ohm voltage"), 6),
                unit="V",
                formula_used="V = I * R",
            )
        if v is not None and i is not None and r is None:
            if i == 0.0:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_COMPUTATION_ERROR,
                    "Current cannot be zero when computing resistance R = V / I.",
                )
            res = _ensure_finite(v / i, label="ohm resistance")
            if res <= 0.0:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_COMPUTATION_ERROR,
                    f"Computed resistance must be positive, got {res}.",
                )
            return ElectricalCalculatorOutput(
                result=round(res, 6),
                unit="ohm",
                formula_used="R = V / I",
            )
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            "Formula 'ohm' requires exactly 2 of {voltage_v/v, current_a/i, resistance_ohm/r}.",
        )

    @staticmethod
    def _calc_power_dc(params: dict[str, float]) -> ElectricalCalculatorOutput:
        v = _pick_param(params, "v", "u", "voltage", "voltage_v")
        i = _pick_param(params, "i", "current", "current_a")
        r = _pick_param(params, "r", "resistance", "resistance_ohm")
        if r is not None and r <= 0.0:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Resistance must be > 0 ohm, got {r}.",
            )
        if v is not None and i is not None:
            return ElectricalCalculatorOutput(
                result=round(_ensure_finite(v * i, label="DC power"), 6),
                unit="W",
                formula_used="P = V * I",
            )
        if i is not None and r is not None:
            return ElectricalCalculatorOutput(
                result=round(_ensure_finite((i * i) * r, label="DC power"), 6),
                unit="W",
                formula_used="P = I^2 * R",
            )
        if v is not None and r is not None:
            return ElectricalCalculatorOutput(
                result=round(_ensure_finite((v * v) / r, label="DC power"), 6),
                unit="W",
                formula_used="P = V^2 / R",
            )
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            "Formula 'power_dc' requires 2 of {voltage_v/v, current_a/i, resistance_ohm/r}.",
        )

    @staticmethod
    def _calc_power_ac_3ph(params: dict[str, float]) -> ElectricalCalculatorOutput:
        v_line = _pick_param(params, "v_line", "v_l", "voltage_v", "v", "u")
        i_line = _pick_param(params, "i_line", "i_l", "current_a", "i")
        pf = _pick_param(params, "pf", "cos_phi", "power_factor")
        if pf is None:
            pf = 1.0
        if v_line is None or i_line is None:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                "Formula 'power_ac_3ph' requires v_line (or voltage_v) and i_line (or current_a).",
            )
        if v_line < 0.0 or i_line < 0.0 or not (0.0 < pf <= 1.0):
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Invalid 3-phase AC inputs: v_line={v_line}, i_line={i_line}, pf={pf}.",
            )
        power = math.sqrt(3.0) * v_line * i_line * pf
        return ElectricalCalculatorOutput(
            result=round(_ensure_finite(power, label="3-phase AC power"), 6),
            unit="W",
            formula_used="P = sqrt(3) * V_L * I_L * cos(phi)",
        )

    @staticmethod
    def _calc_loop_4_20ma(params: dict[str, float]) -> ElectricalCalculatorOutput:
        min_val = _pick_param(params, "min_val", "min", "range_min")
        max_val = _pick_param(params, "max_val", "max", "range_max")
        if min_val is None or max_val is None:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                "Formula 'loop_4_20ma' requires 'min_val' and 'max_val'.",
            )
        if max_val == min_val:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                "min_val and max_val must differ for loop_4_20ma scaling.",
            )

        current_ma = _pick_param(params, "current_ma", "i_ma", "current")
        eng_val = _pick_param(params, "value", "engineering_value")

        if current_ma is not None:
            if current_ma < 4.0:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_COMPUTATION_ERROR,
                    f"Current {current_ma} mA < 4 mA indicates open-loop / wire-break fault.",
                )
            if current_ma > 20.0:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_COMPUTATION_ERROR,
                    f"Current {current_ma} mA > 20 mA exceeds valid 4-20mA range (over-range).",
                )
            scaled = min_val + ((current_ma - 4.0) / 16.0) * (max_val - min_val)
            return ElectricalCalculatorOutput(
                result=round(_ensure_finite(scaled, label="4-20mA scaling"), 6),
                unit="engineering_unit",
                formula_used="min + ((I - 4) / 16) * (max - min)",
            )

        if eng_val is not None:
            lo, hi = min(min_val, max_val), max(min_val, max_val)
            if eng_val < lo or eng_val > hi:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Engineering value {eng_val} outside [{lo}, {hi}].",
                )
            ma = 4.0 + ((eng_val - min_val) / (max_val - min_val)) * 16.0
            return ElectricalCalculatorOutput(
                result=round(_ensure_finite(ma, label="inverse 4-20mA"), 6),
                unit="mA",
                formula_used="4 + ((val - min) / (max - min)) * 16",
            )

        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            "Formula 'loop_4_20ma' requires 'current_ma' (or 'value' for inverse scaling).",
        )

    @staticmethod
    def _calc_parallel_resistance(params: dict[str, float]) -> ElectricalCalculatorOutput:
        resistors = [float(v) for v in params.values()]
        if len(resistors) < 2:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                "Formula 'parallel_resistance' requires >= 2 resistance values (e.g. r1, r2).",
            )
        for idx, r_val in enumerate(resistors):
            if not math.isfinite(r_val) or r_val <= 0.0:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"All resistances must be finite and > 0 ohm (got {r_val} at index {idx}).",
                )
        inv_sum = sum(1.0 / r_val for r_val in resistors)
        r_eq = 1.0 / inv_sum
        return ElectricalCalculatorOutput(
            result=round(_ensure_finite(r_eq, label="parallel resistance"), 6),
            unit="ohm",
            formula_used="R_eq = 1 / sum(1 / R_i)",
        )

    @staticmethod
    def _calc_db_ratio(params: dict[str, float]) -> ElectricalCalculatorOutput:
        p_out = _pick_param(params, "p_out", "p2")
        p_in = _pick_param(params, "p_in", "p1")
        v_out = _pick_param(params, "v_out", "v2")
        v_in = _pick_param(params, "v_in", "v1")
        ratio = _pick_param(params, "ratio", "power_ratio")

        if p_out is not None and p_in is not None:
            if p_out <= 0.0 or p_in <= 0.0:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    "Power values p_out and p_in must be > 0 for dB calculation.",
                )
            db = 10.0 * math.log10(p_out / p_in)
            return ElectricalCalculatorOutput(
                result=round(_ensure_finite(db, label="power dB"), 6),
                unit="dB",
                formula_used="10 * log10(P_out / P_in)",
            )
        if v_out is not None and v_in is not None:
            if v_out <= 0.0 or v_in <= 0.0:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    "Voltage values v_out and v_in must be > 0 for dB calculation.",
                )
            db = 20.0 * math.log10(v_out / v_in)
            return ElectricalCalculatorOutput(
                result=round(_ensure_finite(db, label="voltage dB"), 6),
                unit="dB",
                formula_used="20 * log10(V_out / V_in)",
            )
        if ratio is not None:
            if ratio <= 0.0:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    "Ratio must be > 0 for dB calculation.",
                )
            db = 10.0 * math.log10(ratio)
            return ElectricalCalculatorOutput(
                result=round(_ensure_finite(db, label="ratio dB"), 6),
                unit="dB",
                formula_used="10 * log10(ratio)",
            )
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            "Formula 'db_ratio' requires (p_out, p_in), (v_out, v_in), or ratio.",
        )


def create_p1_domain_tools() -> list[BaseTool]:
    """Instantiate conditional P1 domain engineering tools (0 neural params)."""
    return [
        AnalyzeRoutingTableTool(),
        PLCLogicEvaluatorTool(),
        ElectricalCalculatorTool(),
    ]
