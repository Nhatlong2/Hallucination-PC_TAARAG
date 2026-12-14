"""Static Allowlist Tool Registry, OpenAI Schema Exporter & Competition Stub Guard.

Implements ``M3-T01`` (``docs/TOOL_CALLING_SPEC.md §1`` & ``docs/IMPLEMENTATION_ROADMAP.md §5``):
- Enforces static tool allowlisting (``CON-011``): blocks unregistered or non-policy tools.
- Hard-blocks ``TOOL_MODE="stub"`` (and any stub/fault tool registration) whenever
  ``PC_TAARAG_ENV="competition"`` so test doubles can NEVER leak into competition runs.
- Exports OpenAI-compatible function schemas for ``vLLM`` Hermes / ``llama-server --jinja``.
- Supports both static ``E05`` schema export (all registered P0 tools) and a zero-parameter
  domain-routing hook for ``E06`` adaptive tool selection (capped at ``max_active_tools=10``).
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from src.config.loader import ToolsPolicyConfig, load_tools_policy
from src.contracts.models import QuestionInput
from src.tools.base import BaseTool
from src.tools.schemas import P0_TOOL_SCHEMAS

if TYPE_CHECKING:
    from src.retrieval.hybrid_engine import HybridRetrievalEngine

DEFAULT_TOOLS_POLICY_PATH = Path(__file__).resolve().parents[2] / "configs" / "tools_policy.yaml"

ToolMode = Literal["real", "stub"]

ALLOWED_TEST_FAULT_DOUBLES: frozenset[str] = frozenset(
    {
        "fault_timeout",
        "fault_exception",
        "fault_oversized_output",
    }
)

# Zero-parameter bilingual technical patterns complementing tools_policy.yaml (TDD §9.2)
_SUPPLEMENTAL_DOMAIN_REGEXES: dict[str, tuple[str, ...]] = {
    "networking_ip": (
        r"\bmạng\s+con\b",
        r"\bmặt\s+nạ\s+mạng\b",
        r"\bđịa\s+chỉ\s+ip(?:v[46])?\b",
        r"\bđịnh\s+tuyến\b",
        r"\bsubnet\s*mask\b",
    ),
    "industrial_bus_binary": (
        r"\bnhị\s+phân\b",
        r"\bthập\s+lục\s+phân\b",
        r"\bbát\s+phân\b",
        r"\bcơ\s+số\s*(?:2|8|10|16)\b",
        r"\bbù\s*2\b",
        r"\bphép\s+toán\s+bit\b",
        r"\bthanh\s+ghi\b",
        r"\bkhung\s+(?:modbus|bản\s+tin|truyền)\b",
        r"\bcrc[-\s]?(?:8|16|32)\b",
    ),
    "error_codes_logs": (
        r"\bmã\s+(?:lỗi|ngoại\s+lệ|báo\s+lỗi)\b",
        r"\bnhật\s+ký\s+(?:lỗi|hệ\s+thống|mạng)\b",
        r"\bcảnh\s+báo\s+lỗi\b",
        r"\bexception\s+code\b",
    ),
    "protocols_units_electrical": (
        r"\b(?:bus\s+can|can\s*2\.0[ab]?|canopen|devicenet|interbus|hart)\b",
        r"(?<![A-Za-z0-9_])CAN(?![A-Za-z0-9_])",
        r"\bđổi\s+đơn\s+vị\b",
        r"\btốc\s+độ\s+truyền\b",
        r"\bcổng\s+(?:tcp|udp|mặc\s+định)\b",
        r"\bchuẩn\s+(?:rs-?(?:232|422|485)|iec\s*\d+|ieee\s*\d+|10base|100base)\b",
        r"\b\d+(?:[.,]\d+)?\s*(?:v|mv|a|ma|ω|ohm|kω|hz|khz|mhz|ghz|db|km|m|ms|µs|us|ns)\b",
    ),
}

# Short ASCII tokens that easily cause substring false positives (e.g., "log" in "topology",
# "ip" in "equipment", "can" in "scan") and therefore require strict boundary matching.
_CASE_SENSITIVE_SHORT_KEYWORDS: frozenset[str] = frozenset({"can"})


def _match_keyword_boundary(keyword: str, text: str) -> bool:
    """Match a routing keyword with token boundaries to prevent substring false positives."""
    cleaned = keyword.strip()
    if not cleaned:
        return False
    escaped = re.escape(cleaned)
    pattern = rf"(?<![0-9A-Za-zÀ-ỹ_]){escaped}(?![0-9A-Za-zÀ-ỹ_])"
    if cleaned.lower() in _CASE_SENSITIVE_SHORT_KEYWORDS:
        upper_pat = rf"(?<![A-Za-z0-9_]){re.escape(cleaned.upper())}(?![A-Za-z0-9_])"
        return bool(re.search(upper_pat, text))
    return bool(re.search(pattern, text, flags=re.IGNORECASE))


class ToolRegistry:
    """Centralized allowlist registry managing all executable PC-TAARAG tools."""

    def __init__(
        self,
        policy: ToolsPolicyConfig,
        *,
        tool_mode: ToolMode = "real",
        env_name: str | None = None,
        allow_fault_doubles: bool = False,
    ) -> None:
        effective_env = (
            env_name if env_name is not None else os.getenv("PC_TAARAG_ENV", "development")
        ).strip().lower()

        if tool_mode not in ("real", "stub"):
            raise ValueError(f"Unsupported tool_mode {tool_mode!r}; expected 'real' or 'stub'")

        if tool_mode == "stub" and effective_env == "competition":
            raise RuntimeError(
                "SECURITY GUARD: TOOL_MODE='stub' is strictly forbidden when "
                "PC_TAARAG_ENV='competition' (IMPLEMENTATION_ROADMAP.md §5)."
            )

        if allow_fault_doubles and (tool_mode != "stub" or effective_env == "competition"):
            raise RuntimeError(
                "Fault doubles may only be enabled in non-competition TOOL_MODE='stub' tests."
            )

        self.policy = policy
        self.tool_mode: ToolMode = tool_mode
        self.environment = effective_env
        self.allow_fault_doubles = allow_fault_doubles
        self._tools: dict[str, BaseTool] = {}

    @property
    def allowlist(self) -> frozenset[str]:
        """Immutable allowlist of currently registered and policy-permitted tool names."""
        return frozenset(self._tools.keys())

    def register(self, tool: BaseTool, *, replace: bool = False) -> None:
        """Register a ``BaseTool`` after verifying allowlist policy and stub-leakage guards."""
        if tool.is_stub and (self.tool_mode == "real" or self.environment == "competition"):
            raise RuntimeError(
                f"Refusing to register stub tool {tool.name!r} in "
                f"tool_mode={self.tool_mode!r}, env={self.environment!r}."
            )

        policy_entry = self.policy.get_tool(tool.name)
        is_allowed_fault = self.allow_fault_doubles and tool.name in ALLOWED_TEST_FAULT_DOUBLES

        if policy_entry is None and not is_allowed_fault:
            raise ValueError(
                f"Tool {tool.name!r} is not present in tools_policy.yaml allowlist (CON-011)."
            )

        if policy_entry is not None and policy_entry.tool_id != tool.tool_id:
            raise ValueError(
                f"Tool {tool.name!r} declares tool_id={tool.tool_id!r}, "
                f"expected {policy_entry.tool_id!r} per tools_policy.yaml."
            )

        if tool.name in self._tools and not replace:
            raise ValueError(f"Tool {tool.name!r} is already registered in ToolRegistry")

        self._tools[tool.name] = tool

    def register_many(self, tools: Sequence[BaseTool], *, replace: bool = False) -> None:
        """Register multiple tools in deterministic order."""
        for tool in tools:
            self.register(tool, replace=replace)

    def get(self, tool_name: str) -> BaseTool | None:
        """Return a registered tool by canonical name, or ``None`` if not allowlisted."""
        return self._tools.get(tool_name)

    def is_allowed(self, tool_name: str) -> bool:
        """Return True strictly when ``tool_name`` is registered in the active allowlist."""
        return tool_name in self._tools

    def _ordered_registered_names(self) -> list[str]:
        """Return registered tool names in canonical ``tools_policy.yaml`` order."""
        policy_order = [entry.name for entry in self.policy.tools if entry.name in self._tools]
        extras = sorted(name for name in self._tools if name not in policy_order)
        return [*policy_order, *extras]

    def export_openai_schemas(
        self,
        tool_names: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Export OpenAI-compatible ``tools`` payload for requested (or all) allowlisted tools."""
        names = self._ordered_registered_names() if tool_names is None else list(tool_names)
        schemas: list[dict[str, Any]] = []
        for name in names:
            tool = self._tools.get(name)
            if tool is None:
                raise KeyError(f"Requested schema for unregistered tool {name!r}")
            schemas.append(tool.to_openai_tool_schema())
        return schemas

    def select_allowed_tool_names(
        self,
        question: QuestionInput | None = None,
        *,
        adaptive: bool = False,
        max_tools: int | None = None,
    ) -> list[str]:
        """Select active tool names for static MVP (``E05``) or adaptive domain routing (``E06``).

        - ``adaptive=False`` (MVP ``E05``): returns all registered policy tools (e.g., 14 P0).
        - ``adaptive=True`` (``E06``, ``TDD §9.2``, ``CON-DOC-03``): always preserves the 5 core
          tools (``search_knowledge``, ``search_by_option``, ``get_document_context``,
          ``safe_calculator``, ``submit_answer``) and appends matched domain-routed tools ranked
          by entity-match specificity, strictly capped at ``max_tools`` (default
          ``max_active_tools = 10``).
        """
        registered_ordered = [
            name
            for name in self._ordered_registered_names()
            if name not in ALLOWED_TEST_FAULT_DOUBLES
        ]
        if not adaptive or question is None:
            return registered_ordered

        cap = min(
            max(1, max_tools if max_tools is not None else self.policy.max_active_tools),
            len(registered_ordered),
        )
        selected: list[str] = []
        seen: set[str] = set()

        def _add(name: str) -> None:
            if (
                len(selected) < cap
                and name in self._tools
                and name not in seen
                and name not in ALLOWED_TEST_FAULT_DOUBLES
            ):
                seen.add(name)
                selected.append(name)

        # Always include core tools (and guarantee terminal submit_answer if cap is tight)
        for core_name in self.policy.core_tools:
            _add(core_name)
        if "submit_answer" in self._tools and "submit_answer" not in seen:
            if len(selected) >= cap:
                selected[-1] = "submit_answer"
            else:
                selected.append("submit_answer")
            seen.add("submit_answer")

        haystack = " ".join(
            [question.question_text, *(opt.text for opt in question.options)]
        )

        scored_rules: list[tuple[int, int, tuple[str, ...]]] = []
        for idx, rule in enumerate(self.policy.domain_routing_rules):
            kw_hits = sum(1 for kw in rule.keywords if _match_keyword_boundary(kw, haystack))
            re_hits = sum(
                1
                for pattern in rule.regex_patterns
                if re.search(pattern, haystack, flags=re.IGNORECASE)
            )
            supp_patterns = _SUPPLEMENTAL_DOMAIN_REGEXES.get(rule.domain, ())
            supp_hits = sum(
                1
                for pattern in supp_patterns
                if re.search(
                    pattern,
                    haystack,
                    flags=0 if pattern.startswith("(?<![A-Za-z0-9_])CAN") else re.IGNORECASE,
                )
            )
            total_score = kw_hits + 3 * (re_hits + supp_hits)
            if total_score > 0:
                scored_rules.append((total_score, idx, rule.tools))

        scored_rules.sort(key=lambda item: (-item[0], item[1]))
        # Reserve slots for matched textbook calculators before a large
        # domain group can exhaust the remaining budget on mixed questions.
        for _, _, rule_tools in scored_rules:
            for tool_name in rule_tools:
                if tool_name in {"error_control_calculator", "bus_phy_calculator"}:
                    _add(tool_name)
        for _, _, rule_tools in scored_rules:
            for tool_name in rule_tools:
                _add(tool_name)
                if len(selected) >= cap:
                    return selected

        return selected

    def select_allowed_schemas(
        self,
        question: QuestionInput | None = None,
        *,
        adaptive: bool = False,
        max_tools: int | None = None,
    ) -> list[dict[str, Any]]:
        """Select OpenAI tool schemas for static MVP (``E05``) or adaptive routing (``E06``)."""
        selected_names = self.select_allowed_tool_names(
            question,
            adaptive=adaptive,
            max_tools=max_tools,
        )
        return self.export_openai_schemas(selected_names)


def build_real_p0_registry(
    retrieval_engine: HybridRetrievalEngine,
    policy: ToolsPolicyConfig | None = None,
    *,
    env_name: str | None = None,
    static_table_path: Path | str | None = None,
    static_table_enabled: bool | None = None,
) -> ToolRegistry:
    """Build a ``TOOL_MODE='real'`` ``ToolRegistry`` wired with all 14 real P0 tools (M4-T03).

    Registers:
    - 4 Knowledge Retrieval tools (``TL-001``..``TL-004``)
    - 4 Network deterministic tools (``TL-005``, ``TL-006``, ``TL-007``, ``TL-009``)
    - 4 Industrial & Modbus tools (``TL-010``, ``TL-011``, ``TL-012``, ``TL-015``)
    - 1 AST Safe Calculator (``TL-019``)
    - 1 Terminal Submit Control tool (``TL-021``)
    """
    from src.tools.control import SubmitAnswerTool
    from src.tools.hms_domain import create_hms_domain_tools
    from src.tools.industrial import create_industrial_tools
    from src.tools.knowledge import create_knowledge_tools
    from src.tools.network import create_network_tools
    from src.tools.safe_math import create_safe_math_tools

    effective_policy = (
        policy if policy is not None else load_tools_policy(DEFAULT_TOOLS_POLICY_PATH)
    )
    registry = ToolRegistry(
        effective_policy,
        tool_mode="real",
        env_name=env_name,
        allow_fault_doubles=False,
    )
    registry.register_many(create_knowledge_tools(retrieval_engine))
    registry.register_many(
        create_network_tools(
            static_table_path=static_table_path,
            static_table_enabled=static_table_enabled,
        )
    )
    registry.register_many(create_industrial_tools())
    registry.register_many(create_hms_domain_tools())
    registry.register_many(create_safe_math_tools())
    registry.register(SubmitAnswerTool())

    expected_p0 = set(P0_TOOL_SCHEMAS.keys())
    actual_p0 = set(registry.allowlist)
    if len(actual_p0) != len(expected_p0) or actual_p0 != expected_p0:
        raise RuntimeError(
            f"Expected all {len(expected_p0)} P0 tools in real registry; got {len(actual_p0)} "
            f"(missing={sorted(expected_p0 - actual_p0)}, extra={sorted(actual_p0 - expected_p0)})."
        )
    return registry
