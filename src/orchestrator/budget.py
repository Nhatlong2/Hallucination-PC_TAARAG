"""Deterministic Runtime Budget Controller enforcing ADR-007 & CON-008 (M3-T04).

Tracks all 5 hard guardrails via injectable monotonic clock (enabling instant,
sleep-free timeout unit tests):
- Step budget (``max_steps = 4``)
- Tool call budget (``max_tool_calls = 3``, excluding terminal ``submit_answer``)
- Parse error budget (``max_parse_errors = 1``)
- Soft time cap (``soft_time_cap_s = 20.0``)
- Hard wall-clock timeout (``hard_timeout_s = 60.0``, strictly ``<= 90.0s``)
"""

from __future__ import annotations

import time
from collections.abc import Callable

from src.config.loader import MAX_HARD_TIMEOUT_SECONDS, BudgetConfig
from src.contracts.models import AgentState

ClockFn = Callable[[], float]


class BudgetController:
    """Explicit budget monitor for a single bounded ReAct inference run."""

    def __init__(
        self,
        config: BudgetConfig | None = None,
        *,
        question_time_budget_s: float | None = None,
        clock: ClockFn = time.perf_counter,
        hard_timeout_override_s: float | None = None,
        soft_time_cap_override_s: float | None = None,
        max_hard_timeout_s: float = MAX_HARD_TIMEOUT_SECONDS,
    ) -> None:
        self.config = config or BudgetConfig()
        self._clock = clock

        ceiling = float(max_hard_timeout_s)
        hard_cap = (
            float(hard_timeout_override_s)
            if hard_timeout_override_s is not None
            else float(self.config.hard_timeout_s)
        )
        if question_time_budget_s is not None:
            hard_cap = min(hard_cap, float(question_time_budget_s))
        self.hard_timeout_s = min(hard_cap, ceiling)

        # Ensure soft_time_cap_s never exceeds hard_timeout_s even on tight test budgets.
        # When an extended override pair (e.g. demo 180s/150s) runs with a smaller per-question
        # budget (e.g. 60s or 120s), scale the soft cap proportionally so Phase 3 force_finalize
        # retains an adequate time reserve instead of collapsing to a 5s floor.
        base_soft = (
            float(soft_time_cap_override_s)
            if soft_time_cap_override_s is not None
            else float(self.config.soft_time_cap_s)
        )
        if (
            hard_timeout_override_s is not None
            and soft_time_cap_override_s is not None
            and float(hard_timeout_override_s) > 0.0
            and self.hard_timeout_s < float(hard_timeout_override_s)
        ):
            soft_ratio = min(
                1.0,
                max(0.0, float(soft_time_cap_override_s) / float(hard_timeout_override_s)),
            )
            base_soft = min(base_soft, round(self.hard_timeout_s * soft_ratio, 4))
        soft_margin = (
            5.0 if (soft_time_cap_override_s is not None and self.hard_timeout_s > 6.0) else 1.0
        )
        self.soft_time_cap_s = min(
            base_soft,
            max(0.5, self.hard_timeout_s - soft_margin),
        )
        self.t_start: float = float(self._clock())

    def reset(self) -> None:
        """Restart the budget timer from the current clock reading."""
        self.t_start = float(self._clock())

    def elapsed_s(self) -> float:
        """Elapsed wall-clock seconds since question execution began."""
        return max(0.0, float(self._clock()) - self.t_start)

    def elapsed_ms(self) -> float:
        """Elapsed wall-clock milliseconds since question execution began."""
        return self.elapsed_s() * 1000.0

    def is_soft_cap_reached(self) -> bool:
        """Return True once ``elapsed_s() >= soft_time_cap_s`` (stop calling tools)."""
        return self.elapsed_s() >= self.soft_time_cap_s

    def is_hard_timeout_reached(self) -> bool:
        """Return True once ``elapsed_s() >= hard_timeout_s`` (abort to fallback)."""
        return self.elapsed_s() >= self.hard_timeout_s

    def remaining_hard_s(self) -> float:
        """Seconds remaining before ``hard_timeout_s``."""
        return max(0.0, self.hard_timeout_s - self.elapsed_s())

    def remaining_budget(self, cap: float | None = None) -> float:
        """Return remaining seconds before hard timeout, optionally capped at ``cap``."""
        rem = self.remaining_hard_s()
        if cap is None:
            return rem
        return max(0.0, min(rem, float(cap)))

    def can_take_step(self, state: AgentState) -> tuple[bool, str | None]:
        """Check whether another Main LLM reasoning step is permitted."""
        if self.is_hard_timeout_reached():
            return False, "HARD_TIMEOUT_REACHED"
        if self.is_soft_cap_reached():
            return False, "SOFT_TIME_CAP_REACHED"
        if state.step_count >= state.max_steps:
            return False, "MAX_STEPS_REACHED"
        return True, None

    def can_call_tool(self, state: AgentState) -> tuple[bool, str | None]:
        """Check whether another non-terminal business tool execution is permitted."""
        if self.is_hard_timeout_reached():
            return False, "HARD_TIMEOUT_REACHED"
        if self.is_soft_cap_reached():
            return False, "SOFT_TIME_CAP_REACHED"
        if state.tool_call_count >= state.max_tool_calls:
            return False, "MAX_TOOL_CALLS_REACHED"
        return True, None

    def can_retry_parse_error(self, state: AgentState) -> bool:
        """Return True if ``parse_error_count`` is still within ``max_parse_errors``."""
        return state.parse_error_count <= self.config.max_parse_errors

    def can_force_finalize(self, *, min_margin_s: float = 4.0) -> bool:
        """Return True if enough time remains before hard timeout to run Force Finalize."""
        return self.remaining_hard_s() > float(min_margin_s)

    def can_verify(self, *, min_remaining_s: float = 20.0) -> bool:
        """Return True if enough time remains to invoke the optional Verification Agent."""
        return self.remaining_hard_s() >= float(min_remaining_s)
