"""Safe Tool Executor with Allowlist, Pydantic Validation, Timeout, Sanitizer & Dedup Hash.

Implements ``M3-T02`` (``docs/API_CONTRACTS.md §4`` & ``docs/TOOL_CALLING_SPEC.md §1``):
- Never leaks unhandled exceptions: every failure mode is wrapped into a validated
  ``ToolResult(status="ok" | "error" | "timeout" | "blocked")``.
- Enforces static allowlist via ``ToolRegistry``, strict Pydantic v2 argument validation,
  per-call bounded execution timeout (non-blocking shutdown on timeout), recursive
  prompt-injection sanitization, and output size capping (``max_output_chars=2400``).
- Provides deterministic order-independent ``compute_args_hash`` for tool-call dedup.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

from pydantic import ValidationError

from src.contracts.models import ToolCall, ToolResult
from src.retrieval.sanitizer import sanitize_retrieved_text
from src.tools.base import ToolErrorCode, ToolExecutionError
from src.tools.registry import ToolRegistry

DEFAULT_MAX_OUTPUT_CHARS = 2400


def compute_args_hash(tool_name: str, arguments: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash independent of JSON key order."""
    canonical = json.dumps(
        {"name": tool_name, "arguments": arguments},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _sanitize_value(value: Any) -> Any:
    """Recursively strip LLM control tokens from every string inside a tool output dict."""
    if isinstance(value, str):
        return sanitize_retrieved_text(value, max_chars=20_000)
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value]
    return value


def _serialized_len(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _truncate_strings_in_place(obj: Any, *, max_str_len: int) -> Any:
    if isinstance(obj, str):
        if len(obj) <= max_str_len:
            return obj
        marker = "...[truncated]"
        cut = max(1, max_str_len - len(marker))
        return obj[:cut].rstrip() + marker
    if isinstance(obj, dict):
        return {k: _truncate_strings_in_place(v, max_str_len=max_str_len) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_truncate_strings_in_place(item, max_str_len=max_str_len) for item in obj]
    return obj


def _cap_output_payload(
    data: dict[str, Any],
    *,
    max_output_chars: int,
) -> tuple[dict[str, Any], bool]:
    """Ensure JSON-serialized ``data`` stays within ``max_output_chars`` safely."""
    if _serialized_len(data) <= max_output_chars:
        return data, False

    # Progressive string cap preserving structured keys when possible
    for str_cap in (1200, 600, 300, 150, 80):
        candidate = _truncate_strings_in_place(data, max_str_len=str_cap)
        if _serialized_len(candidate) <= max_output_chars:
            return candidate, True

    # Trim long lists if still over budget
    trimmed_lists: dict[str, Any] = {}
    for k, v in data.items():
        if isinstance(v, list) and len(v) > 2:
            trimmed_lists[k] = _truncate_strings_in_place(v[:2], max_str_len=120)
        else:
            trimmed_lists[k] = _truncate_strings_in_place(v, max_str_len=120)
    if _serialized_len(trimmed_lists) <= max_output_chars:
        return trimmed_lists, True

    # Final hard fallback envelope strictly bounded under max_output_chars
    raw_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    preview_budget = max(32, max_output_chars - 80)
    return (
        {
            "truncated_preview": raw_json[:preview_budget],
            "original_chars": len(raw_json),
        },
        True,
    )


class ToolExecutor:
    """Hardened runtime executor enforcing allowlist, schema validation, timeout & sanitization."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        if max_output_chars < 128:
            raise ValueError(f"max_output_chars must be >= 128, got {max_output_chars}")
        self.registry = registry
        self.max_output_chars = int(max_output_chars)

    def make_tool_call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        step_index: int = 0,
        call_id: str | None = None,
    ) -> ToolCall:
        """Build a normalized ``ToolCall`` contract stamped with canonical ``args_hash``."""
        tool = self.registry.get(tool_name)
        tool_id = tool.tool_id if tool is not None else "UNLISTED"
        return ToolCall(
            call_id=call_id or f"call-{uuid.uuid4().hex[:10]}",
            tool_id=tool_id,
            tool_name=tool_name,
            arguments=arguments,
            args_hash=compute_args_hash(tool_name, arguments),
            step_index=step_index,
        )

    def execute_validated(
        self,
        tool_call: ToolCall,
        *,
        remaining_time_s: float = 30.0,
    ) -> ToolResult:
        """Execute a ``ToolCall`` safely, returning a contract-compliant ``ToolResult``.

        Guarantees zero unhandled exceptions (``API_CONTRACTS.md §4``).
        """
        t0 = time.perf_counter()

        def _elapsed_ms() -> float:
            return round((time.perf_counter() - t0) * 1000.0, 3)

        try:
            # 1. Static Allowlist Gate (CON-011 / TC-INT-003)
            if not self.registry.is_allowed(tool_call.tool_name):
                return ToolResult(
                    call_id=tool_call.call_id,
                    tool_name=tool_call.tool_name,
                    status="blocked",
                    data=None,
                    error_code=ToolErrorCode.ERR_SECURITY_BLOCKED.value,
                    error_message=(
                        f"Tool {tool_call.tool_name!r} is not in the active allowlist (CON-011)."
                    ),
                    latency_ms=_elapsed_ms(),
                    truncated=False,
                )

            tool = self.registry.get(tool_call.tool_name)
            if tool is None:
                return ToolResult(
                    call_id=tool_call.call_id,
                    tool_name=tool_call.tool_name,
                    status="blocked",
                    data=None,
                    error_code=ToolErrorCode.ERR_SECURITY_BLOCKED.value,
                    error_message=f"Tool {tool_call.tool_name!r} could not be resolved.",
                    latency_ms=_elapsed_ms(),
                    truncated=False,
                )

            # 2. Strict Pydantic v2 Argument Validation (extra="forbid")
            try:
                validated_input = tool.input_model.model_validate(tool_call.arguments)
            except ValidationError as exc:
                # Keep field names and correction hints within the agent's
                # feedback budget, without echoing payloads or documentation URLs.
                issues = exc.errors(include_url=False, include_context=False, include_input=False)
                message = " | ".join(
                    f"{'.'.join(map(str, issue['loc'])) or tool_call.tool_name}: {issue['msg']}"
                    for issue in issues[:6]
                )
                return ToolResult(
                    call_id=tool_call.call_id,
                    tool_name=tool_call.tool_name,
                    status="error",
                    data=None,
                    error_code=ToolErrorCode.ERR_INVALID_ARGS.value,
                    error_message=sanitize_retrieved_text(message, max_chars=400) or "Check tool arguments.",
                    latency_ms=_elapsed_ms(),
                    truncated=False,
                )

            # 3. Effective timeout enforcement
            eff_timeout = min(float(tool.timeout_s), float(remaining_time_s))
            if eff_timeout <= 0.0:
                return ToolResult(
                    call_id=tool_call.call_id,
                    tool_name=tool_call.tool_name,
                    status="timeout",
                    data=None,
                    error_code=ToolErrorCode.ERR_TOOL_TIMEOUT.value,
                    error_message="Remaining time budget exhausted before tool execution.",
                    latency_ms=_elapsed_ms(),
                    truncated=False,
                )

            # 4. Bounded execution using non-blocking shutdown on timeout
            pool = ThreadPoolExecutor(max_workers=1)
            try:
                future = pool.submit(tool.execute, validated_input)
                raw_output = future.result(timeout=eff_timeout)
            except FuturesTimeoutError:
                return ToolResult(
                    call_id=tool_call.call_id,
                    tool_name=tool_call.tool_name,
                    status="timeout",
                    data=None,
                    error_code=ToolErrorCode.ERR_TOOL_TIMEOUT.value,
                    error_message=(
                        f"Tool {tool_call.tool_name!r} exceeded timeout ({eff_timeout:.2f}s)."
                    ),
                    latency_ms=_elapsed_ms(),
                    truncated=False,
                )
            except ToolExecutionError as exc:
                status = (
                    "blocked"
                    if exc.error_code == ToolErrorCode.ERR_SECURITY_BLOCKED
                    else "error"
                )
                return ToolResult(
                    call_id=tool_call.call_id,
                    tool_name=tool_call.tool_name,
                    status=status,
                    data=None,
                    error_code=exc.error_code.value,
                    error_message=exc.message,
                    latency_ms=_elapsed_ms(),
                    truncated=False,
                )
            except Exception as exc:  # noqa: BLE001
                return ToolResult(
                    call_id=tool_call.call_id,
                    tool_name=tool_call.tool_name,
                    status="error",
                    data=None,
                    error_code=ToolErrorCode.ERR_COMPUTATION_ERROR.value,
                    error_message=f"{type(exc).__name__}: {exc}",
                    latency_ms=_elapsed_ms(),
                    truncated=False,
                )
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

            # 5. Output contract validation, sanitization, and size capping
            validated_output = tool.output_model.model_validate(
                raw_output.model_dump() if hasattr(raw_output, "model_dump") else raw_output
            )
            sanitized_data = _sanitize_value(validated_output.model_dump(mode="json"))
            capped_data, was_truncated = _cap_output_payload(
                sanitized_data,
                max_output_chars=self.max_output_chars,
            )

            return ToolResult(
                call_id=tool_call.call_id,
                tool_name=tool_call.tool_name,
                status="ok",
                data=capped_data,
                error_code=None,
                error_message=None,
                latency_ms=_elapsed_ms(),
                truncated=was_truncated,
            )

        except Exception as exc:  # noqa: BLE001
            # Absolute outer defense so no exception can ever escape to the Orchestrator
            return ToolResult(
                call_id=tool_call.call_id,
                tool_name=tool_call.tool_name,
                status="error",
                data=None,
                error_code=ToolErrorCode.ERR_COMPUTATION_ERROR.value,
                error_message=f"Unexpected executor error ({type(exc).__name__}): {exc}",
                latency_ms=_elapsed_ms(),
                truncated=False,
            )
