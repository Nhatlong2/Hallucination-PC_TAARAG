"""Abstract ``BaseTool`` contract and standard tool error taxonomy (M3-T01).

Implements ``docs/TOOL_CALLING_SPEC.md §1``:
- 6 canonical error codes (``ToolErrorCode``)
- Structured ``ToolExecutionError`` for deterministic error propagation to ``ToolExecutor``
- ``BaseTool`` ABC exporting OpenAI-compatible ``tools`` JSON Schemas for
  ``vLLM --tool-call-parser hermes`` and ``llama-server --jinja``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any, ClassVar, Literal

from pydantic import BaseModel

ToolPriority = Literal["P0", "P1", "P2"]


class ToolErrorCode(StrEnum):
    """Canonical tool error codes defined in ``docs/TOOL_CALLING_SPEC.md §1``."""

    ERR_INVALID_ARGS = "ERR_INVALID_ARGS"
    ERR_TOOL_TIMEOUT = "ERR_TOOL_TIMEOUT"
    ERR_NOT_FOUND = "ERR_NOT_FOUND"
    ERR_COMPUTATION_ERROR = "ERR_COMPUTATION_ERROR"
    ERR_SECURITY_BLOCKED = "ERR_SECURITY_BLOCKED"
    ERR_SERVICE_UNAVAILABLE = "ERR_SERVICE_UNAVAILABLE"


class ToolExecutionError(Exception):
    """Structured domain exception raised inside a ``BaseTool.execute`` implementation."""

    def __init__(self, error_code: ToolErrorCode | str, message: str) -> None:
        self.error_code = (
            error_code
            if isinstance(error_code, ToolErrorCode)
            else ToolErrorCode(str(error_code))
        )
        self.message = str(message)
        super().__init__(f"{self.error_code.value}: {self.message}")


def _clean_json_schema_for_llm(schema: dict[str, Any]) -> dict[str, Any]:
    """Produce a compact JSON Schema compatible with vLLM Hermes & llama-server.

    Recursively strips redundant Pydantic v2 ``title`` metadata (including nested
    ``$defs`` / ``items`` / ``anyOf``) without altering validation semantics.
    """

    def _strip_titles(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: _strip_titles(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [_strip_titles(item) for item in node]
        return node

    cleaned = _strip_titles(schema)
    return cleaned if isinstance(cleaned, dict) else dict(schema)


class BaseTool(ABC):
    """Abstract base interface for every allowlisted PC-TAARAG tool (0 extra neural params)."""

    tool_id: ClassVar[str]
    name: ClassVar[str]
    priority: ClassVar[ToolPriority] = "P0"
    description: ClassVar[str]
    timeout_s: ClassVar[float] = 1.0
    input_model: ClassVar[type[BaseModel]]
    output_model: ClassVar[type[BaseModel]]
    is_terminal: ClassVar[bool] = False
    is_stub: ClassVar[bool] = False

    def to_openai_tool_schema(self) -> dict[str, Any]:
        """Export OpenAI-compatible tool definition for Hermes / Jinja tool-calling."""
        raw_params = self.input_model.model_json_schema()
        parameters = _clean_json_schema_for_llm(raw_params)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }

    @abstractmethod
    def execute(self, validated_input: Any) -> BaseModel:
        """Execute the tool on a validated ``self.input_model`` instance."""
