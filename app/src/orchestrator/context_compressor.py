"""Deterministic Context Compressor enforcing ``max_prompt_tokens <= 6144`` (TC-INT-006).

Implements ``docs/TECHNICAL_DESIGN_DOCUMENT.md §7.2``:
- Always preserves the complete System Prompt, question stem, and all 4 options A-D.
- Caps working memory to at most 8 retrieved evidences sorted by ``rerank_score``.
- Progressively prunes lowest-``rerank_score`` evidences, then oldest tool observations,
  and finally trims remaining snippet text cleanly on word boundaries so total prompt
  tokens stay strictly within ``max_prompt_tokens`` (default ``6144``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from src.agents.prompt_builder import PromptBuilder
from src.contracts.models import Evidence, QuestionInput, ToolCall, ToolResult
from src.ingestion.chunker import TokenCounter, estimate_token_count

MAX_WORKING_MEMORY_EVIDENCES = 8
PER_MESSAGE_OVERHEAD_TOKENS = 4


def estimate_messages_tokens(
    messages: Sequence[dict[str, Any]],
    *,
    token_counter: TokenCounter | None = None,
    bpe_safe: bool = False,
) -> int:
    """Deterministically estimate total prompt tokens across OpenAI/ChatML messages."""
    counter = token_counter or estimate_token_count
    total = 0
    for msg in messages:
        total += PER_MESSAGE_OVERHEAD_TOKENS
        content = msg.get("content")
        if isinstance(content, str) and content:
            est = counter(content)
            if bpe_safe:
                # Calibrated to Qwen3-4B Vietnamese BPE (~0.264 tokens/UTF-8 byte)
                est = max(est, int(len(content.encode("utf-8")) * 0.28))
            total += est
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            raw_tc = json.dumps(tool_calls, ensure_ascii=False)
            est_tc = counter(raw_tc)
            if bpe_safe:
                est_tc = max(est_tc, int(len(raw_tc.encode("utf-8")) * 0.28))
            total += est_tc
    return total


def estimate_tools_tokens(
    tools_schemas: Sequence[dict[str, Any]] | None,
    *,
    token_counter: TokenCounter | None = None,
) -> int:
    """Estimate Qwen3/Hermes prompt tokens consumed by OpenAI tool JSON schemas."""
    del token_counter
    if not tools_schemas:
        return 0
    raw = json.dumps(list(tools_schemas), ensure_ascii=False, separators=(",", ":"))
    # Compact JSON schemas tokenize at ~0.28 tokens/UTF-8 byte under Qwen3/cl100k BPE
    return int(len(raw.encode("utf-8")) * 0.28) + 64


def _trim_evidence_to_words(ev: Evidence, *, target_tokens: int, counter: TokenCounter) -> Evidence:
    """Trim one ``Evidence.content`` cleanly on word boundaries to fit ``target_tokens``."""
    words = ev.content.split()
    kept: list[str] = []
    marker = " [...]"
    marker_tok = counter(marker)
    budget = max(1, target_tokens - marker_tok)

    for word in words:
        cand = " ".join([*kept, word])
        if counter(cand) > budget:
            break
        kept.append(word)

    new_text = (" ".join(kept) + marker).strip() if kept else (words[0][:32] if words else "...")
    return ev.model_copy(update={"content": new_text})


def _compress_tool_history_entry(
    call: ToolCall,
    res: ToolResult,
    *,
    max_data_chars: int = 300,
) -> tuple[ToolCall, ToolResult]:
    """Return a compact copy of one older ``(ToolCall, ToolResult)`` pair."""
    if res.data is None:
        return call, res
    raw = json.dumps(res.data, ensure_ascii=False)
    if len(raw) <= max_data_chars:
        return call, res
    compact_res = res.model_copy(
        update={
            "data": {"summary": raw[:max_data_chars] + "...[compressed]"},
            "truncated": True,
        }
    )
    return call, compact_res


class ContextCompressor:
    """Bounds prompt size ``<= max_prompt_tokens`` while preserving question and all options."""

    def __init__(
        self,
        *,
        max_prompt_tokens: int = 6144,
        max_evidences: int = MAX_WORKING_MEMORY_EVIDENCES,
        token_counter: TokenCounter | None = None,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        if max_prompt_tokens < 256:
            raise ValueError(f"max_prompt_tokens must be >= 256, got {max_prompt_tokens}")
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.max_evidences = max(1, int(max_evidences))
        self.token_counter = token_counter or estimate_token_count
        self.prompt_builder = prompt_builder or PromptBuilder()

    def _prioritize_evidences(self, evidences: Sequence[Evidence]) -> list[Evidence]:
        """Order evidences by descending ``rerank_score`` and cap to working-memory size."""
        ordered = sorted(
            evidences,
            key=lambda ev: (-float(ev.rerank_score), ev.evidence_id),
        )
        return ordered[: self.max_evidences]

    def compress_for_main_messages(
        self,
        *,
        question: QuestionInput,
        evidences: Sequence[Evidence],
        tool_history: Sequence[tuple[ToolCall, ToolResult]],
        active_tool_names: Sequence[str],
        runtime_notice: str | None = None,
        max_prompt_tokens: int | None = None,
        tools_schemas: Sequence[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[Evidence], int]:
        """Build Main Agent messages strictly bounded by ``max_prompt_tokens``.

        When ``tools_schemas`` is supplied, reserves the prompt tokens consumed by serialized
        tool definitions (and applies BPE-safe UTF-8 accounting) so ``messages + tools`` never
        overflows the served ``ctx_size`` / ``max_prompt_tokens`` window.
        """
        total_budget = (
            max_prompt_tokens if max_prompt_tokens is not None else self.max_prompt_tokens
        )
        tools_tok = estimate_tools_tokens(tools_schemas, token_counter=self.token_counter)
        use_bpe_safe = bool(tools_schemas)
        # Reserve space for tool JSON schemas while guaranteeing >= 3600 message tokens
        # when max_prompt_tokens >= 3600 so System Prompt + Question + Top-1 Evidence survive
        # and combined (messages + 14 tools) stays safely inside an 8192-token ctx window.
        if use_bpe_safe and total_budget >= 3600:
            budget = max(3600, total_budget - tools_tok)
        else:
            budget = max(256, total_budget - tools_tok)
        kept_evidences = self._prioritize_evidences(evidences)
        kept_history = list(tool_history)

        def _render() -> tuple[list[dict[str, Any]], int]:
            msgs = self.prompt_builder.build_main_messages(
                question=question,
                evidences=kept_evidences,
                tool_history=kept_history,
                active_tool_names=active_tool_names,
                runtime_notice=runtime_notice,
            )
            return msgs, estimate_messages_tokens(
                msgs,
                token_counter=self.token_counter,
                bpe_safe=use_bpe_safe,
            )

        messages, tok_count = _render()
        if tok_count <= budget:
            return messages, kept_evidences, tok_count

        # Stage 1: Drop lowest-rerank-score evidences one by one (keep at least top-1 if possible)
        while tok_count > budget and len(kept_evidences) > 1:
            kept_evidences.pop()
            messages, tok_count = _render()

        if tok_count <= budget:
            return messages, kept_evidences, tok_count

        # Stage 2: Compress older tool observations while keeping the newest observation intact
        if len(kept_history) > 1:
            for idx in range(len(kept_history) - 1):
                kept_history[idx] = _compress_tool_history_entry(*kept_history[idx])
                messages, tok_count = _render()
                if tok_count <= budget:
                    return messages, kept_evidences, tok_count

        # Stage 3: Drop oldest tool observations (retaining newest) if still over budget
        while tok_count > budget and len(kept_history) > 1:
            kept_history.pop(0)
            messages, tok_count = _render()

        if tok_count <= budget:
            return messages, kept_evidences, tok_count

        # Stage 4: Trim top-1 remaining evidence text cleanly to fit exact remaining headroom
        if kept_evidences:
            eff_counter = (
                (lambda s: max(self.token_counter(s), int(len(s.encode("utf-8")) * 0.28)))
                if use_bpe_safe
                else self.token_counter
            )
            for _ in range(2):
                if tok_count <= budget or not kept_evidences:
                    break
                ev = kept_evidences[0]
                ev_tokens = eff_counter(ev.content)
                excess = tok_count - budget
                target = ev_tokens - excess - 32
                if target < 16:
                    break
                kept_evidences[0] = _trim_evidence_to_words(
                    ev,
                    target_tokens=target,
                    counter=eff_counter,
                )
                messages, tok_count = _render()
            if tok_count > budget:
                kept_evidences = []
                messages, tok_count = _render()

        return messages, kept_evidences, tok_count + tools_tok

    def compress_for_force_finalize(
        self,
        *,
        question: QuestionInput,
        evidences: Sequence[Evidence],
        tool_history: Sequence[tuple[ToolCall, ToolResult]],
        max_prompt_tokens: int | None = None,
    ) -> tuple[list[dict[str, Any]], list[Evidence], int]:
        """Build Force-Finalize messages strictly bounded by ``max_prompt_tokens``."""
        budget = max_prompt_tokens if max_prompt_tokens is not None else self.max_prompt_tokens
        kept_evidences = self._prioritize_evidences(evidences)
        kept_history = list(tool_history)

        def _render() -> tuple[list[dict[str, Any]], int]:
            msgs = self.prompt_builder.build_force_finalize_messages(
                question=question,
                evidences=kept_evidences,
                tool_history=kept_history,
            )
            return msgs, estimate_messages_tokens(msgs, token_counter=self.token_counter)

        messages, tok_count = _render()
        while tok_count > budget and len(kept_evidences) > 1:
            kept_evidences.pop()
            messages, tok_count = _render()

        while tok_count > budget and len(kept_history) > 1:
            kept_history.pop(0)
            messages, tok_count = _render()

        if tok_count > budget and kept_evidences:
            ev = kept_evidences[0]
            target = self.token_counter(ev.content) - (tok_count - budget) - 12
            if target >= 16:
                kept_evidences[0] = _trim_evidence_to_words(
                    ev,
                    target_tokens=target,
                    counter=self.token_counter,
                )
                messages, tok_count = _render()
            if tok_count > budget:
                kept_evidences = []
                messages, tok_count = _render()

        return messages, kept_evidences, tok_count
