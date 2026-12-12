"""Deterministic evidence- and tool-grounded fallback answer selector (TDD §17.1).

Guarantees 100% reproducible answer selection within ``{A, B, C, D}`` with zero
randomness (NFR-003, AC-004) whenever the LLM fails, times out, trips the circuit
breaker, or emits an invalid/unparseable output.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from typing import Any

from src.contracts.models import (
    AnswerLabel,
    AnswerOption,
    Evidence,
    QuestionInput,
    QuestionType,
    ToolCall,
    ToolResult,
    canonicalize_answer_labels,
    format_answer_labels,
)

TECH_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./:-][a-z0-9]+)*", flags=re.IGNORECASE)
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])")
STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "in",
        "on",
        "to",
        "for",
        "is",
        "are",
        "cua",
        "va",
        "la",
        "trong",
        "cho",
        "voi",
        "cac",
        "mot",
        "của",
        "và",
        "là",
        "các",
        "một",
        "được",
        "khi",
        "tại",
    }
)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).lower()).strip()


def _tokenize_technical(text: str) -> set[str]:
    norm = _normalize_text(text)
    tokens = set(TECH_TOKEN_RE.findall(norm))
    return {tok for tok in tokens if len(tok) >= 2 and tok not in STOPWORDS}


def _extract_numbers(text: str) -> list[float]:
    values: list[float] = []
    for raw in NUMBER_RE.findall(text):
        try:
            num = float(raw)
        except ValueError:
            continue
        if math.isfinite(num):
            values.append(num)
    return values


def _flatten_tool_values(data: Any) -> tuple[list[str], list[float]]:
    """Recursively extract concrete string and numeric facts from a ToolResult payload."""
    strings: list[str] = []
    numbers: list[float] = []

    def _visit(val: Any) -> None:
        if isinstance(val, bool) or val is None:
            return
        if isinstance(val, int | float):
            fval = float(val)
            if math.isfinite(fval):
                numbers.append(fval)
                strings.append(str(val))
            return
        if isinstance(val, str):
            cleaned = val.strip()
            if cleaned:
                strings.append(cleaned)
                numbers.extend(_extract_numbers(cleaned))
            return
        if isinstance(val, list | tuple):
            for elem in val:
                _visit(elem)
            return
        if isinstance(val, dict):
            for nested in val.values():
                _visit(nested)

    _visit(data)
    return strings, numbers


def _numbers_match(val_a: float, val_b: float, rel_tol: float = 1e-3) -> bool:
    if val_a == 0.0 and val_b == 0.0:
        return True
    return math.isclose(val_a, val_b, rel_tol=rel_tol, abs_tol=1e-6)


class DeterministicFallbackSelector:
    """Zero-randomness fallback selector combining tool matches and RAG evidence overlap."""

    def _score_options(
        self,
        question: QuestionInput,
        evidences: Sequence[Evidence],
        tool_history: Sequence[tuple[ToolCall, ToolResult]],
    ) -> tuple[
        list[AnswerOption],
        dict[AnswerLabel, float],
        dict[AnswerLabel, float],
        dict[AnswerLabel, list[str]],
    ]:
        """Compute deterministic raw and normalized evidence/tool match scores per option."""
        ordered_options = sorted(question.options, key=lambda opt: opt.label.value)
        raw_scores: dict[AnswerLabel, float] = {opt.label: 0.0 for opt in ordered_options}
        match_reasons: dict[AnswerLabel, list[str]] = {opt.label: [] for opt in ordered_options}

        # 1. Score exact & token matches against successful deterministic tool outputs
        tool_strings: list[str] = []
        tool_numbers: list[float] = []
        for call, result in tool_history:
            if call.tool_name == "submit_answer":
                continue
            if result.status == "ok" and result.data:
                s_vals, n_vals = _flatten_tool_values(result.data)
                tool_strings.extend(s_vals)
                tool_numbers.extend(n_vals)

        norm_tool_strings = [_normalize_text(s) for s in tool_strings if len(s.strip()) >= 2]
        tool_tokens: set[str] = set()
        for s_val in norm_tool_strings:
            tool_tokens.update(_tokenize_technical(s_val))

        for opt in ordered_options:
            opt_norm = _normalize_text(opt.text)
            opt_tokens = _tokenize_technical(opt.text)
            opt_numbers = _extract_numbers(opt.text)

            tool_exact_hits = 0
            for t_str in norm_tool_strings:
                if len(t_str) >= 3 and (
                    t_str in opt_norm or (len(opt_norm) >= 3 and opt_norm in t_str)
                ):
                    tool_exact_hits += 1
            if tool_exact_hits > 0:
                raw_scores[opt.label] += 3.0 * min(tool_exact_hits, 3)
                match_reasons[opt.label].append(f"tool_exact={tool_exact_hits}")

            num_hits = sum(
                1
                for o_num in opt_numbers
                if any(_numbers_match(o_num, t_num) for t_num in tool_numbers)
            )
            if num_hits > 0:
                raw_scores[opt.label] += 2.5 * min(num_hits, 2)
                match_reasons[opt.label].append(f"tool_num={num_hits}")

            if opt_tokens and tool_tokens:
                overlap_ratio = len(opt_tokens & tool_tokens) / len(opt_tokens)
                if overlap_ratio > 0.0:
                    raw_scores[opt.label] += 1.5 * overlap_ratio

        # 2. Score overlap and explicit option linkage against retrieved RAG evidences
        for opt in ordered_options:
            opt_norm = _normalize_text(opt.text)
            opt_tokens = _tokenize_technical(opt.text)
            ev_score = 0.0
            for ev in evidences:
                weight = max(float(ev.rerank_score), 0.1)
                ev_norm = _normalize_text(ev.content)
                ev_tokens = _tokenize_technical(ev.content)

                if opt.label in ev.linked_options:
                    ev_score += 0.5 * weight
                if len(opt_norm) >= 3 and opt_norm in ev_norm:
                    ev_score += 1.5 * weight
                if opt_tokens and ev_tokens:
                    overlap = len(opt_tokens & ev_tokens) / len(opt_tokens)
                    ev_score += weight * overlap

            if ev_score > 0.0:
                raw_scores[opt.label] += ev_score
                match_reasons[opt.label].append(f"evidence={ev_score:.3f}")

        # 3. Normalize to deterministic score distribution
        total_score = sum(raw_scores.values())
        if total_score > 0.0:
            normalized_scores = {
                lbl: round(score / total_score, 6) for lbl, score in raw_scores.items()
            }
        else:
            uniform = round(1.0 / len(ordered_options), 6)
            normalized_scores = {opt.label: uniform for opt in ordered_options}

        return ordered_options, raw_scores, normalized_scores, match_reasons

    def select(
        self,
        question: QuestionInput,
        evidences: Sequence[Evidence],
        tool_history: Sequence[tuple[ToolCall, ToolResult]],
    ) -> tuple[AnswerLabel, dict[AnswerLabel, float], str]:
        """Select a guaranteed valid AnswerLabel from ``question.options`` deterministically."""
        ordered_options, raw_scores, normalized_scores, match_reasons = self._score_options(
            question=question,
            evidences=evidences,
            tool_history=tool_history,
        )
        best_label = min(
            (opt.label for opt in ordered_options),
            key=lambda lbl: (-raw_scores[lbl], lbl.value),
        )
        reason_detail = ", ".join(match_reasons[best_label]) or "lexicographical_tie_break"
        rationale = (
            f"Deterministic fallback selected {best_label.value} "
            f"(score={normalized_scores[best_label]:.4f}; signals: {reason_detail})."
        )
        return best_label, normalized_scores, rationale

    def select_answers(
        self,
        question: QuestionInput,
        evidences: Sequence[Evidence],
        tool_history: Sequence[tuple[ToolCall, ToolResult]],
    ) -> tuple[list[AnswerLabel], dict[AnswerLabel, float], str]:
        """Deterministically select one or more valid labels matching ``question.question_type``."""
        if question.question_type != QuestionType.MULTI_CHOICE:
            best_label, normalized_scores, rationale = self.select(
                question=question,
                evidences=evidences,
                tool_history=tool_history,
            )
            return [best_label], normalized_scores, rationale

        ordered_options, raw_scores, normalized_scores, match_reasons = self._score_options(
            question=question,
            evidences=evidences,
            tool_history=tool_history,
        )
        best_label = min(
            (opt.label for opt in ordered_options),
            key=lambda lbl: (-raw_scores[lbl], lbl.value),
        )
        max_raw = max(raw_scores.values())
        min_raw = min(raw_scores.values())

        if max_raw > 0.0 and max_raw > min_raw:
            mean_raw = sum(raw_scores.values()) / len(ordered_options)
            threshold = max(mean_raw, 0.60 * max_raw)
            selected = canonicalize_answer_labels(
                [opt.label for opt in ordered_options if raw_scores[opt.label] >= threshold]
            )
            if not selected:
                selected = [best_label]
        else:
            selected = [best_label]

        rendered = format_answer_labels(selected)
        signals = (
            "; ".join(
                f"{lbl.value}:{'+'.join(match_reasons[lbl]) or 'tie'}"
                for lbl in selected
            )
            or "lexicographical_tie_break"
        )
        rationale = (
            f"Deterministic multi-choice fallback selected {rendered} "
            f"(signals: {signals})."
        )
        return selected, normalized_scores, rationale
