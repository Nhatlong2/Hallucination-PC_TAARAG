"""Competition I/O adapter isolating BTC file/API formats from internal contracts.

Implements ``docs/API_CONTRACTS.md §1 & §3.2`` and ``TDD §12.2`` (FR-001, FR-013,
CON-007, OQ-04, OQ-12). Supports Batch JSONL, Batch CSV, and Single-Question JSON
payloads while normalizing labels (``a/b/c/d`` -> ``A/B/C/D``) and stripping
unsafe control characters.
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from src.contracts.models import (
    AnswerLabel,
    AnswerOption,
    FinalAnswer,
    QuestionInput,
    QuestionType,
    canonicalize_answer_labels,
    format_answer_labels,
)

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
LABEL_STRIP_RE = re.compile(r"^[\s(\[]*([A-Za-z])[\s)\].,:]*$")
MULTI_LABEL_SPLIT_RE = re.compile(r"(?:\s*(?:,|;|\||/|&|\+|\bvà\b|\bva\b|\band\b)\s*|\s+)", re.I)
QUESTION_TYPE_ALIASES: dict[str, QuestionType] = {
    "single_choice": QuestionType.SINGLE_CHOICE,
    "single-choice": QuestionType.SINGLE_CHOICE,
    "single": QuestionType.SINGLE_CHOICE,
    "multi_choice": QuestionType.MULTI_CHOICE,
    "multi-choice": QuestionType.MULTI_CHOICE,
    "multiple_choice": QuestionType.MULTI_CHOICE,
    "multiple-choice": QuestionType.MULTI_CHOICE,
    "multi_select": QuestionType.MULTI_CHOICE,
    "multiple_select": QuestionType.MULTI_CHOICE,
    "multiselect": QuestionType.MULTI_CHOICE,
    "true_false": QuestionType.TRUE_FALSE,
    "true-false": QuestionType.TRUE_FALSE,
    "boolean": QuestionType.TRUE_FALSE,
    "tf": QuestionType.TRUE_FALSE,
}
MultiAnswerFormat = Literal["csv_string", "list"]
OPTION_COLUMN_CANDIDATES: tuple[tuple[AnswerLabel, tuple[str, ...]], ...] = (
    (AnswerLabel.A, ("option_a", "opt_a", "choice_a", "a", "A")),
    (AnswerLabel.B, ("option_b", "opt_b", "choice_b", "b", "B")),
    (AnswerLabel.C, ("option_c", "opt_c", "choice_c", "c", "C")),
    (AnswerLabel.D, ("option_d", "opt_d", "choice_d", "d", "D")),
)


def sanitize_input_text(text: Any, *, max_length: int = 8000) -> str:
    """Normalize Unicode NFC, strip control characters, trim, and bound input text length."""
    raw = "" if text is None else str(text)
    normalized = unicodedata.normalize("NFC", raw)
    cleaned = CONTROL_CHARS_RE.sub("", normalized).strip()
    return cleaned[:max_length]


def normalize_answer_label(raw: Any) -> AnswerLabel:
    """Normalize raw option labels (e.g., ``'a'``, ``'b)'``, ``' C. '``) to ``AnswerLabel``."""
    if isinstance(raw, AnswerLabel):
        return raw
    text = sanitize_input_text(raw, max_length=32)
    match = LABEL_STRIP_RE.match(text)
    if not match:
        raise ValueError(f"Invalid answer option label: {raw!r}")
    candidate = match.group(1).upper()
    try:
        return AnswerLabel(candidate)
    except ValueError as exc:
        raise ValueError(f"Answer option label {raw!r} is outside {{A, B, C, D}}") from exc


def normalize_answer_labels(raw: Any) -> list[AnswerLabel]:
    """Normalize one or more answer labels (str, list, set) into sorted unique ``AnswerLabel``s."""
    if isinstance(raw, AnswerLabel):
        return [raw]

    if isinstance(raw, list | tuple | set | frozenset):
        if not raw:
            raise ValueError("Answer label collection must not be empty")
        return canonicalize_answer_labels([normalize_answer_label(item) for item in raw])

    if isinstance(raw, str):
        text = sanitize_input_text(raw, max_length=128)
        if not text:
            raise ValueError("Answer label string must not be empty")
        if text.startswith("[") and text.endswith("]"):
            try:
                loaded = json.loads(text)
            except json.JSONDecodeError:
                loaded = None
            if isinstance(loaded, list):
                return normalize_answer_labels(loaded)
        stripped = text.strip("[]() ")
        if not stripped:
            raise ValueError(f"Invalid answer label string: {raw!r}")
        parts = [tok for tok in MULTI_LABEL_SPLIT_RE.split(stripped) if tok and tok.strip()]
        if not parts:
            raise ValueError(f"Invalid answer label string: {raw!r}")
        return canonicalize_answer_labels([normalize_answer_label(part) for part in parts])

    raise ValueError(f"Unsupported answer label payload type: {type(raw).__name__}")


def normalize_question_type(raw: Any) -> QuestionType:
    """Normalize question_type strings and common aliases into ``QuestionType``."""
    if isinstance(raw, QuestionType):
        return raw
    if raw is None:
        return QuestionType.SINGLE_CHOICE
    cleaned = sanitize_input_text(raw, max_length=32).lower()
    if not cleaned:
        return QuestionType.SINGLE_CHOICE
    if cleaned in QUESTION_TYPE_ALIASES:
        return QUESTION_TYPE_ALIASES[cleaned]
    return QuestionType(cleaned)


def _parse_options_field(payload: dict[str, Any]) -> list[AnswerOption]:
    """Extract normalized AnswerOption list from list, mapping, or flat CSV-style fields."""
    raw_options = payload.get("options") or payload.get("choices")
    parsed: list[AnswerOption] = []

    if isinstance(raw_options, list):
        default_labels = list(AnswerLabel)
        for idx, item in enumerate(raw_options):
            if isinstance(item, dict):
                label = normalize_answer_label(item.get("label") or item.get("key"))
                text = sanitize_input_text(
                    item.get("text") if "text" in item else item.get("value", ""),
                    max_length=2000,
                )
            else:
                if idx >= len(default_labels):
                    raise ValueError("More than 4 answer options provided")
                label = default_labels[idx]
                text = sanitize_input_text(item, max_length=2000)
            parsed.append(AnswerOption(label=label, text=text))
        return parsed

    if isinstance(raw_options, dict):
        for key, value in raw_options.items():
            label = normalize_answer_label(key)
            text = sanitize_input_text(value, max_length=2000)
            parsed.append(AnswerOption(label=label, text=text))
        parsed.sort(key=lambda opt: opt.label.value)
        return parsed

    # Flat CSV / flat JSON keys (option_a..option_d or A..D)
    for label, candidate_keys in OPTION_COLUMN_CANDIDATES:
        for key in candidate_keys:
            if key in payload and payload[key] is not None:
                text = sanitize_input_text(payload[key], max_length=2000)
                if text:
                    parsed.append(AnswerOption(label=label, text=text))
                    break
    return parsed


def parse_single_question_request(payload: dict[str, Any]) -> QuestionInput:
    """Parse a single BTC request dict (JSONL/CSV/HTTP) into a validated ``QuestionInput``."""
    if not isinstance(payload, dict):
        raise ValueError(
            f"Expected dict payload for question request, got {type(payload).__name__}"
        )

    raw_qid = payload.get("question_id") or payload.get("id") or payload.get("qid")
    question_id = sanitize_input_text(raw_qid, max_length=128)
    raw_qtext = payload.get("question_text") or payload.get("question") or payload.get("prompt")
    question_text = sanitize_input_text(raw_qtext, max_length=8000)

    options = _parse_options_field(payload)

    raw_qtype = payload.get("question_type")
    question_type = normalize_question_type(raw_qtype)

    domain_hint_raw = payload.get("domain_hint") or payload.get("domain")
    domain_hint = sanitize_input_text(domain_hint_raw, max_length=128) if domain_hint_raw else None

    raw_budget = payload.get("time_budget_seconds")
    time_budget = float(raw_budget) if raw_budget not in (None, "") else 60.0

    metadata: dict[str, Any] = {}
    if isinstance(payload.get("metadata"), dict):
        metadata.update(payload["metadata"])

    known_keys = {
        "question_id",
        "id",
        "qid",
        "question_text",
        "question",
        "prompt",
        "options",
        "choices",
        "question_type",
        "domain_hint",
        "domain",
        "time_budget_seconds",
        "metadata",
        "option_a",
        "option_b",
        "option_c",
        "option_d",
        "opt_a",
        "opt_b",
        "opt_c",
        "opt_d",
        "choice_a",
        "choice_b",
        "choice_c",
        "choice_d",
        "a",
        "b",
        "c",
        "d",
        "A",
        "B",
        "C",
        "D",
    }
    for key, value in payload.items():
        if key not in known_keys and value not in (None, ""):
            metadata[key] = value

    return QuestionInput(
        question_id=question_id,
        question_text=question_text,
        options=options,
        question_type=question_type,
        domain_hint=domain_hint,
        time_budget_seconds=time_budget,
        metadata=metadata,
    )


def format_single_question_response(
    answer: FinalAnswer,
    *,
    lowercase_label: bool = False,
    multi_answer_format: MultiAnswerFormat = "csv_string",
    multi_answer_delimiter: str = ",",
) -> dict[str, Any]:
    """Extract the minimal official BTC submission payload from ``FinalAnswer``.

    - Single-choice / true-false: ``{"question_id": "...", "answer": "A"}``
    - Multi-choice: ``{"question_id": "...", "answer": "A,B,D"}`` (``csv_string``)
      or ``{"question_id": "...", "answer": ["A", "B", "D"]}`` (``list``).
    """
    canonical = answer.answers or [answer.answer]
    is_multi = answer.question_type == QuestionType.MULTI_CHOICE or len(canonical) > 1
    if is_multi:
        if multi_answer_format == "list":
            formatted_val: Any = [
                lbl.value.lower() if lowercase_label else lbl.value for lbl in canonical
            ]
        else:
            formatted_val = format_answer_labels(
                canonical,
                delimiter=multi_answer_delimiter,
                lowercase=lowercase_label,
            )
    else:
        formatted_val = answer.answer.value.lower() if lowercase_label else answer.answer.value
    return {
        "question_id": answer.question_id,
        "answer": formatted_val,
    }


def load_questions_jsonl(path: str | Path) -> list[QuestionInput]:
    """Load and normalize a batch of ``QuestionInput`` records from a JSONL file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Questions JSONL file not found: {file_path}")

    questions: list[QuestionInput] = []
    for line_no, raw_line in enumerate(
        file_path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object at {file_path}:{line_no}")
        questions.append(parse_single_question_request(obj))
    return questions


def load_questions_csv(path: str | Path) -> list[QuestionInput]:
    """Load and normalize a batch of ``QuestionInput`` records from a UTF-8 CSV file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Questions CSV file not found: {file_path}")

    questions: list[QuestionInput] = []
    with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if not any((val or "").strip() for val in row.values()):
                continue
            cleaned_row: dict[str, Any] = dict(row)
            if isinstance(cleaned_row.get("options"), str) and cleaned_row["options"].strip():
                cleaned_row["options"] = json.loads(cleaned_row["options"])
            questions.append(parse_single_question_request(cleaned_row))
    return questions


def write_submission_jsonl(
    answers: Sequence[FinalAnswer],
    path: str | Path,
    *,
    lowercase_label: bool = False,
    multi_answer_format: MultiAnswerFormat = "csv_string",
    multi_answer_delimiter: str = ",",
) -> Path:
    """Write minimal ``{"question_id": ..., "answer": ...}`` rows to a JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            format_single_question_response(
                ans,
                lowercase_label=lowercase_label,
                multi_answer_format=multi_answer_format,
                multi_answer_delimiter=multi_answer_delimiter,
            ),
            ensure_ascii=False,
        )
        for ans in answers
    ]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def write_submission_csv(
    answers: Sequence[FinalAnswer],
    path: str | Path,
    *,
    lowercase_label: bool = False,
    multi_answer_delimiter: str = ",",
) -> Path:
    """Write minimal ``question_id,answer`` rows to a UTF-8 CSV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question_id", "answer"])
        writer.writeheader()
        for ans in answers:
            writer.writerow(
                format_single_question_response(
                    ans,
                    lowercase_label=lowercase_label,
                    multi_answer_format="csv_string",
                    multi_answer_delimiter=multi_answer_delimiter,
                )
            )
    return out_path


class BTCIOAdapter:
    """Configurable adapter isolating BTC submission format changes (OQ-04, OQ-12)."""

    def __init__(
        self,
        *,
        lowercase_label: bool = False,
        multi_answer_format: MultiAnswerFormat = "csv_string",
        multi_answer_delimiter: str = ",",
    ) -> None:
        self.lowercase_label = lowercase_label
        self.multi_answer_format: MultiAnswerFormat = multi_answer_format
        self.multi_answer_delimiter = multi_answer_delimiter

    def load_questions_jsonl(self, path: str | Path) -> list[QuestionInput]:
        return load_questions_jsonl(path)

    def load_questions_csv(self, path: str | Path) -> list[QuestionInput]:
        return load_questions_csv(path)

    def write_submission_jsonl(
        self,
        answers: Sequence[FinalAnswer],
        path: str | Path,
    ) -> Path:
        return write_submission_jsonl(
            answers,
            path,
            lowercase_label=self.lowercase_label,
            multi_answer_format=self.multi_answer_format,
            multi_answer_delimiter=self.multi_answer_delimiter,
        )

    def write_submission_csv(
        self,
        answers: Sequence[FinalAnswer],
        path: str | Path,
    ) -> Path:
        return write_submission_csv(
            answers,
            path,
            lowercase_label=self.lowercase_label,
            multi_answer_delimiter=self.multi_answer_delimiter,
        )

    def parse_single_question_request(self, payload: dict[str, Any]) -> QuestionInput:
        return parse_single_question_request(payload)

    def format_single_question_response(self, answer: FinalAnswer) -> dict[str, Any]:
        return format_single_question_response(
            answer,
            lowercase_label=self.lowercase_label,
            multi_answer_format=self.multi_answer_format,
            multi_answer_delimiter=self.multi_answer_delimiter,
        )
