"""Prevent scalar alignment on compound claims and diagnose inconsistent conclusions."""

from __future__ import annotations

import re
from collections.abc import Sequence
from unicodedata import normalize

from src.contracts.models import AnswerLabel, QuestionInput, QuestionType

# Multiple measured quantities or named fields are a tuple, not alternative votes.
_READING = re.compile(
    r"(?<![\w.])\d+(?:[.,]\d+)?\s*(?:bit(?:/s)?|byte|[kMG]?(?:bit/s|bps|Hz|B/s)|"
    r"[nµμum]?s|m?[VAW]|[kM]?Ω|k?m|%|trạm|bộ lặp)(?![\w/])",
    re.I,
)
_PAIR = re.compile(
    r"^[+−-]?\d+(?:[.,]\d+)?\s*(?:;|, |và|/)\s*[+−-]?\d+(?:[.,]\d+)?\s*"
    r"(?:bit|byte|ms|µs|s|%)?\.?$",
    re.I,
)


def compound_options(question: QuestionInput) -> bool:
    for option in question.options:
        text = option.text.strip()
        if len(_READING.findall(text)) > 1 or _PAIR.fullmatch(text):
            return True
        if len(re.findall(r"[:=]\s*[+−-]?\d+", text)) > 1:
            return True
    return False


def contradicted_labels(
    labels: Sequence[AnswerLabel],
    rationale: str,
) -> list[AnswerLabel]:
    """Signal a conflict for review, never infer a replacement from prose alone."""
    return [
        label
        for label in labels
        if re.search(
            rf"(?<!\w){label.value}\s*(?:là\s+|:\s*)?(?:sai|không đúng|không chọn|bị loại)\b",
            rationale,
            re.I,
        )
    ]


def manchester_result(question: QuestionInput) -> tuple[AnswerLabel, str] | None:
    """Only trust a complete explicit edge mapping and a single ordered input sequence."""
    text = " ".join(normalize("NFC", question.question_text).lower().split())
    if (
        question.question_type != QuestionType.SINGLE_CHOICE
        or "manchester" not in text
        or not re.search(r"giữa|tại tâm", text)
        or re.search(r"vi sai|differential|ngoại trừ|không|sai|đảo|đọc ngược|trái lại", text)
    ):
        return None
    mapping = re.findall(
        r"\bbit ([01]) (?:được biểu diễn bằng |ứng với |là |[:=] )?"
        r"(?:sườn (?:chuyển mức )?)?(?:từ )?(?:cao |thấp )?(xuống|lên)\b",
        text,
    )
    groups = re.findall(r"\[([^\[\]]{1,1024})\]", text)
    if len(groups) != 1 or len(mapping) != 2 or {d for d, _ in mapping} != {"1", "0"}:
        return None
    by_edge = {edge: digit for digit, edge in mapping}
    if len(by_edge) != 2:
        return None
    edges = [s.strip().removeprefix("sườn ") for s in groups[0].split(",")]
    if not 2 <= len(edges) <= 64 or any(edge not in by_edge for edge in edges):
        return None
    counts = re.findall(r"(\d+) chu kỳ", text)
    if counts and counts != [str(len(edges))]:
        return None
    bits = "".join(by_edge[edge] for edge in edges)
    if any(not re.fullmatch(rf"[01]{{{len(bits)}}}", o.text.strip()) for o in question.options):
        return None
    matches = [o.label for o in question.options if o.text.strip() == bits]
    if len(matches) != 1:
        return None
    return matches[0], (
        f"Theo quy ước của đề, sườn xuống là {by_edge['xuống']}, "
        f"sườn lên là {by_edge['lên']}. Đọc lần lượt ở tâm các chu kỳ được {bits}."
    )
