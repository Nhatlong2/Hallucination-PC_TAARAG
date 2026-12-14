"""Dual-format table serializer (Markdown Table + Row Serialization).

Implements ``docs/RAG_DESIGN.md §2.1``: every technical parameter table is
represented in parallel as:
  1. A structured GitHub-Flavored Markdown Table (readable by the LLM)
  2. Deterministic Row Serialization lines preserving every column header
     (boosting exact BM25 and dense retrieval recall when chunked in M2-T01).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

ROW_SERIALIZATION_HEADER = "**Row Serialization:**"
MD_SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")


@dataclass(frozen=True)
class ExtractedTable:
    """Structured representation of a technical table extracted from a document."""

    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    caption: str = ""
    page_number: int | None = None


def _clean_cell(value: object) -> str:
    text = "" if value is None else str(value)
    text = re.sub(r"\s+", " ", text).strip()
    return text.replace("|", r"\|")


def _clean_cell_plain(value: object) -> str:
    text = "" if value is None else str(value)
    return re.sub(r"\s+", " ", text).strip().replace(r"\|", "|")


def build_extracted_table(
    raw_rows: Sequence[Sequence[object]],
    *,
    caption: str = "",
    page_number: int | None = None,
) -> ExtractedTable | None:
    """Normalize a 2D list of raw table cells into an ``ExtractedTable``."""
    non_empty_rows = [
        [_clean_cell_plain(cell) for cell in row]
        for row in raw_rows
        if any(_clean_cell_plain(cell) for cell in row)
    ]
    if len(non_empty_rows) < 2:
        return None

    col_count = max(len(row) for row in non_empty_rows)
    padded = [row + [""] * (col_count - len(row)) for row in non_empty_rows]
    headers = tuple(
        cell if cell else f"Cột {idx + 1}" for idx, cell in enumerate(padded[0])
    )
    body_rows = tuple(tuple(row) for row in padded[1:])
    return ExtractedTable(
        headers=headers,
        rows=body_rows,
        caption=caption.strip(),
        page_number=page_number,
    )


def format_markdown_table(table: ExtractedTable) -> str:
    """Render an ``ExtractedTable`` as a clean GFM Markdown table."""
    col_count = len(table.headers)
    header_line = "| " + " | ".join(_clean_cell(h) for h in table.headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in range(col_count)) + " |"

    body_lines: list[str] = []
    for row in table.rows:
        padded = list(row[:col_count]) + [""] * max(0, col_count - len(row))
        body_lines.append("| " + " | ".join(_clean_cell(c) for c in padded) + " |")

    lines: list[str] = []
    if table.caption:
        lines.append(f"**{table.caption}**")
    lines.extend([header_line, sep_line, *body_lines])
    return "\n".join(lines)


def serialize_table_rows(table: ExtractedTable) -> str:
    """Render deterministic Row Serialization preserving all column names on every row."""
    serialized_lines: list[str] = []
    prefix = f"[{table.caption}] " if table.caption else ""
    col_count = len(table.headers)

    for row in table.rows:
        padded = list(row[:col_count]) + [""] * max(0, col_count - len(row))
        pairs = [
            f"{_clean_cell_plain(header)}: {_clean_cell_plain(cell)}"
            for header, cell in zip(table.headers, padded, strict=True)
            if _clean_cell_plain(cell)
        ]
        if pairs:
            serialized_lines.append(f"- {prefix}" + " | ".join(pairs))

    return "\n".join(serialized_lines)


def format_dual_table(table: ExtractedTable) -> str:
    """Render Markdown Table + Row Serialization together as an indivisible block."""
    md_table = format_markdown_table(table)
    row_lines = serialize_table_rows(table)
    if not row_lines:
        return md_table
    return f"{md_table}\n\n{ROW_SERIALIZATION_HEADER}\n{row_lines}"


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith(r"\|"):
        stripped = stripped[:-1]
    parts = re.split(r"(?<!\\)\|", stripped)
    return [_clean_cell_plain(part) for part in parts]


def _is_md_separator_row(line: str) -> bool:
    cells = _split_md_row(line)
    return bool(cells) and all(bool(MD_SEPARATOR_CELL_RE.match(cell)) for cell in cells)


def _find_markdown_table_spans(lines: Sequence[str]) -> list[tuple[int, int, ExtractedTable]]:
    """Locate (start_idx, end_idx_exclusive, ExtractedTable) spans in Markdown lines."""
    spans: list[tuple[int, int, ExtractedTable]] = []
    idx = 0
    total = len(lines)

    while idx + 1 < total:
        line = lines[idx].strip()
        next_line = lines[idx + 1].strip()
        if (
            line.startswith("|")
            and next_line.startswith("|")
            and _is_md_separator_row(next_line)
        ):
            headers = _split_md_row(line)
            body: list[list[str]] = []
            end_idx = idx + 2
            while end_idx < total and lines[end_idx].strip().startswith("|"):
                body.append(_split_md_row(lines[end_idx]))
                end_idx += 1
            if headers and body:
                table = build_extracted_table([headers, *body])
                if table is not None:
                    spans.append((idx, end_idx, table))
            idx = end_idx
        else:
            idx += 1
    return spans


def parse_markdown_tables(markdown_text: str) -> list[ExtractedTable]:
    """Extract all GFM Markdown tables present in a Markdown document."""
    lines = markdown_text.splitlines()
    return [table for _, _, table in _find_markdown_table_spans(lines)]


def enrich_markdown_with_row_serialization(markdown_text: str) -> str:
    """Append Row Serialization immediately after every Markdown table (idempotent)."""
    lines = markdown_text.splitlines()
    spans = _find_markdown_table_spans(lines)
    if not spans:
        return markdown_text

    output_lines: list[str] = []
    cursor = 0
    total = len(lines)

    for _start_idx, end_idx, table in spans:
        output_lines.extend(lines[cursor:end_idx])

        # Skip appending if Row Serialization already immediately follows this table
        lookahead = end_idx
        while lookahead < total and not lines[lookahead].strip():
            lookahead += 1
        already_serialized = (
            lookahead < total and lines[lookahead].strip() == ROW_SERIALIZATION_HEADER
        )

        if not already_serialized:
            serialized = serialize_table_rows(table)
            if serialized:
                output_lines.append("")
                output_lines.append(ROW_SERIALIZATION_HEADER)
                output_lines.extend(serialized.splitlines())
        cursor = end_idx

    output_lines.extend(lines[cursor:])
    return "\n".join(output_lines)
