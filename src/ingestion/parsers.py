"""AGPL-free multi-format document parser and scanned-PDF detector.

Supports PDF text/scan detection (``pdfplumber`` MIT with ``pypdf`` BSD-3 fallback),
DOCX (``python-docx`` MIT), HTML (``beautifulsoup4`` MIT with Python stdlib
``html.parser`` fallback), and Markdown/TXT/LOG files. Strictly excludes any
AGPL-3.0 PDF library (CON-005).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from src.ingestion.table_serializer import (
    ExtractedTable,
    build_extracted_table,
    parse_markdown_tables,
)

SCAN_CHAR_THRESHOLD = 30
PAGE_SPLIT_RE = re.compile(r"(?m)^\[PAGE:\s*(\d+)\]\s*$")
NON_ALNUM_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ParsedPage:
    """Normalized page representation returned by all document parsers."""

    page_number: int
    text: str
    tables: tuple[ExtractedTable, ...] = ()
    is_scanned: bool = False
    char_count: int = 0
    parser_backend: str = ""


@dataclass(frozen=True)
class ParsedDocument:
    """Structured output of multi-format parsing prior to OCR/cleaning."""

    doc_id: str
    source_path: str
    source_format: str
    source_title: str
    pages: tuple[ParsedPage, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def scanned_page_numbers(self) -> tuple[int, ...]:
        """Return 1-indexed page numbers detected as scanned/image-only."""
        return tuple(page.page_number for page in self.pages if page.is_scanned)


def make_doc_id(path: Path, version: str = "1.0") -> str:
    """Create canonical ``DOC-{SLUG}-v{version}`` identifier per RAG_DESIGN.md §2.2."""
    slug = NON_ALNUM_SLUG_RE.sub("-", path.stem).strip("-").upper()
    slug = slug or "DOCUMENT"
    return f"DOC-{slug}-v{version}"


def count_meaningful_chars(text: str) -> int:
    """Count non-whitespace characters extracted from a page."""
    return len(WHITESPACE_RE.sub("", text))


def is_scanned_page(text: str, threshold: int = SCAN_CHAR_THRESHOLD) -> bool:
    """Detect scanned/image-only PDF pages when extracted text has < threshold chars."""
    return count_meaningful_chars(text) < threshold


def _parse_pdf_with_pdfplumber(
    path: Path,
    scan_char_threshold: int,
) -> list[ParsedPage]:
    import pdfplumber

    pages: list[ParsedPage] = []
    with pdfplumber.open(str(path)) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            raw_tables = page.extract_tables() or []
            extracted_tables: list[ExtractedTable] = []
            for raw_table in raw_tables:
                table = build_extracted_table(raw_table, page_number=idx)
                if table is not None:
                    extracted_tables.append(table)
            char_count = count_meaningful_chars(text)
            pages.append(
                ParsedPage(
                    page_number=idx,
                    text=text,
                    tables=tuple(extracted_tables),
                    is_scanned=char_count < scan_char_threshold and not extracted_tables,
                    char_count=char_count,
                    parser_backend="pdfplumber",
                )
            )
    return pages


def _parse_pdf_with_pypdf(
    path: Path,
    scan_char_threshold: int,
) -> list[ParsedPage]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[ParsedPage] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        char_count = count_meaningful_chars(text)
        pages.append(
            ParsedPage(
                page_number=idx,
                text=text,
                tables=(),
                is_scanned=char_count < scan_char_threshold,
                char_count=char_count,
                parser_backend="pypdf",
            )
        )
    return pages


def parse_pdf(
    path: Path,
    *,
    doc_id: str | None = None,
    scan_char_threshold: int = SCAN_CHAR_THRESHOLD,
) -> ParsedDocument:
    """Parse a PDF document using pdfplumber (MIT) or pypdf (BSD-3) with scan detection."""
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    try:
        pages = _parse_pdf_with_pdfplumber(path, scan_char_threshold)
        backend_used = "pdfplumber"
    except ImportError:
        pages = _parse_pdf_with_pypdf(path, scan_char_threshold)
        backend_used = "pypdf"

    return ParsedDocument(
        doc_id=doc_id or make_doc_id(path),
        source_path=str(path),
        source_format="pdf",
        source_title=path.stem,
        pages=tuple(pages),
        metadata={
            "parser_backend": backend_used,
            "page_count": len(pages),
            "scanned_pages_count": sum(1 for p in pages if p.is_scanned),
            "scan_char_threshold": scan_char_threshold,
        },
    )


def parse_docx(path: Path, *, doc_id: str | None = None) -> ParsedDocument:
    """Parse a DOCX document using python-docx (MIT), preserving H1-H4 headings and tables."""
    if not path.is_file():
        raise FileNotFoundError(f"DOCX file not found: {path}")

    from docx import Document

    document = Document(str(path))
    blocks: list[str] = []

    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if style_name.startswith("heading"):
            level_match = re.search(r"(\d)", style_name)
            level = min(4, max(1, int(level_match.group(1)))) if level_match else 1
            blocks.append(f"{'#' * level} {text}")
        else:
            blocks.append(text)

    extracted_tables: list[ExtractedTable] = []
    for table_obj in document.tables:
        raw_rows = [[cell.text.strip() for cell in row.cells] for row in table_obj.rows]
        table = build_extracted_table(raw_rows, page_number=1)
        if table is not None:
            extracted_tables.append(table)

    full_text = "\n\n".join(blocks)
    page = ParsedPage(
        page_number=1,
        text=full_text,
        tables=tuple(extracted_tables),
        is_scanned=False,
        char_count=count_meaningful_chars(full_text),
        parser_backend="python-docx",
    )
    return ParsedDocument(
        doc_id=doc_id or make_doc_id(path),
        source_path=str(path),
        source_format="docx",
        source_title=path.stem,
        pages=(page,),
        metadata={
            "parser_backend": "python-docx",
            "page_count": 1,
            "tables_count": len(extracted_tables),
        },
    )


class _StdlibHTMLDocumentParser(HTMLParser):
    """Zero-dependency HTML parser extracting headings, text blocks, and tables."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._heading_level: int | None = None
        self._in_block = False
        self._in_table = False
        self._in_cell = False
        self._current_text: list[str] = []
        self._current_cell: list[str] = []
        self._current_row: list[str] = []
        self._current_table: list[list[str]] = []
        self.blocks: list[str] = []
        self.tables: list[list[list[str]]] = []

    def _flush_block(self) -> None:
        text = WHITESPACE_RE.sub(" ", "".join(self._current_text)).strip()
        self._current_text = []
        if not text:
            return
        if self._heading_level is not None:
            self.blocks.append(f"{'#' * self._heading_level} {text}")
        else:
            self.blocks.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        lower = tag.lower()
        if lower in {"script", "style", "noscript"}:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        if lower in {"h1", "h2", "h3", "h4"}:
            self._flush_block()
            self._heading_level = int(lower[1])
            self._in_block = True
        elif lower in {"p", "li", "div", "section", "article", "pre"} and not self._in_table:
            self._flush_block()
            self._heading_level = None
            self._in_block = True
        elif lower == "table":
            self._flush_block()
            self._in_table = True
            self._current_table = []
        elif lower == "tr" and self._in_table:
            self._current_row = []
        elif lower in {"td", "th"} and self._in_table:
            self._in_cell = True
            self._current_cell = []

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in {"script", "style", "noscript"}:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return

        if lower in {"h1", "h2", "h3", "h4"}:
            self._flush_block()
            self._heading_level = None
            self._in_block = False
        elif lower in {"p", "li", "div", "section", "article", "pre"} and not self._in_table:
            self._flush_block()
            self._in_block = False
        elif lower in {"td", "th"} and self._in_cell:
            self._current_row.append(WHITESPACE_RE.sub(" ", "".join(self._current_cell)).strip())
            self._current_cell = []
            self._in_cell = False
        elif lower == "tr" and self._in_table:
            if any(self._current_row):
                self._current_table.append(self._current_row)
            self._current_row = []
        elif lower == "table" and self._in_table:
            if self._current_table:
                self.tables.append(self._current_table)
            self._current_table = []
            self._in_table = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_cell:
            self._current_cell.append(data)
        elif not self._in_table:
            self._current_text.append(data)

    def finalize(self) -> None:
        self._flush_block()


def _parse_html_with_bs4(raw_html: str) -> tuple[str, list[ExtractedTable], str]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    extracted_tables: list[ExtractedTable] = []
    for table_tag in soup.find_all("table"):
        raw_rows: list[list[str]] = []
        for tr in table_tag.find_all("tr"):
            cells = [cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"])]
            if any(cells):
                raw_rows.append(cells)
        table = build_extracted_table(raw_rows, page_number=1)
        if table is not None:
            extracted_tables.append(table)
        table_tag.decompose()

    blocks: list[str] = []
    for elem in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre"]):
        text = elem.get_text(" ", strip=True)
        if not text:
            continue
        if elem.name in {"h1", "h2", "h3", "h4"}:
            level = int(elem.name[1])
            blocks.append(f"{'#' * level} {text}")
        else:
            blocks.append(text)

    full_text = "\n\n".join(blocks) if blocks else soup.get_text("\n", strip=True)
    return full_text, extracted_tables, "beautifulsoup4"


def parse_html(path: Path, *, doc_id: str | None = None) -> ParsedDocument:
    """Parse an HTML document via beautifulsoup4 (MIT) or stdlib html.parser fallback."""
    if not path.is_file():
        raise FileNotFoundError(f"HTML file not found: {path}")

    raw_html = path.read_text(encoding="utf-8")
    try:
        full_text, extracted_tables, backend = _parse_html_with_bs4(raw_html)
    except ImportError:
        parser = _StdlibHTMLDocumentParser()
        parser.feed(raw_html)
        parser.finalize()
        extracted_tables = [
            table
            for raw_table in parser.tables
            if (table := build_extracted_table(raw_table, page_number=1)) is not None
        ]
        full_text = "\n\n".join(parser.blocks)
        backend = "stdlib-html.parser"

    page = ParsedPage(
        page_number=1,
        text=full_text,
        tables=tuple(extracted_tables),
        is_scanned=False,
        char_count=count_meaningful_chars(full_text),
        parser_backend=backend,
    )
    return ParsedDocument(
        doc_id=doc_id or make_doc_id(path),
        source_path=str(path),
        source_format="html",
        source_title=path.stem,
        pages=(page,),
        metadata={
            "parser_backend": backend,
            "page_count": 1,
            "tables_count": len(extracted_tables),
        },
    )


def parse_markdown_or_text(path: Path, *, doc_id: str | None = None) -> ParsedDocument:
    """Parse Markdown, plain text, or technical log files, preserving [PAGE: X] markers."""
    if not path.is_file():
        raise FileNotFoundError(f"Text/Markdown file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    matches = list(PAGE_SPLIT_RE.finditer(raw_text))
    pages: list[ParsedPage] = []

    if matches:
        for idx, match in enumerate(matches):
            page_num = int(match.group(1))
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
            body = raw_text[start:end].strip()
            pages.append(
                ParsedPage(
                    page_number=page_num,
                    text=body,
                    tables=tuple(parse_markdown_tables(body)),
                    is_scanned=False,
                    char_count=count_meaningful_chars(body),
                    parser_backend="text-utf8",
                )
            )
    else:
        body = raw_text.strip()
        pages.append(
            ParsedPage(
                page_number=1,
                text=body,
                tables=tuple(parse_markdown_tables(body)),
                is_scanned=False,
                char_count=count_meaningful_chars(body),
                parser_backend="text-utf8",
            )
        )

    fmt = "markdown" if path.suffix.lower() == ".md" else "text"
    return ParsedDocument(
        doc_id=doc_id or make_doc_id(path),
        source_path=str(path),
        source_format=fmt,
        source_title=path.stem,
        pages=tuple(pages),
        metadata={"parser_backend": "text-utf8", "page_count": len(pages)},
    )


def parse_document(
    path: Path,
    *,
    doc_id: str | None = None,
    scan_char_threshold: int = SCAN_CHAR_THRESHOLD,
) -> ParsedDocument:
    """Unified multi-format document parser dispatching by file extension."""
    resolved = Path(path)
    suffix = resolved.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(resolved, doc_id=doc_id, scan_char_threshold=scan_char_threshold)
    if suffix == ".docx":
        return parse_docx(resolved, doc_id=doc_id)
    if suffix in {".html", ".htm"}:
        return parse_html(resolved, doc_id=doc_id)
    if suffix in {".md", ".markdown", ".txt", ".log"}:
        return parse_markdown_or_text(resolved, doc_id=doc_id)
    raise ValueError(f"Unsupported document format {suffix!r} for file: {resolved}")
