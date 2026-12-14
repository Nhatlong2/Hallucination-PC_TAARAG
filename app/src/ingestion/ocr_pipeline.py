"""Offline dev-only OCR & document cleaning pipeline (P_OCR_runtime = 0).

Runs exclusively during Phase 1 (Offline Ingestion) on development infrastructure
to digitize the 271-page scanned textbook and supplementary documents into clean
Markdown files with preserved ``[PAGE: X]`` markers, dual-format tables, raw OCR
snapshots for manual QA (RSK-013), and ``ocr_quality_report.json``.

NEVER imported by competition runtime inference containers (CON-001, CON-005).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import shutil
import statistics
import subprocess
import tempfile
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from src.ingestion.cleaner import clean_document_pages
from src.ingestion.parsers import SCAN_CHAR_THRESHOLD, ParsedDocument, parse_document
from src.ingestion.table_serializer import (
    ExtractedTable,
    enrich_markdown_with_row_serialization,
    format_dual_table,
    format_markdown_table,
)

if TYPE_CHECKING:
    from PIL.Image import Image

_LOGGER = logging.getLogger(__name__)
DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.85
FORMULA_HINT_RE = re.compile(
    r"(?:\$\$|\\frac|\\sum|\b(?:t_bit|v_truyen|10\^\d|2\^n|log2|log10)\b|[=±×÷Ωµ])",
    flags=re.IGNORECASE,
)
TABLE_HINT_RE = re.compile(r"(?:^\|.+\|$|\bBảng\s+\d+|\bTable\s+\d+)", flags=re.MULTILINE)


@dataclass(frozen=True)
class OCRPageResult:
    """Output returned by an injected OCR backend for a single scanned page."""

    page_number: int
    text: str
    mean_confidence: float
    line_count: int
    backend: str


class OCRBackend(Protocol):
    """Dependency-injection interface for offline OCR engines (RapidOCR / Tesseract)."""

    backend_name: str

    def recognize_page(self, image_bytes: bytes, page_number: int) -> OCRPageResult:
        """Run OCR on raw PNG/JPEG page image bytes and return text + confidence."""


PageImageProvider = Callable[[Path, int], list[bytes]]


class RapidOCRBackend:
    """Lazy Apache-2.0 RapidOCR-ONNXRuntime adapter (dev/ingestion phase only)."""

    backend_name = "rapidocr-onnxruntime"

    def __init__(self) -> None:
        self._engine: Any = None

    def _get_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def recognize_page(self, image_bytes: bytes, page_number: int) -> OCRPageResult:
        from PIL import Image

        engine = self._get_engine()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        result, _ = engine(image)
        if not result:
            return OCRPageResult(
                page_number=page_number,
                text="",
                mean_confidence=0.0,
                line_count=0,
                backend=self.backend_name,
            )

        lines: list[str] = []
        confidences: list[float] = []
        for entry in result:
            text_line = str(entry[1]).strip()
            score = float(entry[2])
            if text_line:
                lines.append(text_line)
                confidences.append(score)

        mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return OCRPageResult(
            page_number=page_number,
            text="\n".join(lines),
            mean_confidence=round(mean_conf, 4),
            line_count=len(lines),
            backend=self.backend_name,
        )


@dataclass(frozen=True)
class _TSVWord:
    """Single word bounding box parsed from Tesseract TSV output."""

    block_num: int
    par_num: int
    line_num: int
    left: int
    top: int
    width: int
    height: int
    conf: float
    text: str

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def x_center(self) -> float:
        return self.left + (self.width / 2.0)

    @property
    def y_center(self) -> float:
        return self.top + (self.height / 2.0)


_TSV_REQUIRED_COLUMNS = (
    "level",
    "page_num",
    "block_num",
    "par_num",
    "line_num",
    "word_num",
    "left",
    "top",
    "width",
    "height",
    "conf",
    "text",
)


def _split_row_into_cells(
    row_words: list[_TSVWord],
    *,
    col_gap_px: float,
) -> list[tuple[int, str]]:
    """Group horizontally ordered words on one visual row into ``(x_start, cell_text)`` cells."""
    ordered = sorted(row_words, key=lambda w: (w.left, w.top))
    if not ordered:
        return []
    cells: list[tuple[int, list[str]]] = [(ordered[0].left, [ordered[0].text])]
    prev = ordered[0]
    for word in ordered[1:]:
        gap = word.left - prev.right
        if gap >= col_gap_px:
            cells.append((word.left, [word.text]))
        else:
            cells[-1][1].append(word.text)
        prev = word
    return [(x_start, " ".join(parts).strip()) for x_start, parts in cells]


def _render_tsv_table_block(
    rows_cells: list[list[tuple[int, str]]],
    *,
    col_merge_px: float,
) -> list[str]:
    """Align multi-column visual rows by x-start clusters and render a Markdown pipe table."""
    all_x = sorted(x for row in rows_cells for x, _ in row)
    if not all_x:
        return []

    clusters: list[list[int]] = [[all_x[0]]]
    for x_val in all_x[1:]:
        if x_val - (sum(clusters[-1]) / len(clusters[-1])) <= col_merge_px:
            clusters[-1].append(x_val)
        else:
            clusters.append([x_val])
    col_centers = [sum(c) / len(c) for c in clusters]
    if len(col_centers) < 2:
        return [" ".join(txt for _, txt in row) for row in rows_cells]

    grid_rows: list[list[str]] = []
    for row in rows_cells:
        grid = [""] * len(col_centers)
        for x_val, text in row:
            col_idx = min(range(len(col_centers)), key=lambda i: abs(col_centers[i] - x_val))
            clean_cell = text.replace("|", "\\|").strip()
            grid[col_idx] = f"{grid[col_idx]} {clean_cell}".strip() if grid[col_idx] else clean_cell
        if any(grid):
            grid_rows.append(grid)

    if len(grid_rows) < 2:
        return [" ".join(txt for _, txt in row) for row in rows_cells]

    header = grid_rows[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for data_row in grid_rows[1:]:
        lines.append("| " + " | ".join(data_row) + " |")
    return lines


def _read_tsv_words(tsv_text: str, page_number: int) -> list[_TSVWord]:
    raw_lines = tsv_text.splitlines()
    if not raw_lines:
        raise RuntimeError(f"Empty Tesseract TSV output on page {page_number} (missing header)")

    header_cols = [c.strip().lower() for c in raw_lines[0].split("\t")]
    if len(header_cols) < 12 or tuple(header_cols[:12]) != _TSV_REQUIRED_COLUMNS:
        raise RuntimeError(
            f"Malformed or non-TSV Tesseract output on page {page_number}: "
            f"header={raw_lines[0][:120]!r}"
        )

    words: list[_TSVWord] = []
    for line in raw_lines[1:]:
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        word_txt = cols[11].strip()
        if not word_txt:
            continue
        try:
            conf = float(cols[10])
            if conf < 0.0:
                continue
            words.append(
                _TSVWord(
                    block_num=int(cols[2]),
                    par_num=int(cols[3]),
                    line_num=int(cols[4]),
                    left=int(cols[6]),
                    top=int(cols[7]),
                    width=max(1, int(cols[8])),
                    height=max(1, int(cols[9])),
                    conf=conf / 100.0,
                    text=word_txt,
                )
            )
        except ValueError:
            continue
    return words


def parse_tesseract_tsv(
    tsv_text: str,
    page_number: int,
    *,
    backend_name: str = "tesseract-cli",
) -> OCRPageResult:
    """Parse Tesseract TSV into layout-preserving text and Markdown tables using coordinates."""
    words = _read_tsv_words(tsv_text, page_number)
    return _make_ocr_result(words, _render_tsv_words(words), page_number, backend_name)


def _make_ocr_result(
    words: list[_TSVWord], lines: list[str], page_number: int, backend_name: str
) -> OCRPageResult:
    return OCRPageResult(
        page_number=page_number,
        text="\n".join(lines),
        mean_confidence=round(sum(w.conf for w in words) / len(words), 4) if words else 0.0,
        line_count=sum(bool(line.strip()) for line in lines),
        backend=backend_name,
    )


def _render_tsv_words(words: list[_TSVWord]) -> list[str]:
    if not words:
        return []

    median_h = max(8.0, float(statistics.median(w.height for w in words)))
    char_widths = [w.width / max(1, len(w.text)) for w in words if len(w.text) >= 2]
    median_cw = max(4.0, float(statistics.median(char_widths))) if char_widths else median_h * 0.55

    # Group words onto visual horizontal baselines so multi-column tables split across
    # distinct Tesseract blocks stay aligned on the same row.
    y_sorted = sorted(words, key=lambda w: (w.y_center, w.left))
    visual_rows: list[list[_TSVWord]] = []
    row_y_centers: list[float] = []
    y_tol = max(6.0, median_h * 0.65)
    for word in y_sorted:
        if not visual_rows or abs(word.y_center - row_y_centers[-1]) > y_tol:
            visual_rows.append([word])
            row_y_centers.append(word.y_center)
        else:
            visual_rows[-1].append(word)
            row_y_centers[-1] = sum(w.y_center for w in visual_rows[-1]) / len(visual_rows[-1])

    col_gap_px = max(36.0, median_cw * 3.2, median_h * 1.6)
    col_merge_px = max(45.0, col_gap_px * 1.15)
    parsed_rows = [_split_row_into_cells(row, col_gap_px=col_gap_px) for row in visual_rows]
    row_tops = [min(w.top for w in row) for row in visual_rows]
    row_bottoms = [max(w.top + w.height for w in row) for row in visual_rows]

    out_lines: list[str] = []
    idx = 0
    n_rows = len(parsed_rows)
    while idx < n_rows:
        # Check for a contiguous run of >= 2 multi-column rows forming a table
        if len(parsed_rows[idx]) >= 2:
            run_end = idx + 1
            while run_end < n_rows and (
                len(parsed_rows[run_end]) >= 2
                and (row_tops[run_end] - row_bottoms[run_end - 1]) <= median_h * 3.5
            ):
                run_end += 1
            if run_end - idx >= 2:
                if out_lines and out_lines[-1] != "":
                    out_lines.append("")
                out_lines.extend(
                    _render_tsv_table_block(
                        parsed_rows[idx:run_end],
                        col_merge_px=col_merge_px,
                    )
                )
                out_lines.append("")
                idx = run_end
                continue

        # Standard prose / heading / bullet line
        if idx > 0 and out_lines and out_lines[-1] != "":
            v_gap = row_tops[idx] - row_bottoms[idx - 1]
            if v_gap > median_h * 1.35:
                out_lines.append("")
        line_text = " ".join(cell_txt for _, cell_txt in parsed_rows[idx]).strip()
        if line_text:
            out_lines.append(line_text)
        idx += 1

    # Collapse duplicate blank lines while keeping exact line breaks
    final_lines: list[str] = []
    for ln in out_lines:
        if ln == "" and (not final_lines or final_lines[-1] == ""):
            continue
        final_lines.append(ln)
    while final_lines and final_lines[-1] == "":
        final_lines.pop()

    return final_lines


_RULE_INK = re.compile(rb"\xff+")
_RULE_WORK_WIDTH = 700


@dataclass
class _HorizontalRule:
    top: int
    bottom: int
    left: int
    right: int

    @property
    def center(self) -> int:
        return (self.top + self.bottom) // 2


def _scan_horizontal(mask: Image) -> list[_HorizontalRule]:
    width, _height = mask.size
    image_bytes = mask.tobytes()
    minimum = int(width * 0.14)
    rules: list[_HorizontalRule] = []
    active: list[_HorizontalRule] = []
    for y, row_start in enumerate(range(0, len(image_bytes), width)):
        row_rules: list[_HorizontalRule] = []
        for match in _RULE_INK.finditer(image_bytes, row_start, row_start + width):
            start = match.start() - row_start
            stop = match.end() - row_start
            if stop - start < minimum:
                continue
            continuation = next(
                (
                    rule
                    for rule in active
                    if abs(start - rule.left) <= 14 and abs(stop - rule.right) <= 14
                ),
                None,
            )
            if continuation is None:
                row_rules.append(_HorizontalRule(y, y, start, stop))
            else:
                continuation.bottom = y
                continuation.left = min(start, continuation.left)
                continuation.right = max(stop, continuation.right)
                row_rules.append(continuation)
        rules.extend(rule for rule in active if rule not in row_rules)
        active = row_rules
    rules.extend(active)
    return sorted(
        (rule for rule in rules if 2 <= rule.bottom - rule.top <= 16),
        key=lambda rule: (rule.center, rule.left),
    )


def _vertical_positions(mask: Image, upper: _HorizontalRule, lower: _HorizontalRule) -> list[int]:
    from PIL import Image as PillowImage

    left = max(0, min(upper.left, lower.left) - 5)
    right = min(mask.width, max(upper.right, lower.right) + 5)
    fringe = 4
    top = upper.center + fringe
    bottom = lower.center - fringe
    strip = mask.crop((left, top, right, bottom)).transpose(PillowImage.Transpose.TRANSPOSE)
    pixel_bytes = strip.tobytes()
    length = strip.width
    # Ruled image strokes touch both horizontal edges, allowing a small slant or gap.
    columns = [
        x
        for x, offset in enumerate(range(0, len(pixel_bytes), length), start=left)
        if pixel_bytes.count(b"\xff", offset, offset + length) / length >= 0.83
    ]
    centers: list[int] = []
    for _key, group in groupby(enumerate(columns), lambda entry: entry[1] - entry[0]):
        band = list(map(itemgetter(1), group))
        if len(band) <= 14:
            centers.append(band[len(band) // 2])
    if left == 0 and centers and centers[0] > 12:
        centers.insert(0, 0)
    if len(centers) < 3:
        return []
    if abs(centers[0] - upper.left) > 14 or abs(centers[-1] - upper.right) > 14:
        return []
    return centers


def _find_ruled_grids(image: Image) -> list[tuple[list[int], list[int]]]:
    """Locate fully ruled tables and return x/y bounds in source coordinates."""
    from PIL import Image as PillowImage
    from PIL import ImageFilter

    width, height = image.size
    if width < 300 or height < 300 or height > width * 4:
        return []
    small_height = round(height * _RULE_WORK_WIDTH / width)
    grayscale = image.resize(
        (_RULE_WORK_WIDTH, small_height), PillowImage.Resampling.BILINEAR
    )
    mask = grayscale.point(lambda value: 255 if value < 137 else 0)
    lines = _scan_horizontal(mask.filter(ImageFilter.MaxFilter(5)))
    vertical_mask = mask.filter(ImageFilter.MaxFilter(3))
    square_pairs: list[tuple[list[int], list[int]]] = []
    for i, upper in enumerate(lines):
        for lower in lines[i + 1 :]:
            if lower.center - upper.center < 13:
                continue
            if abs(upper.left - lower.left) > 17 or abs(upper.right - lower.right) > 17:
                continue
            columns = _vertical_positions(vertical_mask, upper, lower)
            if columns:
                square_pairs.append((columns, [upper.center, lower.center]))
                break
    groups: list[list[tuple[list[int], list[int]]]] = []
    for columns, rows in square_pairs:
        for group in groups:
            last_columns, last_rows = group[-1]
            same_edges = (
                abs(columns[0] - last_columns[0]) <= 8
                and abs(columns[-1] - last_columns[-1]) <= 8
            )
            if same_edges and abs(last_rows[-1] - rows[0]) <= 3:
                group.append((columns, rows))
                break
        else:
            groups.append([(columns, rows)])

    grids: list[tuple[list[int], list[int]]] = []
    for group in groups:
        if len(group) < 2:
            continue
        positions = sorted((x, i) for i, (xs, _) in enumerate(group) for x in xs)
        bands: list[list[tuple[int, int]]] = []
        for x, i in positions:
            if not bands or x - bands[-1][0][0] > 7:
                bands.append([])
            bands[-1].append((x, i))
        columns = [
            band[len(band) // 2][0]
            for band in bands
            if len({i for _, i in band}) >= len(group) * 0.75
        ]
        if len(columns) < 3:
            continue
        rows = [group[0][1][0], *(ys[-1] for _, ys in group)]
        grids.append((
            [round(x * width / _RULE_WORK_WIDTH) for x in columns],
            [round(y * height / small_height) for y in rows],
        ))
    # Interleaved grids on the same scan line lack an unambiguous reading order.
    return [
        (xs, ys)
        for i, (xs, ys) in enumerate(grids)
        if not any(
            i != j and ys[0] < other[-1] and other[0] < ys[-1]
            for j, (_, other) in enumerate(grids)
        )
    ]


def _read_ruled_cells(
    words: list[_TSVWord], x_rules: list[int], y_rules: list[int]
) -> list[list[str]]:
    """Reconstruct cells from physical row and column boundaries in crop coordinates."""
    cell_lines: dict[tuple[int, int], dict[tuple[int, int, int], list[_TSVWord]]] = {}
    for word in words:
        column = bisect_right(x_rules, word.x_center) - 1
        row = bisect_right(y_rules, word.y_center) - 1
        if 0 <= column < len(x_rules) - 1 and 0 <= row < len(y_rules) - 1:
            lines = cell_lines.setdefault((row, column), {})
            line_id = (word.block_num, word.par_num, word.line_num)
            lines.setdefault(line_id, []).append(word)

    cells = [[""] * (len(x_rules) - 1) for _ in range(len(y_rules) - 1)]
    for (row, column), lines in cell_lines.items():
        line_groups = sorted(
            lines.values(),
            key=lambda group: (min(w.top for w in group), min(w.left for w in group)),
        )
        cells[row][column] = " ".join(
            w.text for group in line_groups for w in sorted(group, key=lambda w: w.left)
        )
    return cells


def _render_page_with_ruled_tables(
    words: list[_TSVWord],
    tables: list[tuple[tuple[int, int, int, int], list[str]]],
) -> list[str]:
    """Replace the OCR tokens covered by each recovered grid, retaining surrounding text."""
    remaining = list(words)
    blocks: list[list[str]] = []
    for (left, top, right, bottom), table_lines in sorted(tables, key=lambda t: t[0][1]):
        before = [w for w in remaining if w.y_center < top]
        remaining = [
            w
            for w in remaining
            if w.y_center >= top
            and not (left <= w.x_center <= right and w.y_center <= bottom)
        ]
        blocks.extend([_render_tsv_words(before), table_lines])
    blocks.append(_render_tsv_words(remaining))
    return "\n\n".join("\n".join(block) for block in blocks if block).splitlines()


def crop_scanned_book_page(image_bytes: bytes) -> bytes:
    """Auto-crop black scanner borders and opposite-page book-spine bleed on scanned pages.

    Safe no-op on synthetic/small test images or if Pillow is unavailable.
    """
    try:
        from PIL import Image
    except ImportError:
        return image_bytes

    try:
        img = Image.open(io.BytesIO(image_bytes))
        w, h = img.size
        if w < 600 or h < 800:
            return image_bytes

        gray = img.convert("L")
        sw, sh = 400, 600
        small = gray.resize((sw, sh), Image.Resampling.BILINEAR)
        px = small.load()
        if px is None:
            return image_bytes

        # 1. Trim top black scanner lid
        y0 = 0
        x_mid_lo, x_mid_hi = int(sw * 0.28), int(sw * 0.90)
        mid_span = max(1, x_mid_hi - x_mid_lo)
        while y0 < int(sh * 0.30):
            dark_frac = sum(1 for x in range(x_mid_lo, x_mid_hi) if px[x, y0] < 160) / mid_span
            if dark_frac > 0.35:
                y0 += 1
            else:
                break
        y0 = min(sh - 10, y0 + 3)

        # 2. Detect vertical book spine / left black border in x=[0..31%] across upper content band
        band_y0 = y0 + int(sh * 0.04)
        band_y1 = min(sh, y0 + int(sh * 0.55))
        band_h = max(1, band_y1 - band_y0)

        gutter_x = 0
        for x in range(int(sw * 0.31)):
            dark_frac = sum(1 for y in range(band_y0, band_y1) if px[x, y] < 160) / band_h
            if dark_frac > 0.25:
                gutter_x = x

        # 3. Trim only extreme right black scanner edge (x >= 95%) without ever clipping text
        right_x = sw
        for x in range(sw - 1, int(sw * 0.95), -1):
            dark_frac = sum(1 for y in range(band_y0, band_y1) if px[x, y] < 160) / band_h
            if dark_frac > 0.20:
                right_x = x

        # 4. Trim empty bottom margin / scanner border
        y1 = sh - 1
        inner_x0 = min(right_x - 4, gutter_x + 4)
        inner_x1 = max(inner_x0 + 1, right_x - 4)
        inner_w = max(1, inner_x1 - inner_x0)
        while y1 > y0 + int(sh * 0.25):
            dark_frac = sum(1 for x in range(inner_x0, inner_x1) if px[x, y1] < 180) / inner_w
            if dark_frac < 0.002 or dark_frac > 0.50:
                y1 -= 1
            else:
                break
        y1 = min(sh, y1 + 12)

        left = min(w - 100, int((gutter_x + 3) * w / sw))
        right = max(left + 100, int(right_x * w / sw))
        top = max(0, int(y0 * h / sh))
        bottom = min(h, int(y1 * h / sh))

        if (right - left) < int(w * 0.45) or (bottom - top) < int(h * 0.30):
            return image_bytes

        cropped = img.crop((left, top, right, bottom))
        buf = io.BytesIO()
        cropped.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:  # noqa: BLE001
        return image_bytes


class TesseractCLIBackend:
    """Apache-2.0 Tesseract CLI adapter using subprocess without shell=True."""

    backend_name = "tesseract-cli"

    def __init__(
        self,
        lang: str = "vie+eng",
        binary: str = "tesseract",
        *,
        psm: int = 6,
        oem: int = 1,
        auto_crop_book_margins: bool = True,
    ) -> None:
        self.lang = lang
        self.binary = binary
        self.psm = psm
        self.oem = oem
        self.auto_crop_book_margins = auto_crop_book_margins

    def recognize_page(self, image_bytes: bytes, page_number: int) -> OCRPageResult:
        prepared_bytes = (
            crop_scanned_book_page(image_bytes) if self.auto_crop_book_margins else image_bytes
        )
        tsv_text = self._recognize_tsv(prepared_bytes, page_number, psm=self.psm)
        words = _read_tsv_words(tsv_text, page_number)
        if not words:
            return _make_ocr_result(words, [], page_number, self.backend_name)

        tables = self._recover_ruled_tables(prepared_bytes, page_number)
        lines = (
            _render_page_with_ruled_tables(words, tables) if tables else _render_tsv_words(words)
        )
        return _make_ocr_result(words, lines, page_number, self.backend_name)

    def _recognize_tsv(self, image_bytes: bytes, page_number: int, *, psm: int) -> str:
        env = dict(os.environ)
        env.setdefault("OMP_THREAD_LIMIT", "1")
        proc = subprocess.run(
            [
                self.binary,
                "stdin",
                "stdout",
                "--oem",
                str(self.oem),
                "--psm",
                str(psm),
                "-l",
                self.lang,
                "tsv",
            ],
            input=image_bytes,
            capture_output=True,
            check=False,
            env=env,
        )
        if proc.returncode != 0:
            err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Tesseract failed on page {page_number}: {err_msg}")

        return proc.stdout.decode("utf-8", errors="replace")

    def _recover_ruled_tables(
        self, image_bytes: bytes, page_number: int
    ) -> list[tuple[tuple[int, int, int, int], list[str]]]:
        try:
            from PIL import Image
        except ImportError:
            return []

        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                gray = image.convert("L")
        except OSError:
            return []
        tables: list[tuple[tuple[int, int, int, int], list[str]]] = []
        for xs, ys in _find_ruled_grids(gray):
            bounds = (xs[0], ys[0], xs[-1], ys[-1])
            grid_image = _erase_table_rules(gray, xs, ys)
            try:
                grid_tsv = self._recognize_tsv(grid_image, page_number, psm=11)
                grid_words = _read_tsv_words(grid_tsv, page_number)
            except RuntimeError:
                _LOGGER.warning(
                    "ruled_table_ocr_failed",
                    extra={"ocr_page_number": page_number, "ocr_grid_bounds": bounds},
                )
                continue
            cells = _read_ruled_cells(
                grid_words, [x - xs[0] for x in xs], [y - ys[0] for y in ys]
            )
            if sum(sum(bool(cell) for cell in row) >= 2 for row in cells) < 2:
                continue
            headers = tuple(cell or f"Cột {i}" for i, cell in enumerate(cells[0], start=1))
            table = ExtractedTable(headers, tuple(tuple(row) for row in cells[1:]))
            tables.append((bounds, format_markdown_table(table).splitlines()))
        return tables


def _erase_table_rules(image: Image, xs: list[int], ys: list[int]) -> bytes:
    from PIL import ImageDraw

    left, top, right, bottom = xs[0], ys[0], xs[-1], ys[-1]
    region = image.crop((left, top, right, bottom))
    draw = ImageDraw.Draw(region)
    # Erase thin ruling bands before recognition; their centers still define the cells.
    radius = max(1, round(image.width / 400))
    for x in xs:
        draw.rectangle((x - left - radius, 0, x - left + radius, region.height), fill=255)
    for y in ys:
        draw.rectangle((0, y - top - radius, region.width, y - top + radius), fill=255)
    output = io.BytesIO()
    region.save(output, format="PNG")
    return output.getvalue()


def extract_pdf_page_images_pypdf(pdf_path: Path, page_number: int) -> list[bytes]:
    """Extract embedded scanned page images from a PDF page via pypdf (BSD-3)."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    if page_number < 1 or page_number > len(reader.pages):
        raise ValueError(f"Page number {page_number} out of bounds for {pdf_path}")
    page = reader.pages[page_number - 1]
    return [bytes(image_file.data) for image_file in page.images]


def render_pdf_page_poppler(
    pdf_path: Path,
    page_number: int,
    *,
    dpi: int = 300,
    binary: str = "pdftoppm",
) -> list[bytes]:
    """Rasterize a single PDF page to PNG bytes via Poppler ``pdftoppm`` (handles JBIG2)."""
    if shutil.which(binary) is None:
        raise RuntimeError(
            f"Poppler binary {binary!r} not found in PATH; install poppler-utils for JBIG2 PDFs."
        )
    with tempfile.TemporaryDirectory(prefix="pc_taarag_pdf_") as tmp_dir:
        out_prefix = Path(tmp_dir) / f"page_{page_number:04d}"
        proc = subprocess.run(
            [
                binary,
                "-png",
                "-r",
                str(dpi),
                "-f",
                str(page_number),
                "-l",
                str(page_number),
                "-singlefile",
                str(pdf_path),
                str(out_prefix),
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"Poppler pdftoppm failed on page {page_number} of {pdf_path}: {err}"
            )
        png_path = out_prefix.with_suffix(".png")
        if not png_path.is_file():
            raise RuntimeError(
                f"Poppler pdftoppm produced no PNG output for page {page_number} of {pdf_path}"
            )
        return [png_path.read_bytes()]


def extract_pdf_page_images_with_fallback(
    pdf_path: Path,
    page_number: int,
    *,
    dpi: int = 300,
    prefer_poppler: bool = False,
) -> list[bytes]:
    """Extract PDF page image(s) with automatic Poppler fallback for JBIG2-encoded scans."""
    if prefer_poppler and shutil.which("pdftoppm") is not None:
        return render_pdf_page_poppler(pdf_path, page_number, dpi=dpi)

    try:
        images = extract_pdf_page_images_pypdf(pdf_path, page_number)
        if images:
            return images
    except Exception:  # noqa: BLE001
        if shutil.which("pdftoppm") is None:
            raise

    if shutil.which("pdftoppm") is not None:
        return render_pdf_page_poppler(pdf_path, page_number, dpi=dpi)
    return []


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class IngestionArtifacts:
    """Paths and summary metrics emitted by ``run_ingestion_pipeline``."""

    doc_id: str
    clean_markdown_path: Path
    raw_ocr_snapshot_path: Path | None
    quality_report_path: Path
    manifest_path: Path
    quality_report: dict[str, Any]


def _render_page_markdown(
    page_number: int,
    cleaned_text: str,
    extracted_tables: tuple[Any, ...],
    source_format: str,
) -> str:
    """Format a single cleaned page with canonical ``[PAGE: X]`` tag and dual tables."""
    body = enrich_markdown_with_row_serialization(cleaned_text)
    parts: list[str] = [f"[PAGE: {page_number}]"]
    if body:
        parts.append(body)

    # For non-markdown sources (PDF/DOCX/HTML), append dual-serialized extracted tables
    if extracted_tables and source_format != "markdown":
        for table in extracted_tables:
            parts.append(format_dual_table(table))

    return "\n\n".join(parts)


def run_ingestion_pipeline(
    input_path: Path,
    output_dir: Path,
    *,
    doc_id: str | None = None,
    ocr_backend: OCRBackend | None = None,
    page_image_provider: PageImageProvider | None = None,
    scan_char_threshold: int = SCAN_CHAR_THRESHOLD,
    low_confidence_threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD,
    strip_headers_footers: bool = True,
) -> IngestionArtifacts:
    """Execute full offline ingestion: parse -> optional OCR -> clean -> serialize -> QA report."""
    source_path = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parsed: ParsedDocument = parse_document(
        source_path,
        doc_id=doc_id,
        scan_char_threshold=scan_char_threshold,
    )

    image_provider = page_image_provider or extract_pdf_page_images_with_fallback
    raw_page_texts: list[str] = []
    per_page_qa: list[dict[str, Any]] = []
    ocr_ran_any = False
    empty_ocr_pages: list[int] = []

    for page in parsed.pages:
        if page.is_scanned:
            if ocr_backend is None:
                raise RuntimeError(
                    f"Page {page.page_number} of {source_path} is scanned "
                    f"(chars={page.char_count} < {scan_char_threshold}) "
                    "but no OCRBackend was supplied."
                )
            images = image_provider(source_path, page.page_number)
            if not images:
                ocr_res = OCRPageResult(
                    page_number=page.page_number,
                    text="",
                    mean_confidence=0.0,
                    line_count=0,
                    backend=ocr_backend.backend_name,
                )
            else:
                chunk_texts: list[str] = []
                chunk_confs: list[float] = []
                total_lines = 0
                for img_bytes in images:
                    part = ocr_backend.recognize_page(img_bytes, page.page_number)
                    if part.text:
                        chunk_texts.append(part.text)
                    chunk_confs.append(part.mean_confidence)
                    total_lines += part.line_count
                avg_conf = sum(chunk_confs) / len(chunk_confs) if chunk_confs else 0.0
                ocr_res = OCRPageResult(
                    page_number=page.page_number,
                    text="\n\n".join(chunk_texts),
                    mean_confidence=round(avg_conf, 4),
                    line_count=total_lines,
                    backend=ocr_backend.backend_name,
                )
            ocr_ran_any = True
            is_empty_ocr = (ocr_res.line_count == 0) or (not ocr_res.text.strip())
            if is_empty_ocr:
                empty_ocr_pages.append(page.page_number)
            raw_page_texts.append(ocr_res.text)
            per_page_qa.append(
                {
                    "page_number": page.page_number,
                    "mode": "ocr",
                    "backend": ocr_res.backend,
                    "mean_confidence": ocr_res.mean_confidence,
                    "line_count": ocr_res.line_count,
                    "empty_ocr": is_empty_ocr,
                    "low_confidence": (
                        is_empty_ocr or ocr_res.mean_confidence < low_confidence_threshold
                    ),
                }
            )
        else:
            raw_page_texts.append(page.text)
            per_page_qa.append(
                {
                    "page_number": page.page_number,
                    "mode": "text",
                    "backend": page.parser_backend,
                    "mean_confidence": 1.0,
                    "line_count": len([ln for ln in page.text.splitlines() if ln.strip()]),
                    "low_confidence": False,
                }
            )

    raw_ocr_snapshot_path: Path | None = None
    if ocr_ran_any:
        raw_snapshot_blocks = [
            f"[PAGE: {page.page_number}]\n\n{raw_txt}"
            for page, raw_txt in zip(parsed.pages, raw_page_texts, strict=True)
        ]
        raw_ocr_snapshot_path = out_dir / f"{parsed.doc_id}.raw_ocr.md"
        raw_ocr_snapshot_path.write_text(
            "\n\n".join(raw_snapshot_blocks).strip() + "\n",
            encoding="utf-8",
        )

    cleaned_pages, cleaning_stats = clean_document_pages(
        raw_page_texts,
        strip_headers_footers=strip_headers_footers,
    )

    rendered_pages: list[str] = []
    manual_review_pages: list[int] = []
    ocr_confidences: list[float] = []

    for page, cleaned_txt, qa_entry in zip(
        parsed.pages,
        cleaned_pages,
        per_page_qa,
        strict=True,
    ):
        page_md = _render_page_markdown(
            page.page_number,
            cleaned_txt,
            page.tables,
            parsed.source_format,
        )
        rendered_pages.append(page_md)

        has_table = bool(page.tables) or bool(TABLE_HINT_RE.search(page_md))
        has_formula = bool(FORMULA_HINT_RE.search(page_md))
        needs_review = bool(qa_entry["low_confidence"]) or (
            qa_entry["mode"] == "ocr" and (has_table or has_formula)
        )
        qa_entry["has_table"] = has_table
        qa_entry["has_formula"] = has_formula
        qa_entry["needs_manual_review"] = needs_review
        if qa_entry["mode"] == "ocr":
            ocr_confidences.append(float(qa_entry["mean_confidence"]))
        if needs_review:
            manual_review_pages.append(page.page_number)

    clean_md_path = out_dir / f"{parsed.doc_id}.md"
    clean_md_path.write_text("\n\n".join(rendered_pages).strip() + "\n", encoding="utf-8")

    quality_report = {
        "doc_id": parsed.doc_id,
        "source_path": str(source_path),
        "source_format": parsed.source_format,
        "source_sha256": _sha256_file(source_path),
        "clean_markdown_path": str(clean_md_path),
        "clean_sha256": _sha256_file(clean_md_path),
        "p_ocr_runtime": 0,
        "total_pages": len(parsed.pages),
        "scanned_pages_count": len(parsed.scanned_page_numbers),
        "scanned_page_numbers": list(parsed.scanned_page_numbers),
        "mean_ocr_confidence": (
            round(sum(ocr_confidences) / len(ocr_confidences), 4)
            if ocr_confidences
            else None
        ),
        "low_confidence_threshold": low_confidence_threshold,
        "empty_ocr_pages": sorted(empty_ocr_pages),
        "manual_review_pages": sorted(manual_review_pages),
        "cleaning_stats": cleaning_stats,
        "pages": per_page_qa,
    }
    quality_report_path = out_dir / f"{parsed.doc_id}.ocr_quality_report.json"
    quality_report_path.write_text(
        json.dumps(quality_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    manifest_path = out_dir / "corpus_manifest.json"
    manifest_data: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"p_ocr_runtime": 0, "documents": {}}
    )
    manifest_data["documents"][parsed.doc_id] = {
        "doc_id": parsed.doc_id,
        "source_format": parsed.source_format,
        "source_sha256": quality_report["source_sha256"],
        "clean_markdown_file": clean_md_path.name,
        "clean_sha256": quality_report["clean_sha256"],
        "quality_report_file": quality_report_path.name,
        "total_pages": quality_report["total_pages"],
        "scanned_pages_count": quality_report["scanned_pages_count"],
    }
    manifest_path.write_text(
        json.dumps(manifest_data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return IngestionArtifacts(
        doc_id=parsed.doc_id,
        clean_markdown_path=clean_md_path,
        raw_ocr_snapshot_path=raw_ocr_snapshot_path,
        quality_report_path=quality_report_path,
        manifest_path=manifest_path,
        quality_report=quality_report,
    )
