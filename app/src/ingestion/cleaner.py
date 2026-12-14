"""Vietnamese technical text normalization and controlled OCR error cleaner.

Runs strictly during offline document ingestion (dev/build phase, 0 runtime neural
parameters). Preserves valid Vietnamese diacritics, industrial protocol identifiers,
error codes, page markers ``[PAGE: X]``, and engineering units (``Ω``, ``µs``,
``kbps``, ``Mbps``, ``dB``).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

PAGE_MARKER_RE = re.compile(r"^\[PAGE:\s*\d+\]$")
HEADING_RE = re.compile(r"^#{1,6}\s+")
LIST_ITEM_RE = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+|[a-zA-Z][.)]\s+)")
CAPTION_RE = re.compile(r"^(?:Hình|Hinh|Bảng|Bang|Figure|Table)\s+\d+", flags=re.IGNORECASE)
STANDALONE_PAGE_NUM_RE = re.compile(r"^(?:trang\s*)?\d{1,4}$", flags=re.IGNORECASE)
DIGITS_NORMALIZE_RE = re.compile(r"\d+")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
MULTI_SPACES_RE = re.compile(r"[ \t]{2,}")


@dataclass(frozen=True)
class OCRCorrectionRule:
    """Single audited regex replacement rule for industrial OCR artifacts."""

    rule_id: str
    pattern: re.Pattern[str]
    replacement: str
    description: str


TECHNICAL_OCR_RULES: tuple[OCRCorrectionRule, ...] = (
    OCRCorrectionRule(
        rule_id="OCR-ETH-10BASE-T",
        pattern=re.compile(r"\b[1lI][0O][8B]ASE[-–—]?T\b"),
        replacement="10BASE-T",
        description="Fix 10BASE-T OCR digit/letter confusions (e.g., 108ASE-T)",
    ),
    OCRCorrectionRule(
        rule_id="OCR-ETH-10BASE2",
        pattern=re.compile(r"\b[1lI][0O][8B]ASE[-–—]?2\b"),
        replacement="10BASE2",
        description="Fix 10BASE2 OCR confusions (e.g., 108ASE2)",
    ),
    OCRCorrectionRule(
        rule_id="OCR-ETH-10BASE5",
        pattern=re.compile(r"\b[1lI][0O][8B]ASE[-–—]?5\b"),
        replacement="10BASE5",
        description="Fix 10BASE5 OCR confusions (e.g., 108ASE5)",
    ),
    OCRCorrectionRule(
        rule_id="OCR-ETH-100BASE-TX",
        pattern=re.compile(r"\b[1lI][0O]{2}[8B]ASE[-–—]?TX\b"),
        replacement="100BASE-TX",
        description="Fix 100BASE-TX OCR confusions",
    ),
    OCRCorrectionRule(
        rule_id="OCR-RS-485",
        pattern=re.compile(r"\bR[5S][-–—\s]?485\b"),
        replacement="RS-485",
        description="Fix RS-485 OCR confusion (e.g., R5-485)",
    ),
    OCRCorrectionRule(
        rule_id="OCR-RS-232",
        pattern=re.compile(r"\bR[5S][-–—\s]?232\b"),
        replacement="RS-232",
        description="Fix RS-232 OCR confusion (e.g., R5-232)",
    ),
    OCRCorrectionRule(
        rule_id="OCR-RS-422",
        pattern=re.compile(r"\bR[5S][-–—\s]?422\b"),
        replacement="RS-422",
        description="Fix RS-422 OCR confusion (e.g., R5-422)",
    ),
    OCRCorrectionRule(
        rule_id="OCR-PROFIBUS",
        pattern=re.compile(r"\bPR[0O]F[1lI]BUS\b"),
        replacement="PROFIBUS",
        description="Fix PROFIBUS OCR confusion (e.g., PR0FIBUS)",
    ),
    OCRCorrectionRule(
        rule_id="OCR-PROFINET",
        pattern=re.compile(r"\bPR[0O]F[1lI]NET\b"),
        replacement="PROFINET",
        description="Fix PROFINET OCR confusion (e.g., PR0FINET)",
    ),
    OCRCorrectionRule(
        rule_id="OCR-MODBUS",
        pattern=re.compile(r"\bM0dbus\b"),
        replacement="Modbus",
        description="Fix Modbus OCR zero-for-O confusion",
    ),
    OCRCorrectionRule(
        rule_id="OCR-MODBUS-UPPER",
        pattern=re.compile(r"\bM0DBUS\b"),
        replacement="MODBUS",
        description="Fix MODBUS uppercase OCR zero-for-O confusion",
    ),
    OCRCorrectionRule(
        rule_id="OCR-HEX-PREFIX",
        pattern=re.compile(r"\bOx([0-9A-Fa-f]{2,8})\b"),
        replacement=r"0x\1",
        description="Fix hex prefix Ox.. -> 0x.. (e.g., Ox02 -> 0x02)",
    ),
    OCRCorrectionRule(
        rule_id="OCR-IEEE-802",
        pattern=re.compile(r"\b[1lI]EEE\s*802\b"),
        replacement="IEEE 802",
        description="Fix IEEE 802 OCR confusion (e.g., lEEE 802)",
    ),
    OCRCorrectionRule(
        rule_id="OCR-IEC-61158",
        pattern=re.compile(r"\b[1lI]EC\s*61158\b"),
        replacement="IEC 61158",
        description="Fix IEC 61158 OCR confusion",
    ),
    OCRCorrectionRule(
        rule_id="OCR-UNIT-MICROSECOND",
        pattern=re.compile(r"\u03bcs\b"),
        replacement="\u00b5s",
        description="Normalize Greek mu microsecond symbol to canonical µs",
    ),
    OCRCorrectionRule(
        rule_id="OCR-UNIT-OHM",
        pattern=re.compile(r"\u2126"),
        replacement="\u03a9",
        description="Normalize Ohm sign U+2126 to canonical Ω (U+03A9)",
    ),
)


def normalize_unicode_nfc(text: str) -> str:
    """Normalize text to Unicode NFC, clean control bytes, and unify line endings."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ")
    normalized = CONTROL_CHARS_RE.sub("", normalized)
    return normalized


def fix_technical_ocr_errors(
    text: str,
    rules: Sequence[OCRCorrectionRule] = TECHNICAL_OCR_RULES,
) -> tuple[str, list[dict[str, Any]]]:
    """Apply controlled industrial OCR corrections and return an audit trail of changes."""
    updated = text
    applied: list[dict[str, Any]] = []
    for rule in rules:
        matches = list(rule.pattern.finditer(updated))
        if not matches:
            continue
        new_text = rule.pattern.sub(rule.replacement, updated)
        if new_text != updated:
            sample_originals = sorted({m.group(0) for m in matches})[:5]
            applied.append(
                {
                    "rule_id": rule.rule_id,
                    "count": len(matches),
                    "samples": sample_originals,
                }
            )
            updated = new_text
    return updated, applied


def _is_structural_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if PAGE_MARKER_RE.match(stripped):
        return True
    if HEADING_RE.match(stripped):
        return True
    if stripped.startswith("|") or stripped.startswith("```") or stripped.startswith("$$"):
        return True
    if LIST_ITEM_RE.match(stripped):
        return True
    return bool(CAPTION_RE.match(stripped))


def repair_broken_line_wraps(text: str) -> str:
    """Merge lines split mid-sentence by scanned PDF columns while preserving structure."""
    lines = text.split("\n")
    merged: list[str] = []
    in_fence = False

    for raw_line in lines:
        stripped = raw_line.strip()
        if stripped.startswith("```") or stripped.startswith("$$"):
            in_fence = not in_fence
            merged.append(raw_line.rstrip())
            continue

        if in_fence or _is_structural_line(stripped):
            merged.append(stripped if stripped else "")
            continue

        if not merged or not merged[-1] or _is_structural_line(merged[-1]):
            merged.append(MULTI_SPACES_RE.sub(" ", stripped))
            continue

        prev = merged[-1]
        if prev.endswith((".", ":", "?", "!", ";")):
            merged.append(MULTI_SPACES_RE.sub(" ", stripped))
            continue

        # Rejoin broken hyphenation at line end only when followed by lowercase word fragment
        if prev.endswith("-") and stripped and stripped[0].islower():
            # Preserve known technical prefixes such as RS- / 10BASE- / PROFIBUS-
            if re.search(r"(?:RS|BASE|PROFIBUS|PROFINET|OPC|AS|CAN)-$", prev, flags=re.IGNORECASE):
                merged[-1] = prev + MULTI_SPACES_RE.sub(" ", stripped)
            else:
                merged[-1] = prev[:-1] + MULTI_SPACES_RE.sub(" ", stripped)
        else:
            merged[-1] = f"{prev} {MULTI_SPACES_RE.sub(' ', stripped)}"

    result = "\n".join(merged)
    return MULTI_BLANK_LINES_RE.sub("\n\n", result).strip()


def _header_footer_fingerprint(line: str) -> str:
    cleaned = MULTI_SPACES_RE.sub(" ", line.strip()).lower()
    return DIGITS_NORMALIZE_RE.sub("#", cleaned)


def remove_repeated_headers_footers(
    pages: Sequence[str],
    *,
    min_page_ratio: float = 0.4,
    min_pages: int = 3,
) -> tuple[list[str], list[str]]:
    """Strip headers/footers repeated across pages without removing real headings or tables."""
    if len(pages) < min_pages:
        return list(pages), []

    threshold = max(min_pages, math.ceil(len(pages) * min_page_ratio))
    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()
    page_lines_list: list[list[str]] = []

    for page in pages:
        lines = [line.rstrip() for line in page.split("\n")]
        page_lines_list.append(lines)
        non_empty = [
            (idx, line.strip())
            for idx, line in enumerate(lines)
            if line.strip() and not PAGE_MARKER_RE.match(line.strip())
        ]
        if not non_empty:
            continue
        first_text = non_empty[0][1]
        last_text = non_empty[-1][1]
        if not HEADING_RE.match(first_text) and not first_text.startswith("|"):
            top_counts[_header_footer_fingerprint(first_text)] += 1
        if (
            len(non_empty) > 1
            and not HEADING_RE.match(last_text)
            and not last_text.startswith("|")
        ):
            bottom_counts[_header_footer_fingerprint(last_text)] += 1

    repeated_tops = {fp for fp, cnt in top_counts.items() if cnt >= threshold}
    repeated_bottoms = {fp for fp, cnt in bottom_counts.items() if cnt >= threshold}
    removed_patterns = sorted(repeated_tops | repeated_bottoms)

    cleaned_pages: list[str] = []
    for lines in page_lines_list:
        non_empty_indices = [
            idx
            for idx, line in enumerate(lines)
            if line.strip() and not PAGE_MARKER_RE.match(line.strip())
        ]
        drop_indices: set[int] = set()
        if non_empty_indices:
            first_idx = non_empty_indices[0]
            first_text = lines[first_idx].strip()
            if (
                _header_footer_fingerprint(first_text) in repeated_tops
                or STANDALONE_PAGE_NUM_RE.match(first_text)
            ):
                drop_indices.add(first_idx)
        if len(non_empty_indices) > 1:
            last_idx = non_empty_indices[-1]
            last_text = lines[last_idx].strip()
            if (
                _header_footer_fingerprint(last_text) in repeated_bottoms
                or STANDALONE_PAGE_NUM_RE.match(last_text)
            ):
                drop_indices.add(last_idx)

        kept_lines = [line for idx, line in enumerate(lines) if idx not in drop_indices]
        cleaned_pages.append("\n".join(kept_lines).strip())

    return cleaned_pages, removed_patterns


def clean_page_text(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Clean a single page of text: NFC normalization, line repair, and technical OCR fixes."""
    nfc = normalize_unicode_nfc(text)
    repaired = repair_broken_line_wraps(nfc)
    fixed, applied = fix_technical_ocr_errors(repaired)
    return fixed, applied


def clean_document_pages(
    pages: Sequence[str],
    *,
    strip_headers_footers: bool = True,
) -> tuple[list[str], dict[str, Any]]:
    """Clean all pages of a document and return cleaned pages plus an audit summary."""
    nfc_pages = [normalize_unicode_nfc(page) for page in pages]
    if strip_headers_footers:
        stripped_pages, removed_patterns = remove_repeated_headers_footers(nfc_pages)
    else:
        stripped_pages, removed_patterns = nfc_pages, []

    cleaned_pages: list[str] = []
    rule_totals: Counter[str] = Counter()
    all_corrections: list[dict[str, Any]] = []

    for page_idx, page in enumerate(stripped_pages, start=1):
        repaired = repair_broken_line_wraps(page)
        fixed, applied = fix_technical_ocr_errors(repaired)
        cleaned_pages.append(fixed)
        for item in applied:
            rule_totals[str(item["rule_id"])] += int(item["count"])
            all_corrections.append({"page": page_idx, **item})

    stats = {
        "page_count": len(cleaned_pages),
        "removed_header_footer_patterns": removed_patterns,
        "total_ocr_corrections": sum(rule_totals.values()),
        "corrections_by_rule": dict(sorted(rule_totals.items())),
        "correction_events": all_corrections,
    }
    return cleaned_pages, stats
