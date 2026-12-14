"""Deterministic technical metadata extractor for industrial RAG chunks.

Implements ``docs/RAG_DESIGN.md §2.2`` metadata schema extraction with zero
neural parameters and ReDoS-safe compiled regular expressions. Extracts:
- Industrial & networking protocols (``10BASE-T``, ``PROFIBUS-DP``, ``Modbus RTU``,
  ``RS-485``, ``IEEE 802.3``, ``IEC 61158``, ``CAN``, ``OPC-UA``, etc.)
- Structured error/exception codes (hex ``0x..``, ``ERR-*``, Cisco ``%...``)
- Domain taxonomy tags, table/formula presence flags, content type, and page spans.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.ingestion.table_serializer import (
    ROW_SERIALIZATION_HEADER,
    parse_markdown_tables,
)

# ---------------------------------------------------------------------------
# Compiled ReDoS-safe extraction patterns
# ---------------------------------------------------------------------------

PAGE_MARKER_INLINE_RE = re.compile(r"\[(?:PAGE|Trang):\s*(\d+)\]", flags=re.IGNORECASE)
PAGE_BRACKET_RE = re.compile(r"\[(?:PAGE|Trang)\s+(\d+)\]", flags=re.IGNORECASE)

# Error code patterns
HEX_CODE_RE = re.compile(r"\b0[xX][0-9A-Fa-f]{2,8}\b")
ERR_PREFIX_RE = re.compile(r"\bERR[-_][A-Z0-9][A-Z0-9_]{0,40}\b", flags=re.IGNORECASE)
CISCO_SYSLOG_RE = re.compile(
    r"(?<![A-Za-z0-9_])%[A-Z][A-Z0-9_-]{2,48}(?:-[0-7]-[A-Z0-9_]{1,40})?\b"
)
FAULT_CODE_RE = re.compile(r"\b(?:FAULT|ALM|ALARM)[-_][A-Z0-9]{2,16}\b", flags=re.IGNORECASE)

# Dynamic standard patterns
IEEE_STD_RE = re.compile(r"\bIEEE\s*(\d{3,4}(?:\.\d+[a-zA-Z]?)?)\b", flags=re.IGNORECASE)
IEC_STD_RE = re.compile(r"\bIEC\s*(\d{4,5}(?:-\d+)*)\b", flags=re.IGNORECASE)
ISO_STD_RE = re.compile(r"\bISO(?:/IEC)?\s*(\d{4,5}(?:-\d+)*)\b", flags=re.IGNORECASE)

PROFIBUS_COMPOUND_RE = re.compile(
    r"\bPROFIBUS[-\s]?((?:DP|PA|FMS)(?:/(?:DP|PA|FMS))*)\b",
    flags=re.IGNORECASE,
)
MODBUS_COMPOUND_RE = re.compile(
    r"\bModbus[-\s/]+((?:RTU|ASCII|TCP(?:/IP)?)(?:/(?:RTU|ASCII|TCP(?:/IP)?))*)\b",
    flags=re.IGNORECASE,
)

# Explicit protocol patterns -> canonical name(s)
_STATIC_PROTOCOL_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b10BASE[-–—]?T\b", flags=re.IGNORECASE), ("10BASE-T",)),
    (re.compile(r"\b10BASE[-–—]?2\b", flags=re.IGNORECASE), ("10BASE2",)),
    (re.compile(r"\b10BASE[-–—]?5\b", flags=re.IGNORECASE), ("10BASE5",)),
    (re.compile(r"\b100BASE[-–—]?TX\b", flags=re.IGNORECASE), ("100BASE-TX",)),
    (re.compile(r"\b100BASE[-–—]?FX\b", flags=re.IGNORECASE), ("100BASE-FX",)),
    (re.compile(r"\b1000BASE[-–—]?T\b", flags=re.IGNORECASE), ("1000BASE-T",)),
    (re.compile(r"\bPROFIBUS\b", flags=re.IGNORECASE), ("PROFIBUS",)),
    (re.compile(r"\bPROFINET\b", flags=re.IGNORECASE), ("PROFINET",)),
    (re.compile(r"\bModbus\b", flags=re.IGNORECASE), ("Modbus",)),
    (re.compile(r"\bCAN\s*2\.0A\b", flags=re.IGNORECASE), ("CAN", "CAN 2.0A")),
    (re.compile(r"\bCAN\s*2\.0B\b", flags=re.IGNORECASE), ("CAN", "CAN 2.0B")),
    (re.compile(r"\bCAN\s*2\.0A/B\b", flags=re.IGNORECASE), ("CAN", "CAN 2.0A", "CAN 2.0B")),
    (re.compile(r"\bCANopen\b", flags=re.IGNORECASE), ("CAN", "CANopen")),
    # Case-sensitive uppercase CAN to avoid matching English modal verb "can"
    (re.compile(r"\bCAN(?:[- ]?(?:bus|H|L))?\b"), ("CAN",)),
    (re.compile(r"\bAS[-–—]?i\b|\bAS[-–—]?Interface\b", flags=re.IGNORECASE), ("AS-i",)),
    (
        re.compile(r"\bFoundation\s+Fieldbus\b|\bFF\s+H1\b|\bFF\s+HSE\b", flags=re.IGNORECASE),
        ("Foundation Fieldbus",),
    ),
    (
        re.compile(r"\b(?:RS|EIA|TIA)[-–—\s]?485\b|\bEIA/TIA[-–—]?485\b", flags=re.IGNORECASE),
        ("RS-485",),
    ),
    (
        re.compile(r"\b(?:RS|EIA|TIA)[-–—\s]?232\b|\bEIA/TIA[-–—]?232\b", flags=re.IGNORECASE),
        ("RS-232",),
    ),
    (
        re.compile(r"\b(?:RS|EIA|TIA)[-–—\s]?422\b|\bEIA/TIA[-–—]?422\b", flags=re.IGNORECASE),
        ("RS-422",),
    ),
    (re.compile(r"\bOPC[-\s]?UA\b", flags=re.IGNORECASE), ("OPC-UA",)),
    (re.compile(r"\bOPC[-\s]?DA\b", flags=re.IGNORECASE), ("OPC-DA",)),
    (re.compile(r"\bToken[-\s]?Ring\b", flags=re.IGNORECASE), ("Token Ring",)),
    (re.compile(r"\bToken[-\s]?Bus\b", flags=re.IGNORECASE), ("Token Bus",)),
    (re.compile(r"\bIndustrial\s+Ethernet\b|\bEthernet\b", flags=re.IGNORECASE), ("Ethernet",)),
    (re.compile(r"\bEtherNet/IP\b", flags=re.IGNORECASE), ("EtherNet/IP",)),
    (re.compile(r"\bEtherCAT\b", flags=re.IGNORECASE), ("EtherCAT",)),
    (re.compile(r"\bDeviceNet\b", flags=re.IGNORECASE), ("DeviceNet",)),
    (re.compile(r"\bControlNet\b", flags=re.IGNORECASE), ("ControlNet",)),
    (re.compile(r"\bHART\b"), ("HART",)),
    (re.compile(r"\bTCP/IP\b", flags=re.IGNORECASE), ("TCP/IP",)),
    (re.compile(r"\bMQTT\b", flags=re.IGNORECASE), ("MQTT",)),
    (re.compile(r"\bSNMP\b", flags=re.IGNORECASE), ("SNMP",)),
)

# Formula detection patterns
LATEX_BLOCK_RE = re.compile(r"\$\$[^$]+\$\$|\\\[[^\]]+\\\]|\\\([^)]+\\\)")
LATEX_INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)[^$\n]{2,120}(?<!\$)\$(?!\$)")
LATEX_CMD_RE = re.compile(r"\\(?:frac|sum|sqrt|times|cdot|leq|geq|approx|omega|Omega|mu)\b")
EQUATION_EXPR_RE = re.compile(
    r"(?:^|[\s(])"
    r"[A-Za-z][A-Za-z0-9_]{0,14}\s*=\s*"
    r"[^\n]{1,80}(?:[+\-*/^×÷]|10\^\d|2\^\d|\b(?:bps|kbps|Mbps|ms|µs|us|Ω|dB|Hz|kHz|MHz)\b)"
)

# Domain taxonomy rules (0 neural params)
_DOMAIN_TAG_KEYWORDS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "industrial_ethernet",
        ("10BASE-T", "10BASE2", "10BASE5", "100BASE-TX", "Ethernet", "PROFINET", "IEEE 802.3"),
        ("ethernet", "csma/cd", "switch", "hub", "rj45", "rj-45", "vlan"),
    ),
    (
        "physical_layer",
        ("RS-485", "RS-232", "RS-422", "10BASE-T", "10BASE2", "10BASE5"),
        (
            "tầng vật lý",
            "physical layer",
            "cáp xoắn cặp",
            "twisted pair",
            "cáp đồng trục",
            "coaxial",
            "cáp quang",
            "điện trở đầu cuối",
            "terminating resistor",
            "utp",
            "stp",
            "tín hiệu vi sai",
        ),
    ),
    (
        "network_topology",
        ("Token Ring", "Token Bus"),
        (
            "hình sao",
            "star topology",
            "cấu trúc bus",
            "mạch vòng",
            "ring topology",
            "cấu trúc cây",
            "cấu trúc mạng",
            "topology",
        ),
    ),
    (
        "profibus",
        ("PROFIBUS", "PROFIBUS-DP", "PROFIBUS-PA", "PROFIBUS-FMS"),
        ("profibus", "gsd", "master-slave", "token passing"),
    ),
    (
        "modbus",
        ("Modbus", "Modbus RTU", "Modbus ASCII", "Modbus TCP"),
        ("modbus", "crc-16", "crc16", "lrc", "holding register", "coil", "exception"),
    ),
    (
        "can_bus",
        ("CAN", "CAN 2.0A", "CAN 2.0B", "CANopen", "DeviceNet"),
        ("canopen", "csma/ca", "arbitration", "trọng tài bus", "id 11-bit", "id 29-bit"),
    ),
    (
        "fieldbus",
        ("AS-i", "Foundation Fieldbus", "IEC 61158", "HART", "EtherCAT"),
        ("fieldbus", "bus trường", "trạm chủ", "trạm tớ", "sensor-actuator"),
    ),
    (
        "network_layer",
        ("TCP/IP", "OPC-UA", "MQTT", "SNMP"),
        ("subnet", "cidr", "ipv4", "ip address", "địa chỉ ip", "router", "gateway", "osi"),
    ),
    (
        "error_diagnostics",
        (),
        (
            "mã lỗi",
            "error code",
            "exception code",
            "sự cố",
            "chẩn đoán",
            "crc",
            "timeout",
            "mất kết nối",
            "nhiễu",
        ),
    ),
    (
        "timing_performance",
        (),
        (
            "thời gian chu kỳ",
            "cycle time",
            "tốc độ truyền",
            "baud rate",
            "bit rate",
            "độ trễ",
            "latency",
            "băng thông",
            "bandwidth",
        ),
    ),
)


class ChunkMetadata(BaseModel):
    """Canonical metadata schema for every indexed chunk (``docs/RAG_DESIGN.md §2.2``)."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(..., min_length=1)
    parent_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    source_title: str = Field(..., min_length=1)
    chapter: str = ""
    section_path: str = ""
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    content_type: str = "prose"
    domain_tags: list[str] = Field(default_factory=list)
    protocols: list[str] = Field(default_factory=list)
    error_codes: list[str] = Field(default_factory=list)
    has_formula: bool = False
    has_table: bool = False
    figure_id: str | None = None
    figure_path: str | None = None
    figure_refs: list[str] = Field(default_factory=list)
    book_page: int | None = Field(default=None, ge=1)
    content_sha256: str = Field(..., min_length=64, max_length=64)
    index_version: str = Field(default="idx-v1.0", min_length=1)


def compute_content_sha256(text: str) -> str:
    """Compute a deterministic SHA-256 hex digest over NFC-normalized text."""
    normalized = unicodedata.normalize("NFC", text).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def normalize_protocol(protocol: str) -> str:
    """Normalize a protocol identifier for case/spacing-insensitive exact SQLite matching."""
    cleaned = unicodedata.normalize("NFC", protocol).strip().lower()
    cleaned = re.sub(r"[\s_–—]+", "-", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    return cleaned


def normalize_error_code(code: str) -> str:
    """Normalize an error code for exact matching (e.g., ``0x0a`` -> ``0x0A``)."""
    cleaned = unicodedata.normalize("NFC", code).strip()
    if cleaned.lower().startswith("0x"):
        return "0x" + cleaned[2:].upper()
    return cleaned.upper()


def extract_protocols(text: str) -> list[str]:
    """Deterministically extract canonical protocol/standard identifiers from text."""
    normalized = unicodedata.normalize("NFC", text)
    found: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        key = normalize_protocol(item)
        if key not in seen:
            seen.add(key)
            found.append(item)

    for match in PROFIBUS_COMPOUND_RE.finditer(normalized):
        for variant in match.group(1).upper().split("/"):
            _add(f"PROFIBUS-{variant}")

    for match in MODBUS_COMPOUND_RE.finditer(normalized):
        raw_variants = match.group(1).upper().replace("TCP/IP", "TCP")
        for variant in raw_variants.split("/"):
            if variant in {"RTU", "ASCII", "TCP"}:
                _add(f"Modbus {variant}")

    for pattern, canonical_names in _STATIC_PROTOCOL_RULES:
        if pattern.search(normalized):
            for name in canonical_names:
                _add(name)

    for match in IEEE_STD_RE.finditer(normalized):
        _add(f"IEEE {match.group(1)}")

    for match in IEC_STD_RE.finditer(normalized):
        _add(f"IEC {match.group(1)}")

    for match in ISO_STD_RE.finditer(normalized):
        _add(f"ISO {match.group(1)}")

    # Avoid keeping bare generic parent name if specific sub-variants were already captured
    # UNLESS keeping it aids broad lookup: keep PROFIBUS/Modbus only if no specific variant found
    if any(p.startswith("PROFIBUS-") for p in found) and "PROFIBUS" in found:
        found.remove("PROFIBUS")
    if any(p.startswith("Modbus ") for p in found) and "Modbus" in found:
        found.remove("Modbus")

    return found


def extract_error_codes(text: str) -> list[str]:
    """Deterministically extract hex, ``ERR-*``, Cisco ``%...``, and fault error codes."""
    normalized = unicodedata.normalize("NFC", text)
    found: list[str] = []
    seen: set[str] = set()

    def _add(raw_code: str) -> None:
        canonical = normalize_error_code(raw_code)
        if canonical not in seen:
            seen.add(canonical)
            found.append(canonical)

    for pattern in (HEX_CODE_RE, ERR_PREFIX_RE, CISCO_SYSLOG_RE, FAULT_CODE_RE):
        for match in pattern.finditer(normalized):
            _add(match.group(0))

    return found


def detect_has_table(text: str) -> bool:
    """Return True if the text contains a GFM Markdown table or Row Serialization block."""
    if ROW_SERIALIZATION_HEADER in text:
        return True
    return bool(parse_markdown_tables(text))


def detect_has_formula(text: str) -> bool:
    """Return True if the text contains LaTeX math or engineering equations."""
    if LATEX_BLOCK_RE.search(text) or LATEX_INLINE_MATH_RE.search(text):
        return True
    if LATEX_CMD_RE.search(text):
        return True
    return bool(EQUATION_EXPR_RE.search(text))


def extract_domain_tags(
    text: str,
    *,
    protocols: Sequence[str] = (),
    error_codes: Sequence[str] = (),
) -> list[str]:
    """Assign deterministic industrial domain tags from protocols, error codes, and keywords."""
    lowered = unicodedata.normalize("NFC", text).lower()
    protocol_norms = {normalize_protocol(p) for p in protocols}
    tags: list[str] = []

    for tag, proto_triggers, kw_triggers in _DOMAIN_TAG_KEYWORDS:
        matched = any(normalize_protocol(p) in protocol_norms for p in proto_triggers)
        if not matched:
            matched = any(kw in lowered for kw in kw_triggers)
        if matched:
            tags.append(tag)

    if error_codes and "error_diagnostics" not in tags:
        tags.append("error_diagnostics")

    return tags


def infer_content_type(
    text: str,
    *,
    has_table: bool,
    has_formula: bool,
    error_codes: Sequence[str] = (),
) -> str:
    """Classify chunk content type aligned with ``docs/RAG_DESIGN.md §2.2``."""
    non_table_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
        and not line.strip().startswith("|")
        and not line.strip().startswith("- ")
        and line.strip() != ROW_SERIALIZATION_HEADER
        and not (line.strip().startswith("[") and line.strip().endswith("]"))
    ]
    has_prose = len(non_table_lines) >= 1

    if has_table and has_formula:
        return "table_formula_and_prose" if has_prose else "table_and_formula"
    if has_table:
        return "table_and_prose" if has_prose else "table"
    if has_formula:
        return "formula_and_prose" if has_prose else "formula"
    if error_codes and any(c.startswith(("%", "ERR")) for c in error_codes):
        return "log_and_error"
    return "prose"


def extract_page_span(
    text: str,
    *,
    fallback_page: int | None = None,
) -> tuple[int | None, int | None]:
    """Extract ``(page_start, page_end)`` from inline ``[PAGE: X]`` markers."""
    pages: list[int] = []
    for pattern in (PAGE_MARKER_INLINE_RE, PAGE_BRACKET_RE):
        for match in pattern.finditer(text):
            page_num = int(match.group(1))
            if page_num >= 1:
                pages.append(page_num)

    if pages:
        return min(pages), max(pages)
    if fallback_page is not None and fallback_page >= 1:
        return fallback_page, fallback_page
    return None, None


def extract_chunk_metadata(
    *,
    chunk_id: str,
    parent_id: str,
    doc_id: str,
    source_title: str,
    text: str,
    chapter: str = "",
    section_path: str = "",
    page_start: int | None = None,
    page_end: int | None = None,
    index_version: str = "idx-v1.0",
) -> ChunkMetadata:
    """Build a complete validated ``ChunkMetadata`` object for a single chunk."""
    normalized_text = unicodedata.normalize("NFC", text)
    detected_start, detected_end = extract_page_span(normalized_text)
    resolved_start = page_start if page_start is not None else detected_start
    resolved_end = page_end if page_end is not None else detected_end
    if resolved_start is not None and resolved_end is None:
        resolved_end = resolved_start
    if resolved_end is not None and resolved_start is None:
        resolved_start = resolved_end
    if (
        resolved_start is not None
        and resolved_end is not None
        and resolved_end < resolved_start
    ):
        resolved_end = resolved_start

    protocols = extract_protocols(normalized_text)
    error_codes = extract_error_codes(normalized_text)
    has_table = detect_has_table(normalized_text)
    has_formula = detect_has_formula(normalized_text)
    domain_tags = extract_domain_tags(
        normalized_text,
        protocols=protocols,
        error_codes=error_codes,
    )
    content_type = infer_content_type(
        normalized_text,
        has_table=has_table,
        has_formula=has_formula,
        error_codes=error_codes,
    )

    return ChunkMetadata(
        chunk_id=chunk_id,
        parent_id=parent_id,
        doc_id=doc_id,
        source_title=source_title,
        chapter=chapter.strip(),
        section_path=section_path.strip(),
        page_start=resolved_start,
        page_end=resolved_end,
        content_type=content_type,
        domain_tags=domain_tags,
        protocols=protocols,
        error_codes=error_codes,
        has_formula=has_formula,
        has_table=has_table,
        content_sha256=compute_content_sha256(normalized_text),
        index_version=index_version,
    )
