"""Technical Hybrid Tokenizer & Static Bilingual Industrial Synonym Expander.

Implements ``docs/RAG_DESIGN.md §3.1`` (0 neural parameters, 100% offline, ReDoS-safe):
- Preserves atomic industrial/networking tokens verbatim (IPv4/CIDR, hex codes,
  ``10BASE-T``/``10BASE2``/``10BASE5``, ``RS-485``, ``PROFIBUS-DP``, ``IEEE 802.3``,
  ``IEC 61158``, ``CAN 2.0A/B``, ``Modbus RTU/ASCII/TCP``, ``ERR-*``, Cisco ``%...``).
- Dual-indexing: emits both the full canonical technical token (``10base-t``, ``rs-485``,
  ``0x02``) and useful component sub-tokens (``10base``, ``rs``, ``485``), plus an
  auxiliary diacritic-stripped Vietnamese token namespace (``nd:...``) to tolerate
  OCR diacritic drops without polluting exact-accent ranking.
- Static zero-parameter Vietnamese <-> English industrial synonym expansion.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

# ---------------------------------------------------------------------------
# ReDoS-safe compiled protected technical patterns (ordered most-specific first)
# ---------------------------------------------------------------------------

_PROTECTED_PATTERNS: tuple[tuple[str, str], ...] = (
    # IPv4 with optional /CIDR mask
    (
        "IPV4_CIDR",
        r"(?<![\d.])(?:25[0-5]|2[0-4]\d|1?\d?\d)"
        r"(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}"
        r"(?:/(?:3[0-2]|[12]?\d))?(?![\d.])",
    ),
    # Cisco / network device syslog codes (%LINK-3-UPDOWN, %SYS-5-CONFIG_I, %ERR_X)
    (
        "CISCO_SYSLOG",
        r"(?<![A-Za-z0-9_])%[A-Za-z][A-Za-z0-9_-]{2,48}\b",
    ),
    # Hexadecimal error / frame codes (0x02, 0x83, 0x00FF)
    (
        "HEX_CODE",
        r"\b0[xX][0-9a-fA-F]{1,8}\b",
    ),
    # Ethernet physical standards (10BASE-T, 100BASE-TX, 1000BASE-T, 10BASE2, 10BASE5)
    (
        "ETH_HYPHEN",
        r"\b\d{1,5}base-[a-z0-9]{1,8}\b",
    ),
    (
        "ETH_COMPACT",
        r"\b\d{1,5}base[25t]\b",
    ),
    # Serial standards (RS-485, RS-232, RS-422, EIA-485, TIA-485)
    (
        "SERIAL_STD",
        r"\b(?:rs|eia|tia)-\d{2,4}\b",
    ),
    # Standards with spaces/hyphens (IEEE 802.3, IEC 61158, ISO/OSI, ISO 11898)
    (
        "IEEE_STD",
        r"\bieee[\s-]{0,3}\d{3,4}(?:\.\d{1,3}[a-z]?)?\b",
    ),
    (
        "IEC_STD",
        r"\biec[\s-]{0,3}\d{4,5}(?:-\d{1,3}){0,2}\b",
    ),
    (
        "ISO_OSI",
        r"\biso/osi\b",
    ),
    (
        "ISO_STD",
        r"\biso(?:/iec)?[\s-]{0,3}\d{4,5}(?:-\d{1,3}){0,2}\b",
    ),
    # Industrial protocols & access methods
    (
        "PROFIBUS_VAR",
        r"\bprofibus-[a-z]{2,4}\b",
    ),
    (
        "CAN_VER",
        r"\bcan[\s-]{1,2}2\.0[ab]\b",
    ),
    (
        "MODBUS_VAR",
        r"\bmodbus[\s/-]{1,2}(?:rtu|ascii|tcp(?:/ip)?)\b",
    ),
    (
        "OPC_VAR",
        r"\bopc-[a-z]{2,4}\b",
    ),
    (
        "AS_I",
        r"\bas-i\b",
    ),
    (
        "SLASH_PROTO",
        r"\b(?:tcp/ip|udp/ip|ethernet/ip|csma/cd|csma/ca)\b",
    ),
    # Structured error / fault codes (ERR-404, ERR_TIMEOUT, FAULT-102, ALM_03)
    (
        "ERR_CODE",
        r"\b(?:err|fault|alm|alarm)[-_][a-z0-9][a-z0-9_-]{0,32}\b",
    ),
    (
        "ALPHA_NUM_CODE",
        r"\b[a-z]{2,8}[-_]\d+[a-z0-9_-]{0,16}\b",
    ),
)

PROTECTED_MASTER_RE = re.compile(
    "|".join(f"(?P<{name}>{pattern})" for name, pattern in _PROTECTED_PATTERNS),
    flags=re.IGNORECASE,
)

# General Unicode words / decimals / alphanumeric terms for non-protected spans
GENERAL_TOKEN_RE = re.compile(r"[0-9]+(?:[.,][0-9]+)?|[^\W\d_]+(?:[0-9]+)?", flags=re.UNICODE)
SUBTOKEN_SPLIT_RE = re.compile(r"[-_/\s]+")
PURE_ALPHA_RE = re.compile(r"^[^\W\d_]+$", flags=re.UNICODE)

# Minimal punctuation/filler tokens ignored when generating component sub-tokens
_MIN_SUBTOKEN_LEN = 2

# ---------------------------------------------------------------------------
# Static 0-parameter Vietnamese <-> English Industrial Synonym Dictionary
# ---------------------------------------------------------------------------

INDUSTRIAL_SYNONYM_GROUPS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("cáp xoắn cặp", "cáp xoắn đôi", "xoắn cặp", "xoắn đôi"),
        ("twisted pair", "utp", "stp"),
    ),
    (
        ("mạng hình sao", "cấu trúc hình sao", "hình sao"),
        ("star topology",),
    ),
    (
        ("cáp đồng trục mỏng", "đồng trục mỏng"),
        ("thin coaxial", "thinnet", "10base2"),
    ),
    (
        ("cáp đồng trục dày", "đồng trục dày"),
        ("thick coaxial", "thicknet", "10base5"),
    ),
    (
        ("cáp đồng trục", "đồng trục"),
        ("coaxial", "coax"),
    ),
    (
        ("tốc độ truyền", "tốc độ bit", "tốc độ baud"),
        ("baud rate", "bit rate", "transmission rate"),
    ),
    (
        ("mã lỗi", "mã ngoại lệ"),
        ("error code", "exception code"),
    ),
    (
        ("điện trở đầu cuối", "điện trở kết cuối", "trở đầu cuối"),
        ("terminating resistor", "termination resistor"),
    ),
    (
        ("cáp quang", "sợi quang"),
        ("fiber optic", "optical fiber"),
    ),
    (
        ("tầng vật lý",),
        ("physical layer",),
    ),
    (
        ("tầng liên kết dữ liệu", "tầng liên kết"),
        ("data link layer",),
    ),
    (
        ("mạch vòng", "cấu trúc vòng", "hình vòng"),
        ("ring topology",),
    ),
    (
        ("cấu trúc bus", "cấu trúc đường thẳng", "cấu trúc tuyến tính"),
        ("bus topology",),
    ),
    (
        ("trạm chủ",),
        ("master",),
    ),
    (
        ("trạm tớ",),
        ("slave",),
    ),
    (
        ("chuyển thẻ bài", "vòng thẻ bài"),
        ("token passing",),
    ),
    (
        ("thời gian chu kỳ",),
        ("cycle time",),
    ),
    (
        ("khung truyền", "khung bản tin"),
        ("frame format",),
    ),
    (
        ("tín hiệu vi sai", "truyền dẫn vi sai"),
        ("differential signaling",),
    ),
    (
        ("độ trễ",),
        ("latency", "delay"),
    ),
    (
        ("băng thông",),
        ("bandwidth",),
    ),
    (
        ("địa chỉ ip",),
        ("ip address",),
    ),
    (
        ("mặt nạ mạng", "mặt nạ subnet"),
        ("subnet mask", "netmask"),
    ),
    (
        ("kiểm tra vòng dư", "mã kiểm tra crc"),
        ("crc", "cyclic redundancy check"),
    ),
    (
        ("trọng tài bus", "phân xử bus"),
        ("bus arbitration", "arbitration"),
    ),
)


def strip_vietnamese_diacritics(text: str) -> str:
    """Remove Vietnamese diacritics deterministically (handles ``đ``/``Đ`` -> ``d``)."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def _phrase_in_text(phrase: str, text_lower: str, text_ascii: str) -> bool:
    """Check word-boundary presence of a phrase against NFC lowercase and accent-stripped text."""
    escaped = re.escape(phrase)
    pattern = rf"(?<!\w){escaped}(?!\w)"
    if re.search(pattern, text_lower, flags=re.UNICODE):
        return True
    phrase_ascii = strip_vietnamese_diacritics(phrase)
    if phrase_ascii != phrase:
        pattern_ascii = rf"(?<!\w){re.escape(phrase_ascii)}(?!\w)"
        if re.search(pattern_ascii, text_ascii, flags=re.UNICODE):
            return True
    return False


def expand_industrial_synonyms(query: str) -> str:
    """Expand an industrial query using the static zero-parameter bilingual dictionary.

    Supports bidirectional Vietnamese <-> English expansion while preserving the
    original query verbatim at the beginning and deduplicating appended terms.
    """
    normalized = unicodedata.normalize("NFC", query).strip()
    if not normalized:
        return ""

    lowered = normalized.lower()
    ascii_folded = strip_vietnamese_diacritics(lowered)

    additions: list[str] = []
    seen_additions: set[str] = set()

    def _queue(term: str) -> None:
        key = term.lower()
        if key not in seen_additions and not _phrase_in_text(key, lowered, ascii_folded):
            seen_additions.add(key)
            additions.append(term)

    for vi_terms, en_terms in INDUSTRIAL_SYNONYM_GROUPS:
        vi_hit = any(_phrase_in_text(term, lowered, ascii_folded) for term in vi_terms)
        en_hit = any(_phrase_in_text(term, lowered, ascii_folded) for term in en_terms)
        if vi_hit and not en_hit:
            for en_term in en_terms:
                _queue(en_term)
        elif en_hit and not vi_hit:
            # Append primary Vietnamese canonical synonym
            _queue(vi_terms[0])

    if not additions:
        return normalized
    return f"{normalized} " + " ".join(additions)


def _expand_protected_match(kind: str, raw_match: str) -> list[str]:
    """Emit canonical whole token + dual-indexed component sub-tokens for a protected span."""
    lowered = raw_match.lower().strip()
    tokens: list[str] = []

    if kind == "IPV4_CIDR":
        tokens.append(lowered)
        if "/" in lowered:
            ip_part, prefix = lowered.split("/", 1)
            tokens.append(ip_part)
            tokens.append(f"/{prefix}")
        return tokens

    if kind == "HEX_CODE":
        # Preserve exact hex code (e.g., 0x02) cleanly without noisy splits
        tokens.append(lowered)
        return tokens

    if kind == "ETH_HYPHEN":
        # e.g., 10base-t -> ["10base-t", "10base"]
        tokens.append(lowered)
        prefix, suffix = lowered.split("-", 1)
        if len(prefix) >= _MIN_SUBTOKEN_LEN:
            tokens.append(prefix)
        if len(suffix) >= _MIN_SUBTOKEN_LEN:
            tokens.append(suffix)
        return tokens

    if kind == "ETH_COMPACT":
        # e.g., 10base2 -> ["10base2", "10base"], 10base5 -> ["10base5", "10base"]
        tokens.append(lowered)
        base_idx = lowered.find("base")
        if base_idx > 0:
            tokens.append(lowered[: base_idx + 4])
        return tokens

    if kind in {"IEEE_STD", "IEC_STD", "ISO_STD", "CAN_VER", "MODBUS_VAR"}:
        # Canonical compact hyphenated identifier + component parts
        canonical = re.sub(r"[\s/]+", "-", lowered)
        canonical = re.sub(r"-{2,}", "-", canonical)
        tokens.append(canonical)
        for part in SUBTOKEN_SPLIT_RE.split(lowered):
            if part and len(part) >= _MIN_SUBTOKEN_LEN and part != canonical:
                tokens.append(part)
        return tokens

    if kind == "CISCO_SYSLOG":
        tokens.append(lowered)
        stripped = lowered.lstrip("%")
        for part in SUBTOKEN_SPLIT_RE.split(stripped):
            if part and len(part) >= _MIN_SUBTOKEN_LEN:
                tokens.append(part)
        return tokens

    # Default protected token (SERIAL_STD, PROFIBUS_VAR, OPC_VAR, AS_I, SLASH_PROTO, ERR_CODE...)
    tokens.append(lowered)
    for part in SUBTOKEN_SPLIT_RE.split(lowered):
        if part and len(part) >= _MIN_SUBTOKEN_LEN and part != lowered:
            tokens.append(part)
    return tokens


class TechnicalTokenizer:
    """Zero-parameter Technical Hybrid Tokenizer for Vietnamese + industrial RAG."""

    def __init__(
        self,
        *,
        include_no_diacritic_aux: bool = True,
        min_word_length: int = 1,
    ) -> None:
        self.include_no_diacritic_aux = include_no_diacritic_aux
        self.min_word_length = min_word_length

    def _tokenize_plain_span(self, span: str) -> list[str]:
        tokens: list[str] = []
        for match in GENERAL_TOKEN_RE.finditer(span):
            word = match.group(0).lower()
            if len(word) < self.min_word_length:
                continue
            tokens.append(word)
            if (
                self.include_no_diacritic_aux
                and len(word) >= 2
                and PURE_ALPHA_RE.match(word)
            ):
                folded = strip_vietnamese_diacritics(word)
                tokens.append(f"nd:{folded}")
        return tokens

    def tokenize(self, text: str, *, expand_synonyms: bool = False) -> list[str]:
        """Tokenize text preserving protected technical identifiers & dual-index tokens."""
        normalized = unicodedata.normalize("NFC", text)
        if not normalized.strip():
            return []

        if expand_synonyms:
            normalized = expand_industrial_synonyms(normalized)

        tokens: list[str] = []
        cursor = 0

        for match in PROTECTED_MASTER_RE.finditer(normalized):
            start, end = match.span()
            if start > cursor:
                tokens.extend(self._tokenize_plain_span(normalized[cursor:start]))
            kind = match.lastgroup or "GENERIC"
            tokens.extend(_expand_protected_match(kind, match.group(0)))
            cursor = end

        if cursor < len(normalized):
            tokens.extend(self._tokenize_plain_span(normalized[cursor:]))

        return tokens

    def tokenize_document(self, text: str) -> list[str]:
        """Tokenize a corpus chunk for BM25 indexing (no query synonym expansion)."""
        return self.tokenize(text, expand_synonyms=False)

    def tokenize_query(self, query: str, *, expand_synonyms: bool = True) -> list[str]:
        """Tokenize a user/agent query with optional static bilingual synonym expansion."""
        return self.tokenize(query, expand_synonyms=expand_synonyms)

    def extract_protected_tokens(self, text: str) -> list[str]:
        """Return unique canonical protected technical tokens found in ``text``."""
        normalized = unicodedata.normalize("NFC", text)
        seen: set[str] = set()
        found: list[str] = []
        for match in PROTECTED_MASTER_RE.finditer(normalized):
            kind = match.lastgroup or "GENERIC"
            primary = _expand_protected_match(kind, match.group(0))[0]
            if primary not in seen:
                seen.add(primary)
                found.append(primary)
        return found


def technical_tokenize(
    text: str,
    *,
    expand_synonyms: bool = False,
    include_no_diacritic_aux: bool = True,
) -> list[str]:
    """Convenience functional wrapper around ``TechnicalTokenizer.tokenize``."""
    tokenizer = TechnicalTokenizer(include_no_diacritic_aux=include_no_diacritic_aux)
    return tokenizer.tokenize(text, expand_synonyms=expand_synonyms)


def normalize_token_sequence(tokens: Sequence[str]) -> list[str]:
    """Normalize a caller-supplied pre-tokenized query sequence to NFC lowercase."""
    return [unicodedata.normalize("NFC", tok).strip().lower() for tok in tokens if tok.strip()]
