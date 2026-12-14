"""Option-Aware Entity Extractor and Query Builder for Multiple-Choice Industrial RAG.

Implements ``docs/RAG_DESIGN.md §3.3`` (``FR-005`` Must-Have for ``E04``/``E05``) with
zero neural parameters and deterministic execution:
- Extracts technical entities (protocols, error codes including ``02h <-> 0x02``
  normalization, IPv4/CIDR, and distinctive option terms) across both the question
  stem and all options A/B/C/D.
- Detects negation / exception questions (``KHÔNG``, ``NGOẠI TRỪ``, ``SAI``, ``NOT``,
  ``EXCEPT``) so retrieval and downstream reasoning preserve all option contrast terms.
- Builds a non-diluted combined query ``q_full = q_stem (+) entities(A, B, C, D)``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.contracts.models import AnswerLabel, AnswerOption, QuestionInput
from src.ingestion.metadata import (
    extract_error_codes,
    extract_protocols,
    normalize_error_code,
    normalize_protocol,
)
from src.retrieval.tech_tokenizer import TechnicalTokenizer, strip_vietnamese_diacritics

IPV4_CIDR_RE = re.compile(
    r"(?<![\d.])(?:25[0-5]|2[0-4]\d|1?\d?\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}"
    r"(?:/(?:3[0-2]|[12]?\d))?(?![\d.])"
)
HEX_SUFFIX_H_RE = re.compile(r"\b([0-9A-Fa-f]{2,8})[hH]\b")
HEX_PREFIX_RE = re.compile(r"^0[xX]([0-9A-Fa-f]{2,8})$")
TECH_VALUE_UNIT_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:bps|kbps|Mbps|Gbps|ms|µs|us|ns|Hz|kHz|MHz|GHz|m|km|Ω|Ohm|dB|VDC|VAC|V|mA|A|bit|bits|byte|bytes)\b",
    flags=re.IGNORECASE,
)
WHITESPACE_RE = re.compile(r"\s+")

# Generic meta-options that should NOT be injected into retrieval queries
_BOILERPLATE_OPTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:tất\s+cả|tat\s+ca)\s+(?:các\s+)?(?:phương\s+án|đáp\s+án|ý|câu)", re.I),
    re.compile(r"^(?:cả|ca)\s+[a-d]\s+(?:và|va)\s+[a-d]", re.I),
    re.compile(r"^(?:không|khong)\s+có\s+(?:phương\s+án|đáp\s+án|câu)\s+nào", re.I),
    re.compile(
        r"^(?:đúng|dung|sai|true|false|all\s+of\s+the\s+above|none\s+of\s+the\s+above)$",
        flags=re.IGNORECASE,
    ),
)

# Negation / exception question markers (Vietnamese accented/unaccented + English)
_NEGATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:không|khong)\s+(?:đúng|dung|phải|phai|thuộc|thuoc|hỗ\s+trợ|ho\s+tro|"
        r"sử\s+dụng|su\s+dung|có|co|bao\s+gồm|bao\s+gom|phù\s+hợp|phu\s+hop|"
        r"tồn\s+tại|ton\s+tai|chính\s+xác|chinh\s+xac|được|duoc|thể|the)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(r"\bKHÔNG\b|\bKHONG\b"),
    re.compile(r"\b(?:ngoại\s+trừ|ngoai\s+tru)\b", flags=re.IGNORECASE),
    re.compile(
        r"\b(?:phát\s+biểu|phat\s+bieu|nhận\s+định|nhan\s+dinh|câu|cau|mệnh\s+đề|menh\s+de|"
        r"đáp\s+án|dap\s+an|thông\s+tin|thong\s+tin)\s+(?:nào\s+)?(?:sau\s+đây\s+)?"
        r"(?:là\s+)?(?:sai|chưa\s+đúng|chua\s+dung)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(r"\b(?:chưa\s+đúng|chua\s+dung)\b", flags=re.IGNORECASE),
    re.compile(r"\bSAI\b"),
    re.compile(r"\b(?:NOT|EXCEPT|INCORRECT|FALSE)\b"),
    re.compile(r"\b(?:not\s+(?:true|correct|valid|a|an|supported|used)|except)\b", re.I),
)

_VI_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "là",
        "của",
        "và",
        "các",
        "cho",
        "trong",
        "với",
        "được",
        "trên",
        "tại",
        "khi",
        "như",
        "sau",
        "đây",
        "nào",
        "có",
        "một",
        "những",
        "theo",
        "để",
        "từ",
        "về",
        "hay",
        "hoặc",
        "chỉ",
        "bằng",
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
    }
)


class ExtractedEntities(BaseModel):
    """Structured technical entities extracted from question stem + options A-D."""

    model_config = ConfigDict(extra="forbid")

    protocols: list[str] = Field(default_factory=list)
    error_codes: list[str] = Field(default_factory=list)
    ip_cidrs: list[str] = Field(default_factory=list)
    key_option_terms: list[str] = Field(default_factory=list)
    option_entities: dict[AnswerLabel, list[str]] = Field(default_factory=dict)
    is_negation_question: bool = False


def normalize_query(text: str) -> str:
    """Normalize a retrieval query string via Unicode NFC and whitespace compaction."""
    nfc = unicodedata.normalize("NFC", text)
    return WHITESPACE_RE.sub(" ", nfc).strip()


def canonicalize_error_code_query(error_code: str) -> list[str]:
    """Normalize an error code and expand equivalent hex notations (``02h`` <-> ``0x02``).

    Returns a deterministic deduplicated list starting with the primary canonical code.
    """
    cleaned = unicodedata.normalize("NFC", error_code).strip()
    if not cleaned:
        return []

    variants: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            variants.append(item)

    # 02h / 83H -> 0x02 / 0x83
    suffix_match = re.fullmatch(r"([0-9A-Fa-f]{2,8})[hH]", cleaned)
    if suffix_match:
        hex_digits = suffix_match.group(1).upper()
        _add(f"0x{hex_digits}")
        _add(f"{hex_digits}h")
        return variants

    # 0x02 / 0X83 -> 0x02, 02h
    prefix_match = HEX_PREFIX_RE.fullmatch(cleaned)
    if prefix_match:
        hex_digits = prefix_match.group(1).upper()
        _add(f"0x{hex_digits}")
        _add(f"{hex_digits}h")
        return variants

    # Standard ERR-*, %SYSLOG, FAULT-*, or numeric exception code
    canonical = normalize_error_code(cleaned)
    _add(canonical)
    if canonical.isdigit() and len(canonical) <= 2:
        padded = f"{int(canonical):02X}"
        _add(f"0x{padded}")
        _add(f"{padded}h")
    return variants


def detect_negation_question(question_text: str) -> bool:
    """Detect Vietnamese/English negation or exception multiple-choice questions."""
    normalized = normalize_query(question_text)
    if not normalized:
        return False
    return any(pattern.search(normalized) for pattern in _NEGATION_PATTERNS)


def _extract_hex_h_codes(text: str) -> list[str]:
    """Extract ``02h``/``83H`` style hexadecimal codes and normalize to ``0x..``."""
    found: list[str] = []
    seen: set[str] = set()
    for match in HEX_SUFFIX_H_RE.finditer(text):
        hex_digits = match.group(1).upper()
        # Require at least one digit so English words like 'ah'/'oh' are never matched
        if not any(ch.isdigit() for ch in hex_digits):
            continue
        code = f"0x{hex_digits}"
        if code not in seen:
            seen.add(code)
            found.append(code)
    return found


def _is_boilerplate_option(text: str) -> bool:
    cleaned = normalize_query(text)
    if not cleaned:
        return True
    return any(pat.match(cleaned) for pat in _BOILERPLATE_OPTION_PATTERNS)


def _extract_distinctive_option_terms(
    option_text: str,
    *,
    tokenizer: TechnicalTokenizer,
    shared_words: set[str],
) -> list[str]:
    """Extract high-signal terms from one option without introducing noise."""
    cleaned = normalize_query(option_text)
    if _is_boilerplate_option(cleaned):
        return []

    terms: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        t = normalize_query(term)
        key = t.lower()
        if t and key not in seen:
            seen.add(key)
            terms.append(t)

    # 1. Explicit structured entities
    for proto in extract_protocols(cleaned):
        _add(proto)
    for err in extract_error_codes(cleaned):
        _add(err)
    for h_err in _extract_hex_h_codes(cleaned):
        _add(h_err)
    for ip_m in IPV4_CIDR_RE.finditer(cleaned):
        _add(ip_m.group(0))
    for val_m in TECH_VALUE_UNIT_RE.finditer(cleaned):
        _add(val_m.group(0))

    # 2. Concise entity-style option (e.g. "10BASE-T", "Token Ring", "502", "Cáp xoắn cặp")
    words = cleaned.split()
    if not terms and 1 <= len(words) <= 6:
        _add(cleaned)
        return terms

    # 3. For longer sentence options, pull protected tech tokens + uncommon content terms
    if not terms:
        for tok in tokenizer.extract_protected_tokens(cleaned):
            _add(tok)
    if not terms:
        for word in words:
            stripped = word.strip(".,;:()[]{}\"'?!").lower()
            if (
                len(stripped) >= 3
                and stripped not in _VI_EN_STOPWORDS
                and stripped not in shared_words
            ):
                _add(stripped)
                if len(terms) >= 3:
                    break

    return terms


def extract_technical_entities(
    question_text: str,
    options: Sequence[AnswerOption] = (),
) -> ExtractedEntities:
    """Deterministically extract protocols, error codes, IPs, option terms & negation flag."""
    tokenizer = TechnicalTokenizer(include_no_diacritic_aux=False)
    norm_question = normalize_query(question_text)
    is_negation = detect_negation_question(norm_question)

    protocols: list[str] = []
    seen_proto: set[str] = set()
    error_codes: list[str] = []
    seen_err: set[str] = set()
    ip_cidrs: list[str] = []
    seen_ip: set[str] = set()

    def _add_proto(item: str) -> None:
        key = normalize_protocol(item)
        if key not in seen_proto:
            seen_proto.add(key)
            protocols.append(item)

    def _add_err(item: str) -> None:
        canonical = normalize_error_code(item)
        if canonical not in seen_err:
            seen_err.add(canonical)
            error_codes.append(canonical)

    def _add_ip(item: str) -> None:
        if item not in seen_ip:
            seen_ip.add(item)
            ip_cidrs.append(item)

    all_texts = [norm_question, *(normalize_query(opt.text) for opt in options)]
    for snippet in all_texts:
        for proto in extract_protocols(snippet):
            _add_proto(proto)
        for err in extract_error_codes(snippet):
            _add_err(err)
        for h_err in _extract_hex_h_codes(snippet):
            _add_err(h_err)
        for ip_match in IPV4_CIDR_RE.finditer(snippet):
            _add_ip(ip_match.group(0))

    # Identify words shared across ALL options to avoid repeating boilerplate in option terms
    option_word_sets = [
        {w.strip(".,;:()[]{}\"'?!").lower() for w in normalize_query(opt.text).split() if w}
        for opt in options
        if not _is_boilerplate_option(opt.text)
    ]
    shared_words: set[str] = (
        set.intersection(*option_word_sets) if len(option_word_sets) >= 2 else set()
    )

    option_entities: dict[AnswerLabel, list[str]] = {}
    key_option_terms: list[str] = []
    seen_opt_terms: set[str] = set()

    for opt in options:
        per_opt = _extract_distinctive_option_terms(
            opt.text,
            tokenizer=tokenizer,
            shared_words=shared_words,
        )
        option_entities[opt.label] = per_opt
        for term in per_opt:
            key = term.lower()
            if key not in seen_opt_terms:
                seen_opt_terms.add(key)
                key_option_terms.append(term)

    return ExtractedEntities(
        protocols=protocols,
        error_codes=error_codes,
        ip_cidrs=ip_cidrs,
        key_option_terms=key_option_terms,
        option_entities=option_entities,
        is_negation_question=is_negation,
    )


class OptionAwareQueryBuilder:
    """Builds focused, non-diluted option-aware retrieval queries (``FR-005``)."""

    def __init__(
        self,
        *,
        max_option_terms: int = 12,
        max_query_chars: int = 900,
    ) -> None:
        self.max_option_terms = max(1, int(max_option_terms))
        self.max_query_chars = max(128, min(1000, int(max_query_chars)))

    def build(self, question: QuestionInput) -> tuple[str, ExtractedEntities]:
        """Build ``(combined_query, extracted_entities)`` for a ``QuestionInput``."""
        stem = normalize_query(question.question_text)
        entities = extract_technical_entities(stem, question.options)

        stem_lower = stem.lower()
        stem_ascii = strip_vietnamese_diacritics(stem_lower)

        additions: list[str] = []
        seen_added: set[str] = set()

        # Priority order: protocols -> error codes -> IP/CIDR -> distinctive option terms
        ordered_candidates = [
            *entities.protocols,
            *entities.error_codes,
            *entities.ip_cidrs,
            *entities.key_option_terms,
        ]

        for term in ordered_candidates:
            if len(additions) >= self.max_option_terms:
                break
            norm_term = normalize_query(term)
            key = norm_term.lower()
            if not norm_term or key in seen_added:
                continue
            # Avoid duplicating terms already explicitly present in the question stem
            folded = strip_vietnamese_diacritics(key)
            if key in stem_lower or (folded and folded in stem_ascii):
                continue
            seen_added.add(key)
            additions.append(norm_term)

        combined = f"{stem} {' '.join(additions)}".strip() if additions else stem
        if len(combined) > self.max_query_chars:
            combined = combined[: self.max_query_chars].rsplit(" ", 1)[0].strip()
        return combined, entities


def build_option_aware_query(question: QuestionInput) -> tuple[str, ExtractedEntities]:
    """Functional shortcut to build an option-aware query and extracted entities."""
    return OptionAwareQueryBuilder().build(question)
