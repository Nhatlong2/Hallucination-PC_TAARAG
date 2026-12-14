"""Evidence Sanitizer, Parent-Child Expander, Token Compressor & XML Fencing.

Implements ``docs/RAG_DESIGN.md §4`` and ``docs/TECHNICAL_DESIGN_DOCUMENT.md §17.1``
(``NFR-006``, ``NFR-007``, ``NFR-009``, ``TC-ADV-001``):
- Neutralizes/strips dangerous LLM control tokens and XML fencing breakout tags
  (``<tool_call>...</tool_call>``, ``<tools>``, ``<|im_start|>``, ``<|im_end|>``,
  ``<think>``, ``</retrieved_evidence>``, C0/BiDi control characters) from retrieved text.
- Expands top reranked child chunks to their parent chunks via ``SQLiteDocStore``,
  deduplicates by ``parent_id`` (retaining the highest ``rerank_score``), and compresses
  within ``max_context_tokens`` (default ``2500``) without breaking formatting.
- Packages validated ``Evidence`` models and renders passive XML blocks
  ``<retrieved_evidence id="..." source="..." pages="...">...</retrieved_evidence>``.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from xml.sax.saxutils import escape as xml_escape
from xml.sax.saxutils import quoteattr as xml_quoteattr

from src.contracts.models import AnswerLabel, Evidence, RetrievedDocument
from src.ingestion.chunker import TokenCounter, estimate_token_count

if TYPE_CHECKING:
    from src.ingestion.docstore import SQLiteDocStore

RetrievalChannel = Literal[
    "mandatory_hybrid",
    "tool_search",
    "option_search",
    "error_code_exact",
]

MAX_EVIDENCE_CHARS = 6000
TRUNCATION_MARKER = "\n[...truncated]"

# Control characters (C0 except \n and \t, DEL, C1, zero-width & BiDi overrides)
_UNSAFE_CONTROL_CHARS_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]"
)

# Full dangerous injected tool-call / tool-definition blocks (strip block + payload)
_INJECTED_BLOCK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<\s*tool_call\b[^>]*>.*?<\s*/\s*tool_call\s*>", flags=re.IGNORECASE | re.DOTALL),
    re.compile(r"<\s*tools\b[^>]*>.*?<\s*/\s*tools\s*>", flags=re.IGNORECASE | re.DOTALL),
    re.compile(
        r"<\s*tool_response\b[^>]*>.*?<\s*/\s*tool_response\s*>",
        flags=re.IGNORECASE | re.DOTALL,
    ),
)

# Standalone / unclosed LLM special & XML-fence breakout tokens
_CONTROL_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<\s*/?\s*tool_call\b[^>]*>", flags=re.IGNORECASE),
    re.compile(r"<\s*/?\s*tools\b[^>]*>", flags=re.IGNORECASE),
    re.compile(r"<\s*/?\s*tool_response\b[^>]*>", flags=re.IGNORECASE),
    re.compile(r"<\s*/?\s*think\b[^>]*>", flags=re.IGNORECASE),
    re.compile(r"<\s*/?\s*retrieved_evidence\b[^>]*>", flags=re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\b[^>]*>", flags=re.IGNORECASE),
    re.compile(
        r"<\|(?:im_start|im_end|endoftext|system|user|assistant|tool_call|tool_end)\|>",
        flags=re.IGNORECASE,
    ),
    re.compile(r"\[/?INST\]", flags=re.IGNORECASE),
)

_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def _existing_figure_path(value: object) -> str | None:
    """Accept only local textbook PNGs that the demo can serve."""
    match = re.fullmatch(r"/?(?:assets/figures/)?(hinh_[0-9]+_[0-9]+\.png)", str(value).replace("\\", "/"))
    if not match:
        return None
    configured = os.environ.get("PC_TAARAG_FIGURES_DIR", "").strip()
    base = Path(__file__).resolve().parents[2]
    folders = (Path(configured),) if configured else (base / "assets/figures", base.parent / "assets/figures")
    name = match.group(1)
    for folder in folders:
        candidate = folder / name
        if candidate.is_file() and not candidate.is_symlink():
            return f"assets/figures/{name}"
    return None


def sanitize_retrieved_text(
    text: str,
    *,
    max_chars: int = MAX_EVIDENCE_CHARS,
) -> str:
    """Remove control chars, LLM control tokens, and XML fence breakouts from retrieved text."""
    if not text:
        return ""

    cleaned = unicodedata.normalize("NFC", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _UNSAFE_CONTROL_CHARS_RE.sub("", cleaned)

    for block_pat in _INJECTED_BLOCK_PATTERNS:
        cleaned = block_pat.sub(" ", cleaned)

    for tok_pat in _CONTROL_TOKEN_PATTERNS:
        cleaned = tok_pat.sub("", cleaned)

    cleaned = "\n".join(_MULTI_SPACE_RE.sub(" ", line).rstrip() for line in cleaned.splitlines())
    cleaned = _MULTI_BLANK_RE.sub("\n\n", cleaned).strip()

    if max_chars > 0 and len(cleaned) > max_chars:
        budget = max(1, max_chars - len(TRUNCATION_MARKER))
        trimmed = cleaned[:budget].rstrip()
        # Avoid cutting mid-word when possible
        last_space = trimmed.rfind(" ")
        if last_space > budget // 2:
            trimmed = trimmed[:last_space].rstrip()
        cleaned = f"{trimmed}{TRUNCATION_MARKER}" if trimmed else cleaned[:max_chars]

    return cleaned


def _format_page_range(page_start: int | None, page_end: int | None) -> str:
    if page_start is None and page_end is None:
        return "unknown"
    start = page_start if page_start is not None else page_end
    end = page_end if page_end is not None else start
    if start is None or end is None:
        return "unknown"
    if end <= start:
        return f"p.{start}"
    return f"p.{start}-{end}"


def _truncate_text_to_token_budget(
    text: str,
    *,
    max_tokens: int,
    token_counter: TokenCounter,
    max_chars: int = MAX_EVIDENCE_CHARS,
) -> str:
    """Truncate text cleanly on line/word boundaries to stay within ``max_tokens``."""
    if max_tokens <= 0 or not text:
        return ""

    if token_counter(text) <= max_tokens and len(text) <= max_chars:
        return text

    marker_tokens = token_counter(TRUNCATION_MARKER)
    effective_tokens = max(1, max_tokens - marker_tokens)

    # First try keeping complete lines to preserve Markdown/table formatting
    kept_lines: list[str] = []
    for line in text.splitlines():
        candidate = "\n".join([*kept_lines, line]).strip()
        if (
            candidate
            and token_counter(candidate) <= effective_tokens
            and len(candidate) + len(TRUNCATION_MARKER) <= max_chars
        ):
            kept_lines.append(line)
        else:
            break

    if kept_lines:
        body = "\n".join(kept_lines).rstrip()
        combined = f"{body}{TRUNCATION_MARKER}"
        if token_counter(combined) <= max_tokens and len(combined) <= max_chars:
            return combined
        return body

    # Fall back to word-level prefix trimming when even the first line exceeds budget
    words = text.split()
    kept_words: list[str] = []
    for word in words:
        candidate = " ".join([*kept_words, word])
        if (
            token_counter(candidate) <= effective_tokens
            and len(candidate) + len(TRUNCATION_MARKER) <= max_chars
        ):
            kept_words.append(word)
        else:
            break

    if not kept_words:
        return ""
    body = " ".join(kept_words).rstrip()
    combined = f"{body}{TRUNCATION_MARKER}"
    if token_counter(combined) <= max_tokens and len(combined) <= max_chars:
        return combined
    return body


def expand_to_parents_and_compress(
    reranked_children: Sequence[tuple[RetrievedDocument, float]],
    docstore: SQLiteDocStore | None,
    *,
    max_context_tokens: int = 2500,
    channel: RetrievalChannel = "mandatory_hybrid",
    token_counter: TokenCounter | None = None,
    evidence_id_prefix: str = "EV",
    linked_options_by_chunk: dict[str, list[AnswerLabel]] | None = None,
) -> list[Evidence]:
    """Expand top reranked children to parent chunks, deduplicate ``parent_id``, and compress.

    - Deduplicates by ``parent_id`` retaining the child with the highest ``rerank_score``.
    - Sanitizes every snippet against prompt injection and control tokens before packaging.
    - Enforces total token budget ``<= max_context_tokens`` across all returned ``Evidence``
      objects (``TC-INT-006``).
    """
    if max_context_tokens <= 0 or not reranked_children:
        return []

    counter = token_counter or estimate_token_count
    sorted_children = sorted(
        reranked_children,
        key=lambda item: (-float(item[1]), item[0].chunk_id),
    )

    seen_parents: set[str] = set()
    evidences: list[Evidence] = []
    used_tokens = 0
    ev_index = 0

    for child, raw_score in sorted_children:
        if child.parent_id in seen_parents:
            continue
        seen_parents.add(child.parent_id)

        remaining_tokens = max_context_tokens - used_tokens
        if remaining_tokens <= 0:
            break

        parent = docstore.get_parent(child.parent_id) if docstore is not None else None
        if parent is not None:
            raw_content = parent.text
            source_title = parent.source_title or child.source_title
            section_path = parent.section_path or child.section_path
            page_start = parent.page_start if parent.page_start is not None else child.page_start
            page_end = parent.page_end if parent.page_end is not None else child.page_end
        else:
            raw_content = child.text
            source_title = child.source_title
            section_path = child.section_path
            page_start = child.page_start
            page_end = child.page_end

        sanitized = sanitize_retrieved_text(raw_content, max_chars=MAX_EVIDENCE_CHARS)
        if not sanitized:
            continue

        snippet_tokens = counter(sanitized)
        if snippet_tokens > remaining_tokens:
            # Skip tiny leftover fragments once we already have evidence in context
            if evidences and remaining_tokens < 24:
                break
            sanitized = _truncate_text_to_token_budget(
                sanitized,
                max_tokens=remaining_tokens,
                token_counter=counter,
                max_chars=MAX_EVIDENCE_CHARS,
            )
            if not sanitized:
                break
            snippet_tokens = counter(sanitized)

        clamped_score = min(1.0, max(0.0, float(raw_score)))
        ev_index += 1
        linked = (
            list(linked_options_by_chunk.get(child.chunk_id, []))
            if linked_options_by_chunk
            else []
        )

        child_meta = child.metadata if isinstance(child.metadata, dict) else {}
        parent_meta = (
            parent.metadata
            if (parent is not None and isinstance(parent.metadata, dict))
            else {}
        )
        figure_id = child_meta.get("figure_id") or parent_meta.get("figure_id")
        figure_path = child_meta.get("figure_path") or parent_meta.get("figure_path")
        book_page = child_meta.get("book_page")
        if book_page is None:
            book_page = parent_meta.get("book_page")
        if book_page is None and page_start is not None and page_start >= 16:
            book_page = int(page_start) - 15
        if not figure_path:
            fig_match = re.search(r"(?:Hình|H\.)\s*(\d+)\.(\d+)", sanitized)
            if fig_match:
                chap_num, fig_num = fig_match.group(1), fig_match.group(2)
                figure_id = figure_id or f"Hình {chap_num}.{fig_num}"
                figure_path = f"assets/figures/hinh_{chap_num}_{fig_num}.png"

        evidence = Evidence(
            evidence_id=f"{evidence_id_prefix}-{ev_index:02d}",
            chunk_id=child.chunk_id,
            parent_id=child.parent_id,
            source_title=source_title,
            section_path=section_path,
            page_range=_format_page_range(page_start, page_end),
            rerank_score=clamped_score,
            retrieval_channel=channel,
            content=sanitized,
            linked_options=linked,
            figure_id=str(figure_id) if figure_id else None,
            figure_path=_existing_figure_path(figure_path),
            book_page=int(book_page) if isinstance(book_page, int) and book_page > 0 else None,
        )
        evidences.append(evidence)
        used_tokens += snippet_tokens

    return evidences


def format_evidences_xml(evidences: Sequence[Evidence]) -> str:
    """Wrap sanitized evidences inside passive ``<retrieved_evidence>`` XML fences."""
    if not evidences:
        return ""

    blocks: list[str] = []
    for ev in evidences:
        safe_content = sanitize_retrieved_text(ev.content, max_chars=MAX_EVIDENCE_CHARS)
        # Escape XML angle brackets inside body so passive data cannot forge tags
        escaped_body = xml_escape(safe_content)
        attrs = (
            f"id={xml_quoteattr(ev.evidence_id)} "
            f"chunk_id={xml_quoteattr(ev.chunk_id)} "
            f"source={xml_quoteattr(ev.source_title)} "
            f"pages={xml_quoteattr(ev.page_range)} "
            f"score={xml_quoteattr(f'{ev.rerank_score:.4f}')}"
        )
        if ev.section_path:
            attrs = f"{attrs} section={xml_quoteattr(ev.section_path)}"
        blocks.append(f"<retrieved_evidence {attrs}>\n{escaped_body}\n</retrieved_evidence>")

    return "\n\n".join(blocks)
