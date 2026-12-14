"""Structure-aware Parent-Child Chunker with table preservation & deduplication.

Implements ``docs/RAG_DESIGN.md §2.2`` and ``§2.3`` (0 neural parameters):
- Parses clean Markdown documents containing ``[PAGE: X]`` markers and ``H1``-``H4`` headings.
- Keeps Markdown tables (including ``M0-T06`` ``**Row Serialization:**`` blocks) and
  fenced/display math formulas atomic so tables/formulas are never split mid-block.
- Emits deterministic Parent IDs (``{doc_id}::P{idx:04d}``) and Child IDs
  (``{doc_id}::P{idx:04d}::C{sub:02d}``) with configurable token budgets & overlaps.
- Injects hierarchical heading context (``[Chapter > Section > Subsection]``) at the top
  of every Child Chunk to preserve provenance during dense/sparse retrieval.
- Deduplicates exact duplicates (SHA-256) and near-duplicates (5-gram Jaccard >= 0.90).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.ingestion.metadata import (
    ChunkMetadata,
    compute_content_sha256,
    extract_chunk_metadata,
)
from src.ingestion.table_serializer import (
    MD_SEPARATOR_CELL_RE,
    ROW_SERIALIZATION_HEADER,
)

TokenCounter = Callable[[str], int]

PAGE_LINE_RE = re.compile(r"^\[(?:PAGE|Trang):\s*(\d+)\]$|^\[(?:PAGE|Trang)\s+(\d+)\]$", re.I)
HEADING_LINE_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
BOLD_TABLE_CAPTION_RE = re.compile(r"^\*\*(?:Bảng|Bang|Table)\s+[^*]+\*\*$", flags=re.IGNORECASE)
TOKEN_ESTIMATE_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+")
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def estimate_token_count(text: str) -> int:
    """Fast, deterministic offline token estimator (monotonic across Vietnamese & tech terms)."""
    if not text or not text.strip():
        return 0
    return len(TOKEN_ESTIMATE_RE.findall(text))


class ChunkerConfig(BaseModel):
    """Configurable Parent-Child chunking parameters (tunable on ``dev_tuning``)."""

    model_config = ConfigDict(extra="forbid")

    parent_tokens: int = Field(default=1000, ge=64, le=8192)
    parent_overlap: int = Field(default=120, ge=0, le=2048)
    child_tokens: int = Field(default=320, ge=32, le=4096)
    child_overlap: int = Field(default=60, ge=0, le=1024)
    near_duplicate_threshold: float = Field(default=0.90, gt=0.0, le=1.0)
    dedup_shingle_size: int = Field(default=5, ge=2, le=12)
    inject_heading_prefix: bool = True
    index_version: str = Field(default="idx-v1.0", min_length=1)

    @model_validator(mode="after")
    def validate_bounds(self) -> ChunkerConfig:
        if self.parent_overlap >= self.parent_tokens:
            raise ValueError(
                f"parent_overlap ({self.parent_overlap}) must be < "
                f"parent_tokens ({self.parent_tokens})"
            )
        if self.child_overlap >= self.child_tokens:
            raise ValueError(
                f"child_overlap ({self.child_overlap}) must be < "
                f"child_tokens ({self.child_tokens})"
            )
        if self.child_tokens > self.parent_tokens:
            raise ValueError(
                f"child_tokens ({self.child_tokens}) cannot exceed "
                f"parent_tokens ({self.parent_tokens})"
            )
        return self


class ParentChunk(BaseModel):
    """Coarse-grained parent chunk retaining complete section/table context."""

    model_config = ConfigDict(extra="forbid")

    parent_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    parent_order: int = Field(..., ge=1)
    source_title: str = Field(..., min_length=1)
    chapter: str = ""
    section_path: str = ""
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    text: str = Field(..., min_length=1)
    token_count: int = Field(..., ge=1)
    content_sha256: str = Field(..., min_length=64, max_length=64)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChildChunk(BaseModel):
    """Fine-grained child chunk indexed in BM25, FAISS, and SQLite DocStore."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(..., min_length=1)
    parent_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    global_order: int = Field(..., ge=0)
    child_order: int = Field(..., ge=1)
    source_title: str = Field(..., min_length=1)
    chapter: str = ""
    section_path: str = ""
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    text: str = Field(..., min_length=1)
    token_count: int = Field(..., ge=1)
    metadata: ChunkMetadata


class ChunkingResult(BaseModel):
    """Structured output of chunking one or more documents, including dedup audit stats."""

    model_config = ConfigDict(extra="forbid")

    doc_ids: list[str] = Field(default_factory=list)
    parents: list[ParentChunk] = Field(default_factory=list)
    children: list[ChildChunk] = Field(default_factory=list)
    exact_duplicates_removed: int = Field(default=0, ge=0)
    near_duplicates_removed: int = Field(default=0, ge=0)
    dropped_chunk_ids: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class _AtomicBlock:
    """Internal structural unit parsed from clean Markdown."""

    text: str
    kind: str  # "prose" | "table" | "formula" | "code"
    indivisible: bool
    chapter: str
    section_path: str
    page_start: int | None
    page_end: int | None
    token_count: int


def _is_md_separator_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return False
    inner = stripped.strip("|")
    cells = [cell.strip() for cell in inner.split("|")]
    return bool(cells) and all(bool(MD_SEPARATOR_CELL_RE.match(cell)) for cell in cells)


def _match_page_marker(line: str) -> int | None:
    match = PAGE_LINE_RE.match(line.strip())
    if not match:
        return None
    raw = match.group(1) or match.group(2)
    return int(raw) if raw is not None else None


def _resolve_chapter_and_path(heading_stack: dict[int, str]) -> tuple[str, str]:
    if not heading_stack:
        return "", ""
    ordered = [heading_stack[level] for level in sorted(heading_stack)]
    chapter = heading_stack.get(1, "")
    if not chapter:
        for title in ordered:
            if title.lower().startswith(("chương", "chuong", "chapter")):
                chapter = title
                break
        if not chapter:
            chapter = ordered[0]
    section_path = " > ".join(ordered)
    return chapter, section_path


def _parse_markdown_blocks(
    markdown_text: str,
    *,
    token_counter: TokenCounter,
    initial_page: int | None = None,
) -> list[_AtomicBlock]:
    """Parse Markdown into structural blocks while keeping tables and formulas indivisible."""
    normalized = unicodedata.normalize("NFC", markdown_text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    total = len(lines)

    heading_stack: dict[int, str] = {}
    current_page: int | None = initial_page
    blocks: list[_AtomicBlock] = []
    idx = 0

    while idx < total:
        raw_line = lines[idx]
        stripped = raw_line.strip()

        if not stripped:
            idx += 1
            continue

        page_num = _match_page_marker(stripped)
        if page_num is not None:
            current_page = page_num
            idx += 1
            continue

        heading_match = HEADING_LINE_RE.match(stripped)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            heading_stack[level] = title
            for deeper in list(heading_stack):
                if deeper > level:
                    del heading_stack[deeper]
            idx += 1
            continue

        chapter, section_path = _resolve_chapter_and_path(heading_stack)

        # 1. Fenced code block (``` ... ```)
        if stripped.startswith("```"):
            start_page = current_page
            end_page = current_page
            buf = [raw_line.rstrip()]
            idx += 1
            while idx < total:
                cur = lines[idx]
                cur_page = _match_page_marker(cur)
                if cur_page is not None:
                    current_page = cur_page
                    end_page = cur_page
                    idx += 1
                    continue
                buf.append(cur.rstrip())
                idx += 1
                if cur.strip().startswith("```"):
                    break
            text = "\n".join(buf).strip()
            blocks.append(
                _AtomicBlock(
                    text=text,
                    kind="code",
                    indivisible=True,
                    chapter=chapter,
                    section_path=section_path,
                    page_start=start_page,
                    page_end=end_page,
                    token_count=max(1, token_counter(text)),
                )
            )
            continue

        # 2. Display math block ($$ ... $$)
        if stripped.startswith("$$"):
            start_page = current_page
            end_page = current_page
            buf = [raw_line.rstrip()]
            if len(stripped) >= 4 and stripped.endswith("$$"):
                idx += 1
            else:
                idx += 1
                while idx < total:
                    cur = lines[idx]
                    cur_page = _match_page_marker(cur)
                    if cur_page is not None:
                        current_page = cur_page
                        end_page = cur_page
                        idx += 1
                        continue
                    buf.append(cur.rstrip())
                    idx += 1
                    if cur.strip().endswith("$$"):
                        break
            text = "\n".join(buf).strip()
            blocks.append(
                _AtomicBlock(
                    text=text,
                    kind="formula",
                    indivisible=True,
                    chapter=chapter,
                    section_path=section_path,
                    page_start=start_page,
                    page_end=end_page,
                    token_count=max(1, token_counter(text)),
                )
            )
            continue

        # 3. Markdown Table (+ optional preceding caption + following Row Serialization)
        is_table_start = (
            stripped.startswith("|")
            and idx + 1 < total
            and _is_md_separator_line(lines[idx + 1])
        )
        is_captioned_table = False
        if BOLD_TABLE_CAPTION_RE.match(stripped):
            look = idx + 1
            while look < total and not lines[look].strip():
                look += 1
            if (
                look + 1 < total
                and lines[look].strip().startswith("|")
                and _is_md_separator_line(lines[look + 1])
            ):
                is_captioned_table = True

        if is_table_start or is_captioned_table:
            start_page = current_page
            end_page = current_page
            buf: list[str] = []
            if is_captioned_table:
                buf.append(stripped)
                idx += 1
                while idx < total and not lines[idx].strip():
                    idx += 1

            while idx < total:
                cur_stripped = lines[idx].strip()
                cur_page = _match_page_marker(cur_stripped)
                if cur_page is not None:
                    current_page = cur_page
                    end_page = cur_page
                    idx += 1
                    continue
                if cur_stripped.startswith("|"):
                    buf.append(cur_stripped)
                    idx += 1
                else:
                    break

            # Absorb immediately following Row Serialization block from M0-T06
            look = idx
            while look < total and not lines[look].strip():
                look += 1
            if look < total and lines[look].strip() == ROW_SERIALIZATION_HEADER:
                buf.append("")
                buf.append(ROW_SERIALIZATION_HEADER)
                idx = look + 1
                while idx < total:
                    cur_stripped = lines[idx].strip()
                    cur_page = _match_page_marker(cur_stripped)
                    if cur_page is not None:
                        current_page = cur_page
                        end_page = cur_page
                        idx += 1
                        continue
                    if cur_stripped.startswith("- "):
                        buf.append(cur_stripped)
                        idx += 1
                    else:
                        break

            text = "\n".join(buf).strip()
            blocks.append(
                _AtomicBlock(
                    text=text,
                    kind="table",
                    indivisible=True,
                    chapter=chapter,
                    section_path=section_path,
                    page_start=start_page,
                    page_end=end_page,
                    token_count=max(1, token_counter(text)),
                )
            )
            continue

        # 4. Regular prose / list paragraph
        start_page = current_page
        end_page = current_page
        para_lines: list[str] = []
        while idx < total:
            cur_stripped = lines[idx].strip()
            if not cur_stripped:
                idx += 1
                break
            cur_page = _match_page_marker(cur_stripped)
            if cur_page is not None:
                current_page = cur_page
                if start_page is None:
                    start_page = cur_page
                end_page = cur_page
                idx += 1
                continue
            if (
                HEADING_LINE_RE.match(cur_stripped)
                or cur_stripped.startswith("```")
                or cur_stripped.startswith("$$")
                or (
                    cur_stripped.startswith("|")
                    and idx + 1 < total
                    and _is_md_separator_line(lines[idx + 1])
                )
                or (
                    BOLD_TABLE_CAPTION_RE.match(cur_stripped)
                    and idx + 2 < total
                    and lines[idx + 1].strip().startswith("|")
                )
            ):
                break
            para_lines.append(cur_stripped)
            idx += 1

        text = "\n".join(para_lines).strip()
        if text:
            blocks.append(
                _AtomicBlock(
                    text=text,
                    kind="prose",
                    indivisible=False,
                    chapter=chapter,
                    section_path=section_path,
                    page_start=start_page,
                    page_end=end_page,
                    token_count=max(1, token_counter(text)),
                )
            )

    return blocks


def _split_oversized_prose(
    block: _AtomicBlock,
    *,
    max_tokens: int,
    overlap_tokens: int,
    token_counter: TokenCounter,
) -> list[_AtomicBlock]:
    """Split a large prose block on sentence boundaries (never splitting indivisible blocks)."""
    if block.indivisible or block.token_count <= max_tokens:
        return [block]

    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(block.text) if s.strip()]
    units: list[str] = []
    for sent in sentences:
        if token_counter(sent) <= max_tokens:
            units.append(sent)
        else:
            words = sent.split()
            cur_words: list[str] = []
            for word in words:
                candidate = " ".join([*cur_words, word])
                if cur_words and token_counter(candidate) > max_tokens:
                    units.append(" ".join(cur_words))
                    cur_words = [word]
                else:
                    cur_words.append(word)
            if cur_words:
                units.append(" ".join(cur_words))

    result: list[_AtomicBlock] = []
    current: list[str] = []
    current_tokens = 0

    for unit in units:
        u_tokens = max(1, token_counter(unit))
        if current and current_tokens + u_tokens > max_tokens:
            chunk_text = " ".join(current).strip()
            result.append(
                _AtomicBlock(
                    text=chunk_text,
                    kind=block.kind,
                    indivisible=False,
                    chapter=block.chapter,
                    section_path=block.section_path,
                    page_start=block.page_start,
                    page_end=block.page_end,
                    token_count=max(1, token_counter(chunk_text)),
                )
            )
            # Carry trailing overlap units
            overlap_buf: list[str] = []
            overlap_tok = 0
            if overlap_tokens > 0:
                for prev_unit in reversed(current):
                    pt = max(1, token_counter(prev_unit))
                    if overlap_buf and overlap_tok + pt > overlap_tokens:
                        break
                    if pt <= overlap_tokens:
                        overlap_buf.insert(0, prev_unit)
                        overlap_tok += pt
            current = [*overlap_buf, unit]
            current_tokens = sum(max(1, token_counter(x)) for x in current)
        else:
            current.append(unit)
            current_tokens += u_tokens

    if current:
        chunk_text = " ".join(current).strip()
        result.append(
            _AtomicBlock(
                text=chunk_text,
                kind=block.kind,
                indivisible=False,
                chapter=block.chapter,
                section_path=block.section_path,
                page_start=block.page_start,
                page_end=block.page_end,
                token_count=max(1, token_counter(chunk_text)),
            )
        )

    return result


def _merge_page_span(blocks: Sequence[_AtomicBlock]) -> tuple[int | None, int | None]:
    starts = [b.page_start for b in blocks if b.page_start is not None]
    ends = [b.page_end for b in blocks if b.page_end is not None]
    page_start = min(starts) if starts else None
    page_end = max(ends) if ends else page_start
    if page_start is not None and page_end is not None and page_end < page_start:
        page_end = page_start
    return page_start, page_end


def _pack_blocks(
    blocks: Sequence[_AtomicBlock],
    *,
    max_tokens: int,
    overlap_tokens: int,
    token_counter: TokenCounter,
    split_on_section_change: bool = False,
) -> list[list[_AtomicBlock]]:
    """Greedily pack atomic blocks into groups up to ``max_tokens`` with optional overlap."""
    expanded: list[_AtomicBlock] = []
    for block in blocks:
        if not block.indivisible and block.token_count > max_tokens:
            expanded.extend(
                _split_oversized_prose(
                    block,
                    max_tokens=max_tokens,
                    overlap_tokens=overlap_tokens,
                    token_counter=token_counter,
                )
            )
        else:
            expanded.append(block)

    groups: list[list[_AtomicBlock]] = []
    current: list[_AtomicBlock] = []
    current_tokens = 0

    for block in expanded:
        section_changed = (
            split_on_section_change
            and bool(current)
            and block.section_path != current[-1].section_path
        )
        would_overflow = bool(current) and (current_tokens + block.token_count > max_tokens)

        if section_changed or would_overflow:
            groups.append(current)
            overlap_blocks: list[_AtomicBlock] = []
            overlap_tok = 0
            if not section_changed and overlap_tokens > 0 and not block.indivisible:
                for prev in reversed(current):
                    if prev.indivisible:
                        break
                    if overlap_blocks and overlap_tok + prev.token_count > overlap_tokens:
                        break
                    if prev.token_count <= overlap_tokens:
                        overlap_blocks.insert(0, prev)
                        overlap_tok += prev.token_count
                    else:
                        break
            current = [*overlap_blocks, block]
            current_tokens = sum(b.token_count for b in current)
        else:
            current.append(block)
            current_tokens += block.token_count

    if current:
        groups.append(current)

    return groups


def _normalize_for_dedup(text: str) -> str:
    """Normalize body text (stripped of leading ``[Heading]`` prefix) for deduplication."""
    normalized = unicodedata.normalize("NFC", text).strip()
    lines = normalized.splitlines()
    if len(lines) > 1 and lines[0].startswith("[") and lines[0].endswith("]"):
        normalized = "\n".join(lines[1:]).strip()
    return re.sub(r"\s+", " ", normalized.lower()).strip()


def _build_shingles(normalized_text: str, shingle_size: int) -> frozenset[str]:
    words = WORD_RE.findall(normalized_text)
    if len(words) >= shingle_size:
        return frozenset(
            " ".join(words[i : i + shingle_size])
            for i in range(len(words) - shingle_size + 1)
        )
    compact = normalized_text.replace(" ", "")
    if len(compact) >= shingle_size:
        return frozenset(
            compact[i : i + shingle_size]
            for i in range(len(compact) - shingle_size + 1)
        )
    return frozenset({normalized_text}) if normalized_text else frozenset()


def _jaccard_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    union = len(left | right)
    if union == 0:
        return 0.0
    return len(left & right) / union


class ParentChildChunker:
    """Structure-aware Parent-Child Chunker with exact & near-duplicate filtering."""

    def __init__(
        self,
        config: ChunkerConfig | None = None,
        *,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self.config = config or ChunkerConfig()
        self.token_counter: TokenCounter = token_counter or estimate_token_count

    def _format_child_text(self, section_path: str, body: str) -> str:
        clean_body = body.strip()
        if not self.config.inject_heading_prefix or not section_path:
            return clean_body
        prefix = f"[{section_path}]"
        if clean_body.startswith(prefix):
            return clean_body
        return f"{prefix}\n{clean_body}"

    def chunk_document(
        self,
        markdown_text: str,
        *,
        doc_id: str,
        source_title: str,
        initial_page: int | None = None,
    ) -> ChunkingResult:
        """Chunk a single cleaned Markdown document into deduplicated Parent & Child chunks."""
        return self.chunk_documents(
            [
                {
                    "doc_id": doc_id,
                    "source_title": source_title,
                    "text": markdown_text,
                    "initial_page": initial_page,
                }
            ]
        )

    def chunk_documents(
        self,
        documents: Sequence[dict[str, Any]],
    ) -> ChunkingResult:
        """Chunk multiple documents with global exact & 5-gram near-duplicate filtering."""
        all_parents: list[ParentChunk] = []
        all_children: list[ChildChunk] = []
        doc_ids: list[str] = []

        seen_exact_hashes: set[str] = set()
        seen_shingles: list[frozenset[str]] = []
        exact_dups = 0
        near_dups = 0
        dropped_ids: list[str] = []

        for doc in documents:
            doc_id = str(doc["doc_id"]).strip()
            source_title = str(doc["source_title"]).strip()
            markdown_text = str(doc["text"])
            initial_page = doc.get("initial_page")
            doc_ids.append(doc_id)

            blocks = _parse_markdown_blocks(
                markdown_text,
                token_counter=self.token_counter,
                initial_page=initial_page,
            )
            if not blocks:
                continue

            parent_groups = _pack_blocks(
                blocks,
                max_tokens=self.config.parent_tokens,
                overlap_tokens=self.config.parent_overlap,
                token_counter=self.token_counter,
                split_on_section_change=False,
            )

            parent_counter = 0
            doc_global_child_order = 0

            for parent_blocks in parent_groups:
                parent_chapter = next((b.chapter for b in parent_blocks if b.chapter), "")
                parent_section = next(
                    (b.section_path for b in parent_blocks if b.section_path),
                    "",
                )
                parent_page_start, parent_page_end = _merge_page_span(parent_blocks)
                parent_body = "\n\n".join(b.text for b in parent_blocks).strip()
                if not parent_body:
                    continue

                tentative_parent_num = parent_counter + 1
                parent_id = f"{doc_id}::P{tentative_parent_num:04d}"

                # Reserve heading prefix token budget when packing children
                prefix_tokens = (
                    self.token_counter(f"[{parent_section}]\n")
                    if self.config.inject_heading_prefix and parent_section
                    else 0
                )
                effective_child_budget = max(32, self.config.child_tokens - prefix_tokens)
                effective_child_overlap = min(
                    self.config.child_overlap,
                    max(0, effective_child_budget - 1),
                )

                child_groups = _pack_blocks(
                    parent_blocks,
                    max_tokens=effective_child_budget,
                    overlap_tokens=effective_child_overlap,
                    token_counter=self.token_counter,
                    split_on_section_change=True,
                )

                surviving_children: list[ChildChunk] = []
                child_num = 0

                for raw_child_idx, child_blocks in enumerate(child_groups, start=1):
                    c_chapter = next(
                        (b.chapter for b in child_blocks if b.chapter),
                        parent_chapter,
                    )
                    c_section = next(
                        (b.section_path for b in child_blocks if b.section_path),
                        parent_section,
                    )
                    c_page_start, c_page_end = _merge_page_span(child_blocks)
                    if c_page_start is None:
                        c_page_start = parent_page_start
                    if c_page_end is None:
                        c_page_end = parent_page_end

                    body = "\n\n".join(b.text for b in child_blocks).strip()
                    if not body:
                        continue

                    final_text = self._format_child_text(c_section, body)
                    norm_body = _normalize_for_dedup(final_text)
                    body_hash = hashlib.sha256(norm_body.encode("utf-8")).hexdigest()
                    raw_candidate_id = f"{parent_id}::C{raw_child_idx:02d}"

                    if body_hash in seen_exact_hashes:
                        exact_dups += 1
                        dropped_ids.append(raw_candidate_id)
                        continue

                    shingles = _build_shingles(norm_body, self.config.dedup_shingle_size)
                    is_near_dup = any(
                        _jaccard_similarity(shingles, prev) >= self.config.near_duplicate_threshold
                        for prev in seen_shingles
                    )
                    if is_near_dup:
                        near_dups += 1
                        dropped_ids.append(raw_candidate_id)
                        continue

                    seen_exact_hashes.add(body_hash)
                    seen_shingles.append(shingles)

                    child_num += 1
                    chunk_id = f"{parent_id}::C{child_num:02d}"
                    meta = extract_chunk_metadata(
                        chunk_id=chunk_id,
                        parent_id=parent_id,
                        doc_id=doc_id,
                        source_title=source_title,
                        text=final_text,
                        chapter=c_chapter,
                        section_path=c_section,
                        page_start=c_page_start,
                        page_end=c_page_end,
                        index_version=self.config.index_version,
                    )

                    surviving_children.append(
                        ChildChunk(
                            chunk_id=chunk_id,
                            parent_id=parent_id,
                            doc_id=doc_id,
                            global_order=doc_global_child_order,
                            child_order=child_num,
                            source_title=source_title,
                            chapter=c_chapter,
                            section_path=c_section,
                            page_start=meta.page_start,
                            page_end=meta.page_end,
                            text=final_text,
                            token_count=max(1, self.token_counter(final_text)),
                            metadata=meta,
                        )
                    )
                    doc_global_child_order += 1

                if not surviving_children:
                    continue

                parent_counter += 1
                parent_text = (
                    f"[{parent_section}]\n{parent_body}"
                    if self.config.inject_heading_prefix and parent_section
                    else parent_body
                )
                parent_meta = extract_chunk_metadata(
                    chunk_id=parent_id,
                    parent_id=parent_id,
                    doc_id=doc_id,
                    source_title=source_title,
                    text=parent_text,
                    chapter=parent_chapter,
                    section_path=parent_section,
                    page_start=parent_page_start,
                    page_end=parent_page_end,
                    index_version=self.config.index_version,
                )
                all_parents.append(
                    ParentChunk(
                        parent_id=parent_id,
                        doc_id=doc_id,
                        parent_order=parent_counter,
                        source_title=source_title,
                        chapter=parent_chapter,
                        section_path=parent_section,
                        page_start=parent_meta.page_start,
                        page_end=parent_meta.page_end,
                        text=parent_text,
                        token_count=max(1, self.token_counter(parent_text)),
                        content_sha256=compute_content_sha256(parent_text),
                        metadata=parent_meta.model_dump(),
                    )
                )
                all_children.extend(surviving_children)

        return ChunkingResult(
            doc_ids=doc_ids,
            parents=all_parents,
            children=all_children,
            exact_duplicates_removed=exact_dups,
            near_duplicates_removed=near_dups,
            dropped_chunk_ids=dropped_ids,
        )
