"""SQLite Parent-Child DocStore with read-only runtime mode and SQL-injection safety.

Implements ``M2-T01`` storage for ``docs/RAG_DESIGN.md §2.2`` using Python stdlib
``sqlite3`` (0 external DB dependencies, 0 neural parameters):
- Tables: ``parents``, ``children``, ``chunk_error_codes`` (indexed),
  ``chunk_protocols`` (indexed), and ``manifest_meta``.
- 100% parameterized SQL queries (``?`` placeholders) preventing SQL injection.
- Read/write mode during offline index build and strict ``?mode=ro`` +
  ``PRAGMA query_only = ON`` during competition inference.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any

from src.contracts.models import RetrievedDocument
from src.ingestion.chunker import ChildChunk, ChunkingResult, ParentChunk
from src.ingestion.metadata import normalize_error_code, normalize_protocol

DOCSTORE_SCHEMA_VERSION = "1.0.0"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS parents (
    parent_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    parent_order INTEGER NOT NULL,
    source_title TEXT NOT NULL,
    chapter TEXT NOT NULL,
    section_path TEXT NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    content_sha256 TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS children (
    chunk_id TEXT PRIMARY KEY,
    parent_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    global_order INTEGER NOT NULL,
    child_order INTEGER NOT NULL,
    source_title TEXT NOT NULL,
    chapter TEXT NOT NULL,
    section_path TEXT NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    content_type TEXT NOT NULL,
    has_formula INTEGER NOT NULL,
    has_table INTEGER NOT NULL,
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    content_sha256 TEXT NOT NULL,
    index_version TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    FOREIGN KEY (parent_id) REFERENCES parents(parent_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chunk_error_codes (
    chunk_id TEXT NOT NULL,
    error_code TEXT NOT NULL,
    error_code_norm TEXT NOT NULL,
    PRIMARY KEY (chunk_id, error_code_norm),
    FOREIGN KEY (chunk_id) REFERENCES children(chunk_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chunk_protocols (
    chunk_id TEXT NOT NULL,
    protocol TEXT NOT NULL,
    protocol_norm TEXT NOT NULL,
    PRIMARY KEY (chunk_id, protocol_norm),
    FOREIGN KEY (chunk_id) REFERENCES children(chunk_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS manifest_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_parents_doc_order
    ON parents(doc_id, parent_order);
CREATE INDEX IF NOT EXISTS idx_children_parent_order
    ON children(parent_id, child_order);
CREATE INDEX IF NOT EXISTS idx_children_doc_global_order
    ON children(doc_id, global_order);
CREATE INDEX IF NOT EXISTS idx_chunk_error_codes_norm
    ON chunk_error_codes(error_code_norm);
CREATE INDEX IF NOT EXISTS idx_chunk_protocols_norm
    ON chunk_protocols(protocol_norm);
"""


def _row_to_retrieved_document(
    row: sqlite3.Row,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> RetrievedDocument:
    meta: dict[str, Any] = json.loads(row["metadata_json"])
    meta.setdefault("token_count", int(row["token_count"]))
    meta.setdefault("global_order", int(row["global_order"]))
    meta.setdefault("child_order", int(row["child_order"]))
    if extra_metadata:
        meta.update(extra_metadata)
    return RetrievedDocument(
        chunk_id=str(row["chunk_id"]),
        parent_id=str(row["parent_id"]),
        doc_id=str(row["doc_id"]),
        source_title=str(row["source_title"]),
        section_path=str(row["section_path"]),
        page_start=row["page_start"],
        page_end=row["page_end"],
        text=str(row["text"]),
        metadata=meta,
    )


def _row_to_parent_chunk(row: sqlite3.Row) -> ParentChunk:
    return ParentChunk(
        parent_id=str(row["parent_id"]),
        doc_id=str(row["doc_id"]),
        parent_order=int(row["parent_order"]),
        source_title=str(row["source_title"]),
        chapter=str(row["chapter"]),
        section_path=str(row["section_path"]),
        page_start=row["page_start"],
        page_end=row["page_end"],
        text=str(row["text"]),
        token_count=int(row["token_count"]),
        content_sha256=str(row["content_sha256"]),
        metadata=json.loads(row["metadata_json"]),
    )


class SQLiteDocStore:
    """Persistent Parent-Child document store backed by stdlib SQLite."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        read_only: bool = False,
        index_version: str = "idx-v1.0",
    ) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only
        self._lock = Lock()

        if read_only:
            if not self.db_path.is_file():
                raise FileNotFoundError(f"DocStore SQLite file not found: {self.db_path}")
            uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA query_only = ON;")
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._initialize_schema(index_version=index_version)

    @classmethod
    def open_readonly(cls, db_path: str | Path) -> SQLiteDocStore:
        """Open an existing frozen DocStore strictly in read-only mode (``?mode=ro``)."""
        return cls(db_path=db_path, read_only=True)

    def _ensure_writable(self) -> None:
        if self.read_only:
            raise PermissionError("SQLiteDocStore is opened in read-only mode (?mode=ro)")

    def _initialize_schema(self, *, index_version: str) -> None:
        self._conn.executescript(_SCHEMA_SQL)
        now_utc = datetime.now(UTC).isoformat()
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO manifest_meta(key, value) VALUES (?, ?)",
                ("schema_version", DOCSTORE_SCHEMA_VERSION),
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO manifest_meta(key, value) VALUES (?, ?)",
                ("index_version", index_version),
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO manifest_meta(key, value) VALUES (?, ?)",
                ("created_at_utc", now_utc),
            )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SQLiteDocStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Build-time write operations
    # ------------------------------------------------------------------

    def set_manifest_meta(self, key: str, value: str) -> None:
        """Upsert a manifest metadata key/value pair (build mode only)."""
        self._ensure_writable()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO manifest_meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def upsert_parents(self, parents: Sequence[ParentChunk]) -> int:
        """Insert or replace ParentChunk records atomically."""
        self._ensure_writable()
        rows = [
            (
                p.parent_id,
                p.doc_id,
                p.parent_order,
                p.source_title,
                p.chapter,
                p.section_path,
                p.page_start,
                p.page_end,
                p.text,
                p.token_count,
                p.content_sha256,
                json.dumps(p.metadata, ensure_ascii=False, sort_keys=True),
            )
            for p in parents
        ]
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO parents (
                    parent_id, doc_id, parent_order, source_title, chapter,
                    section_path, page_start, page_end, text, token_count,
                    content_sha256, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(parent_id) DO UPDATE SET
                    doc_id = excluded.doc_id,
                    parent_order = excluded.parent_order,
                    source_title = excluded.source_title,
                    chapter = excluded.chapter,
                    section_path = excluded.section_path,
                    page_start = excluded.page_start,
                    page_end = excluded.page_end,
                    text = excluded.text,
                    token_count = excluded.token_count,
                    content_sha256 = excluded.content_sha256,
                    metadata_json = excluded.metadata_json
                """,
                rows,
            )
        return len(rows)

    def upsert_children(self, children: Sequence[ChildChunk]) -> int:
        """Insert or replace ChildChunk records and their indexed metadata lookup tables."""
        self._ensure_writable()
        child_rows: list[tuple[Any, ...]] = []
        error_rows: list[tuple[str, str, str]] = []
        protocol_rows: list[tuple[str, str, str]] = []
        child_ids: list[tuple[str]] = []

        for c in children:
            meta_dict = c.metadata.model_dump()
            child_rows.append(
                (
                    c.chunk_id,
                    c.parent_id,
                    c.doc_id,
                    c.global_order,
                    c.child_order,
                    c.source_title,
                    c.chapter,
                    c.section_path,
                    c.page_start,
                    c.page_end,
                    c.metadata.content_type,
                    int(c.metadata.has_formula),
                    int(c.metadata.has_table),
                    c.text,
                    c.token_count,
                    c.metadata.content_sha256,
                    c.metadata.index_version,
                    json.dumps(meta_dict, ensure_ascii=False, sort_keys=True),
                )
            )
            child_ids.append((c.chunk_id,))
            for code in c.metadata.error_codes:
                error_rows.append((c.chunk_id, code, normalize_error_code(code)))
            for proto in c.metadata.protocols:
                protocol_rows.append((c.chunk_id, proto, normalize_protocol(proto)))

        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO children (
                    chunk_id, parent_id, doc_id, global_order, child_order,
                    source_title, chapter, section_path, page_start, page_end,
                    content_type, has_formula, has_table, text, token_count,
                    content_sha256, index_version, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    parent_id = excluded.parent_id,
                    doc_id = excluded.doc_id,
                    global_order = excluded.global_order,
                    child_order = excluded.child_order,
                    source_title = excluded.source_title,
                    chapter = excluded.chapter,
                    section_path = excluded.section_path,
                    page_start = excluded.page_start,
                    page_end = excluded.page_end,
                    content_type = excluded.content_type,
                    has_formula = excluded.has_formula,
                    has_table = excluded.has_table,
                    text = excluded.text,
                    token_count = excluded.token_count,
                    content_sha256 = excluded.content_sha256,
                    index_version = excluded.index_version,
                    metadata_json = excluded.metadata_json
                """,
                child_rows,
            )
            if child_ids:
                self._conn.executemany(
                    "DELETE FROM chunk_error_codes WHERE chunk_id = ?",
                    child_ids,
                )
                self._conn.executemany(
                    "DELETE FROM chunk_protocols WHERE chunk_id = ?",
                    child_ids,
                )
            if error_rows:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO chunk_error_codes "
                    "(chunk_id, error_code, error_code_norm) VALUES (?, ?, ?)",
                    error_rows,
                )
            if protocol_rows:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO chunk_protocols "
                    "(chunk_id, protocol, protocol_norm) VALUES (?, ?, ?)",
                    protocol_rows,
                )
        return len(child_rows)

    def write_chunking_result(
        self,
        result: ChunkingResult,
        *,
        index_version: str | None = None,
    ) -> dict[str, int]:
        """Persist a full ``ChunkingResult`` and update manifest counters."""
        self._ensure_writable()
        p_count = self.upsert_parents(result.parents)
        c_count = self.upsert_children(result.children)
        if index_version:
            self.set_manifest_meta("index_version", index_version)
        counts = self.count_chunks()
        self.set_manifest_meta("parent_count", str(counts["parents"]))
        self.set_manifest_meta("child_count", str(counts["children"]))
        self.set_manifest_meta("updated_at_utc", datetime.now(UTC).isoformat())
        return {"parents_written": p_count, "children_written": c_count}

    def finalize_readonly_artifact(self) -> None:
        """Checkpoint WAL and switch to DELETE journal mode for portable read-only mounting."""
        self._ensure_writable()
        with self._lock:
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            self._conn.execute("PRAGMA journal_mode = DELETE;")

    # ------------------------------------------------------------------
    # Read-only runtime query operations (100% parameterized SQL)
    # ------------------------------------------------------------------

    def _fetchone(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def _fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def get_manifest_meta(self, key: str | None = None) -> str | dict[str, str] | None:
        """Read a single manifest metadata key or all manifest metadata entries."""
        if key is not None:
            row = self._fetchone(
                "SELECT value FROM manifest_meta WHERE key = ?",
                (key,),
            )
            return str(row["value"]) if row is not None else None
        rows = self._fetchall(
            "SELECT key, value FROM manifest_meta ORDER BY key ASC"
        )
        return {str(r["key"]): str(r["value"]) for r in rows}

    def count_chunks(self) -> dict[str, int]:
        """Return total row counts for parents, children, error codes, and protocols."""
        p_row = self._fetchone("SELECT COUNT(*) AS n FROM parents")
        c_row = self._fetchone("SELECT COUNT(*) AS n FROM children")
        e_row = self._fetchone("SELECT COUNT(*) AS n FROM chunk_error_codes")
        pr_row = self._fetchone("SELECT COUNT(*) AS n FROM chunk_protocols")
        assert p_row is not None and c_row is not None and e_row is not None and pr_row is not None
        return {
            "parents": int(p_row["n"]),
            "children": int(c_row["n"]),
            "error_code_links": int(e_row["n"]),
            "protocol_links": int(pr_row["n"]),
        }

    def get_child(self, chunk_id: str) -> RetrievedDocument | None:
        """Fetch a single child chunk by exact ``chunk_id``."""
        row = self._fetchone(
            "SELECT * FROM children WHERE chunk_id = ?",
            (chunk_id,),
        )
        return _row_to_retrieved_document(row) if row is not None else None

    def get_parent(self, parent_id: str) -> ParentChunk | None:
        """Fetch a single parent chunk by exact ``parent_id``."""
        row = self._fetchone(
            "SELECT * FROM parents WHERE parent_id = ?",
            (parent_id,),
        )
        return _row_to_parent_chunk(row) if row is not None else None

    def get_children_for_parent(self, parent_id: str) -> list[RetrievedDocument]:
        """Fetch all child chunks belonging to a ``parent_id`` in reading order."""
        rows = self._fetchall(
            "SELECT * FROM children WHERE parent_id = ? ORDER BY child_order ASC",
            (parent_id,),
        )
        return [_row_to_retrieved_document(r) for r in rows]

    def get_neighbors(
        self,
        chunk_id: str,
        *,
        window: int = 1,
        include_self: bool = True,
    ) -> list[RetrievedDocument]:
        """Return contiguous neighboring chunks within ``±window`` inside the same document."""
        if window < 0:
            raise ValueError(f"window must be >= 0, got {window}")

        anchor = self._fetchone(
            "SELECT doc_id, global_order FROM children WHERE chunk_id = ?",
            (chunk_id,),
        )
        if anchor is None:
            return []

        doc_id = str(anchor["doc_id"])
        order = int(anchor["global_order"])
        low = order - window
        high = order + window

        if include_self:
            rows = self._fetchall(
                """
                SELECT * FROM children
                WHERE doc_id = ? AND global_order BETWEEN ? AND ?
                ORDER BY global_order ASC
                """,
                (doc_id, low, high),
            )
        else:
            rows = self._fetchall(
                """
                SELECT * FROM children
                WHERE doc_id = ? AND global_order BETWEEN ? AND ? AND chunk_id != ?
                ORDER BY global_order ASC
                """,
                (doc_id, low, high, chunk_id),
            )

        return [_row_to_retrieved_document(r) for r in rows]

    def iter_all_children(self) -> list[RetrievedDocument]:
        """Return all child chunks ordered deterministically by ``(doc_id, global_order)``."""
        rows = self._fetchall(
            "SELECT * FROM children ORDER BY doc_id ASC, global_order ASC"
        )
        return [_row_to_retrieved_document(r) for r in rows]

    def filter_by_metadata(
        self,
        *,
        error_codes: Sequence[str] | None = None,
        protocols: Sequence[str] | None = None,
        doc_id: str | None = None,
        has_table: bool | None = None,
        has_formula: bool | None = None,
        limit: int = 15,
    ) -> list[RetrievedDocument]:
        """Filter chunks deterministically by exact normalized error codes & protocols.

        Uses 100% parameterized SQL queries (``?`` placeholders) to guarantee immunity
        against SQL injection. Ranks matching chunks by total distinct metadata matches
        descending, breaking ties deterministically by ``(doc_id, global_order)``.
        """
        if limit <= 0:
            return []

        norm_errors = sorted(
            {normalize_error_code(code) for code in (error_codes or ()) if code and code.strip()}
        )
        norm_protocols = sorted(
            {normalize_protocol(proto) for proto in (protocols or ()) if proto and proto.strip()}
        )

        # If caller explicitly supplied empty filter lists and no scalar filters, return []
        if (
            not norm_errors
            and not norm_protocols
            and doc_id is None
            and has_table is None
            and has_formula is None
        ):
            return []

        score_parts: list[str] = []
        match_clauses: list[str] = []
        score_params: list[Any] = []
        filter_params: list[Any] = []

        if norm_errors:
            err_placeholders = ",".join("?" for _ in norm_errors)
            score_parts.append(
                f"(SELECT COUNT(*) FROM chunk_error_codes ce "
                f"WHERE ce.chunk_id = c.chunk_id AND ce.error_code_norm IN ({err_placeholders}))"
            )
            score_params.extend(norm_errors)
            match_clauses.append(
                f"EXISTS (SELECT 1 FROM chunk_error_codes ce "
                f"WHERE ce.chunk_id = c.chunk_id AND ce.error_code_norm IN ({err_placeholders}))"
            )
            filter_params.extend(norm_errors)

        if norm_protocols:
            proto_placeholders = ",".join("?" for _ in norm_protocols)
            score_parts.append(
                f"(SELECT COUNT(*) FROM chunk_protocols cp "
                f"WHERE cp.chunk_id = c.chunk_id AND cp.protocol_norm IN ({proto_placeholders}))"
            )
            score_params.extend(norm_protocols)
            match_clauses.append(
                f"EXISTS (SELECT 1 FROM chunk_protocols cp "
                f"WHERE cp.chunk_id = c.chunk_id AND cp.protocol_norm IN ({proto_placeholders}))"
            )
            filter_params.extend(norm_protocols)

        score_expr = " + ".join(score_parts) if score_parts else "0"
        where_clauses: list[str] = []
        where_params: list[Any] = []

        if match_clauses:
            # Match chunks hitting any requested error code or protocol, ranked by match count
            where_clauses.append("(" + " OR ".join(match_clauses) + ")")
            where_params.extend(filter_params)

        if doc_id is not None:
            where_clauses.append("c.doc_id = ?")
            where_params.append(doc_id)
        if has_table is not None:
            where_clauses.append("c.has_table = ?")
            where_params.append(int(has_table))
        if has_formula is not None:
            where_clauses.append("c.has_formula = ?")
            where_params.append(int(has_formula))

        where_sql = " AND ".join(where_clauses)
        sql = (
            f"SELECT c.*, ({score_expr}) AS match_score "
            f"FROM children c "
            f"WHERE {where_sql} "
            f"ORDER BY match_score DESC, c.doc_id ASC, c.global_order ASC "
            f"LIMIT ?"
        )
        params: list[Any] = [*score_params, *where_params, limit]
        rows = self._fetchall(sql, params)
        return [
            _row_to_retrieved_document(r, extra_metadata={"match_score": int(r["match_score"])})
            for r in rows
        ]
