"""Offline Frozen Index Builder for PC-TAARAG (DocStore + BM25 + FAISS + SHA256SUMS).

Implements ``M2-T03`` (``docs/TECHNICAL_DESIGN_DOCUMENT.md §5.3``):
- Validates corpus source paths and strictly refuses to index ``splits/`` or QA files
  (``FR-015``, ``CON-006``).
- Chunks clean Markdown corpus files via ``ParentChildChunker`` (``M2-T01``).
- Runs an automatic anti-leakage gate against ``val_holdout.jsonl`` when provided,
  aborting index creation if any exact or 5-gram overlap violation is detected.
- Builds and freezes ``docstore.sqlite`` (read-only ready), ``bm25.json.gz`` (``M2-T02``),
  ``faiss.index`` + ``faiss_id_map.json`` (``M2-T03``), ``index_meta.json``, and
  ``SHA256SUMS``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.check_leakage import (
    DEFAULT_NGRAM_THRESHOLD,
    build_text_record,
    check_leakage,
    load_text_records,
)

from src.ingestion.chunker import ChunkerConfig, ParentChildChunker
from src.ingestion.docstore import SQLiteDocStore
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import BGEM3LocalEncoder, FAISSDenseRetriever, TextEncoder

ALLOWED_CORPUS_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt"})
FORBIDDEN_PATH_PARTS: frozenset[str] = frozenset(
    {
        "splits",
        "val_holdout",
        "validation_synthetic_v3",
        "dev_tuning",
        "public_set",
        "private_test",
    }
)
FORBIDDEN_QA_FILENAME_RE = re.compile(
    r"(?:val_holdout|validation_100|dev_tuning|public_set|private_test|train_sft|qa_pairs|questions)",
    flags=re.IGNORECASE,
)
DOC_ID_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk_size):
            hasher.update(block)
    return hasher.hexdigest()


def validate_corpus_source_path(corpus_dir: Path) -> list[Path]:
    """Validate corpus directory against forbidden QA/split paths and list clean corpus files."""
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus path not found: {corpus_dir}")

    parts_lower = {part.lower() for part in corpus_dir.resolve().parts}
    forbidden_hit = parts_lower & FORBIDDEN_PATH_PARTS
    if forbidden_hit:
        raise ValueError(
            f"Refusing to index forbidden split/QA path {corpus_dir} "
            f"(matched restricted segment: {sorted(forbidden_hit)}) — CON-006 / FR-015."
        )

    candidates = [corpus_dir] if corpus_dir.is_file() else sorted(corpus_dir.rglob("*"))
    corpus_files: list[Path] = []

    for path in candidates:
        if not path.is_file():
            continue
        rel_parts = (
            {p.lower() for p in path.relative_to(corpus_dir).parts}
            if corpus_dir.is_dir()
            else {path.name.lower()}
        )
        if rel_parts & FORBIDDEN_PATH_PARTS:
            raise ValueError(
                f"Refusing to index forbidden split/QA file inside corpus: {path} (CON-006)"
            )
        if path.suffix.lower() == ".jsonl" or FORBIDDEN_QA_FILENAME_RE.search(path.name):
            raise ValueError(
                f"Refusing to index potential QA/benchmark file {path} into RAG corpus (CON-006)"
            )
        # Skip raw OCR snapshots and auxiliary metadata JSON files
        if path.name.endswith(".raw_ocr.md") or path.suffix.lower() == ".json":
            continue
        if path.suffix.lower() in ALLOWED_CORPUS_EXTENSIONS:
            corpus_files.append(path)

    if not corpus_files:
        raise ValueError(f"No eligible clean corpus files (.md/.txt) found under {corpus_dir}")
    return corpus_files


def _derive_doc_id(file_path: Path) -> str:
    stem = file_path.stem
    if stem.upper().startswith("DOC-"):
        return stem
    slug = DOC_ID_SLUG_RE.sub("-", stem).strip("-").upper()
    return f"DOC-{slug or 'CORPUS'}-v1.0"


def _load_corpus_manifest_map(corpus_dir: Path) -> dict[str, dict[str, str]]:
    """Read optional ``corpus_manifest.json`` from M0-T06 for canonical doc_id/source_title."""
    manifest_path = corpus_dir / "corpus_manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}

    mapping: dict[str, dict[str, str]] = {}
    entries = raw.get("documents", []) if isinstance(raw, dict) else []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        clean_file = str(entry.get("clean_markdown_path") or entry.get("output_file") or "")
        if clean_file:
            key = Path(clean_file).name
            mapping[key] = {
                "doc_id": str(entry.get("doc_id") or ""),
                "source_title": str(entry.get("source_title") or ""),
            }
    return mapping


def write_sha256sums(output_dir: Path, artifact_files: Sequence[Path]) -> Path:
    """Write standard ``SHA256SUMS`` manifest covering all frozen index artifacts."""
    sums_path = output_dir / "SHA256SUMS"
    lines: list[str] = []
    for artifact in sorted(artifact_files, key=lambda p: p.name):
        rel = artifact.relative_to(output_dir).as_posix()
        digest = sha256_file(artifact)
        lines.append(f"{digest}  {rel}")
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums_path


REQUIRED_INDEX_CORE_FILES: tuple[str, ...] = (
    "docstore.sqlite",
    "faiss.index",
    "faiss_id_map.json",
    "index_meta.json",
)


def verify_index_sha256sums(
    index_dir: str | Path,
    *,
    require_complete: bool = False,
) -> dict[str, Any]:
    """Verify every frozen artifact listed in ``SHA256SUMS`` against its SHA-256 digest.

    When ``require_complete=True`` (mandatory in competition boot & OFF-S3/S4 per S2-02),
    also verifies that ``SHA256SUMS`` covers all required frozen index artifacts
    (``docstore.sqlite``, ``faiss.index``, ``faiss_id_map.json``, ``index_meta.json``,
    plus ``bm25.json.gz`` when BM25 is enabled or present).
    """
    root = Path(index_dir)
    sums_path = root / "SHA256SUMS"
    if not sums_path.is_file():
        raise FileNotFoundError(f"SHA256SUMS manifest not found in {root}")

    verified: list[str] = []
    missing: list[str] = []
    mismatches: list[dict[str, str]] = []
    listed_names: set[str] = set()

    for line_no, raw_line in enumerate(
        sums_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS entry at line {line_no}: {raw_line!r}")
        expected_hash, rel_name = parts[0].lower(), parts[1].strip().lstrip("*")
        listed_names.add(rel_name)
        target = root / rel_name
        if not target.is_file():
            missing.append(rel_name)
            continue
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            mismatches.append(
                {
                    "file": rel_name,
                    "expected_sha256": expected_hash,
                    "actual_sha256": actual_hash,
                }
            )
        else:
            verified.append(rel_name)

    missing_from_manifest: list[str] = []
    if require_complete:
        required = list(REQUIRED_INDEX_CORE_FILES)
        bm25_expected = (root / "bm25.json.gz").is_file()
        meta_path = root / "index_meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("bm25_enabled", True):
                    bm25_expected = True
            except Exception:  # noqa: BLE001
                bm25_expected = True
        if bm25_expected:
            required.append("bm25.json.gz")
        missing_from_manifest = sorted(name for name in required if name not in listed_names)

    return {
        "passed": (
            not missing
            and not mismatches
            and not missing_from_manifest
            and len(verified) > 0
        ),
        "verified_files": verified,
        "missing_files": missing,
        "missing_from_manifest": missing_from_manifest,
        "mismatches": mismatches,
    }


def build_frozen_index(
    *,
    corpus_dir: str | Path,
    output_dir: str | Path,
    encoder: TextEncoder,
    chunker_config: ChunkerConfig | None = None,
    val_holdout_path: str | Path | None = None,
    leakage_ngram_threshold: float = DEFAULT_NGRAM_THRESHOLD,
    build_bm25: bool = True,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
    batch_size: int = 16,
    index_version: str | None = None,
) -> dict[str, Any]:
    """Build and freeze DocStore, BM25, FAISS ``IndexFlatIP``, metadata, and ``SHA256SUMS``."""
    corpus_root = Path(corpus_dir)
    out_root = Path(output_dir)

    corpus_files = validate_corpus_source_path(corpus_root)
    manifest_map = _load_corpus_manifest_map(corpus_root) if corpus_root.is_dir() else {}

    cfg = chunker_config or ChunkerConfig()
    effective_version = index_version or cfg.index_version
    if cfg.index_version != effective_version:
        cfg = cfg.model_copy(update={"index_version": effective_version})

    documents_input: list[dict[str, Any]] = []
    for file_path in corpus_files:
        meta_hint = manifest_map.get(file_path.name, {})
        doc_id = meta_hint.get("doc_id") or _derive_doc_id(file_path)
        source_title = meta_hint.get("source_title") or file_path.stem.replace("_", " ")
        documents_input.append(
            {
                "doc_id": doc_id,
                "source_title": source_title,
                "text": file_path.read_text(encoding="utf-8"),
            }
        )

    chunker = ParentChildChunker(config=cfg)
    chunking_result = chunker.chunk_documents(documents_input)
    if not chunking_result.children:
        raise ValueError(f"Chunker produced 0 chunks from corpus under {corpus_root}")

    # Optional anti-leakage gate before writing any frozen index artifacts (FR-015, CON-006)
    leakage_summary: dict[str, Any] = {"checked": False, "passed": True, "leakage_count": 0}
    if val_holdout_path is not None:
        val_path = Path(val_holdout_path)
        val_records = load_text_records(val_path, source_label="val_holdout")
        chunk_records = [
            build_text_record(
                record_id=child.chunk_id,
                source=f"chunk:{child.doc_id}",
                question_text=child.text,
                full_text=child.text,
            )
            for child in chunking_result.children
        ]
        report = check_leakage(
            val_records,
            chunk_records,
            ngram_threshold=leakage_ngram_threshold,
        )
        leakage_summary = {
            "checked": True,
            "val_holdout_path": str(val_path),
            "passed": bool(report["passed"]),
            "leakage_count": int(report["leakage_count"]),
            "exact_match_count": int(report["exact_match_count"]),
            "ngram_match_count": int(report["ngram_match_count"]),
        }
        if not report["passed"]:
            raise ValueError(
                f"Anti-leakage gate FAILED: detected {report['leakage_count']} leakage "
                f"violation(s) between corpus chunks and {val_path} (CON-006)."
            )

    out_root.mkdir(parents=True, exist_ok=True)
    frozen_artifacts: list[Path] = []

    # 1. SQLite DocStore
    docstore_path = out_root / "docstore.sqlite"
    if docstore_path.exists():
        docstore_path.unlink()
    with SQLiteDocStore(docstore_path, read_only=False, index_version=effective_version) as store:
        store.write_chunking_result(chunking_result, index_version=effective_version)
        store.set_manifest_meta("chunker_config_json", cfg.model_dump_json())
        store.finalize_readonly_artifact()
    frozen_artifacts.append(docstore_path)

    # 2. BM25 Sparse Index (M2-T02)
    bm25_path: Path | None = None
    if build_bm25:
        bm25_retriever = BM25Retriever(k1=bm25_k1, b=bm25_b).build(chunking_result.children)
        bm25_path = bm25_retriever.save(out_root / "bm25.json.gz")
        frozen_artifacts.append(bm25_path)

    # 3. FAISS IndexFlatIP Dense Index (M2-T03)
    dense_retriever = FAISSDenseRetriever(
        embedding_dim=encoder.embedding_dim,
        encoder=encoder,
    ).build(chunking_result.children, encoder=encoder, batch_size=batch_size)
    faiss_paths = dense_retriever.save(out_root, include_documents=False)
    frozen_artifacts.extend([faiss_paths["faiss_index"], faiss_paths["faiss_id_map"]])

    # 4. Index metadata manifest
    meta_path = out_root / "index_meta.json"
    inferred_emb_model = getattr(encoder, "model_name", None)
    if not inferred_emb_model:
        inferred_emb_model = (
            "intfloat/multilingual-e5-base"
            if dense_retriever.embedding_dim == 768
            else "BAAI/bge-m3"
        )
    index_meta: dict[str, Any] = {
        "index_version": effective_version,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "corpus_files": [p.name for p in corpus_files],
        "doc_ids": chunking_result.doc_ids,
        "parent_count": len(chunking_result.parents),
        "child_count": len(chunking_result.children),
        "exact_duplicates_removed": chunking_result.exact_duplicates_removed,
        "near_duplicates_removed": chunking_result.near_duplicates_removed,
        "embedding_model": str(inferred_emb_model),
        "embedding_dim": dense_retriever.embedding_dim,
        "faiss_index_type": "IndexFlatIP",
        "bm25_enabled": build_bm25,
        "bm25_params": {"k1": bm25_k1, "b": bm25_b} if build_bm25 else None,
        "chunker_config": cfg.model_dump(),
        "leakage_check": leakage_summary,
    }
    meta_path.write_text(
        json.dumps(index_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    frozen_artifacts.append(meta_path)

    # 5. SHA256SUMS integrity manifest
    sums_path = write_sha256sums(out_root, frozen_artifacts)
    verification = verify_index_sha256sums(out_root)
    if not verification["passed"]:
        raise RuntimeError(f"Post-build SHA256SUMS verification failed: {verification}")

    return {
        **index_meta,
        "output_dir": str(out_root),
        "artifacts": {
            "docstore": str(docstore_path),
            "bm25": str(bm25_path) if bm25_path is not None else None,
            "faiss_index": str(faiss_paths["faiss_index"]),
            "faiss_id_map": str(faiss_paths["faiss_id_map"]),
            "index_meta": str(meta_path),
            "sha256sums": str(sums_path),
        },
        "sha256_verification": verification,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for offline frozen index construction."""
    parser = argparse.ArgumentParser(
        description=(
            "Build and freeze PC-TAARAG offline retrieval artifacts "
            "(docstore.sqlite, bm25.json.gz, faiss.index, SHA256SUMS)."
        )
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=Path("data/corpus_clean"),
        help="Directory containing cleaned Markdown corpus documents (default: data/corpus_clean).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/frozen_index"),
        help="Output directory for frozen retrieval index artifacts.",
    )
    parser.add_argument(
        "--bge-model-path",
        type=Path,
        default=Path("frozen_models/bge-m3"),
        help="Local path to frozen BAAI/bge-m3 directory (local_files_only=True).",
    )
    parser.add_argument(
        "--val-holdout",
        type=Path,
        default=None,
        help="Optional locked val_holdout.jsonl path to enforce anti-leakage before freezing.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device for BGE-M3 encoding ('cuda' or 'cpu', default: cpu).",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Enable FP16 inference when encoding on CUDA.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Encoding batch size for BGE-M3 (default: 16).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=1024,
        help="Maximum tokenizer sequence length for BGE-M3 chunk encoding (default: 1024).",
    )
    parser.add_argument(
        "--parent-tokens",
        type=int,
        default=1000,
        help="Target parent chunk token budget (default: 1000).",
    )
    parser.add_argument(
        "--parent-overlap",
        type=int,
        default=120,
        help="Parent chunk token overlap (default: 120).",
    )
    parser.add_argument(
        "--child-tokens",
        type=int,
        default=320,
        help="Target child chunk token budget (default: 320).",
    )
    parser.add_argument(
        "--child-overlap",
        type=int,
        default=60,
        help="Child chunk token overlap (default: 60).",
    )
    parser.add_argument(
        "--index-version",
        type=str,
        default="idx-v1.0",
        help="Frozen index version identifier (default: idx-v1.0).",
    )
    parser.add_argument(
        "--no-bm25",
        action="store_true",
        help="Skip BM25 index build step.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify SHA256SUMS of an existing frozen index directory and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on success and 1 on any error or compliance failure."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.verify_only:
            verification = verify_index_sha256sums(args.output_dir)
            print(json.dumps(verification, indent=2, ensure_ascii=False))
            return 0 if verification["passed"] else 1

        encoder = BGEM3LocalEncoder(
            model_path=args.bge_model_path,
            device=args.device,
            use_fp16=args.fp16,
            max_length=args.max_length,
            lazy_load=False,
        )
        cfg = ChunkerConfig(
            parent_tokens=args.parent_tokens,
            parent_overlap=args.parent_overlap,
            child_tokens=args.child_tokens,
            child_overlap=args.child_overlap,
            index_version=args.index_version,
        )
        summary = build_frozen_index(
            corpus_dir=args.corpus_dir,
            output_dir=args.output_dir,
            encoder=encoder,
            chunker_config=cfg,
            val_holdout_path=args.val_holdout,
            build_bm25=not args.no_bm25,
            batch_size=args.batch_size,
            index_version=args.index_version,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[BUILD_INDEX ERROR] {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
