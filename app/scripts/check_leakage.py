#!/usr/bin/env python3
"""Multi-layer anti-leakage verification gate for PC-TAARAG (FR-015, CON-006).

Detects leakage between ``val_holdout.jsonl`` and any development/training/corpus
sources across three independent layers:
  1. Exact normalized SHA-256 (Unicode NFC, punctuation-stripped, whitespace-collapsed)
  2. 5-gram Jaccard similarity (> 0.40 by default)
  3. Optional dense cosine similarity (> 0.88 by default, when --embeddings is given)

Exits with code 0 when zero leakage is detected, and code 1 on any violation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_NGRAM_SIZE = 5
DEFAULT_NGRAM_THRESHOLD = 0.40
DEFAULT_COSINE_THRESHOLD = 0.88
WHITESPACE_RE = re.compile(r"\s+")
MINHASH_PRIME = (1 << 61) - 1
MINHASH_NUM_PERM = 128


@dataclass(frozen=True)
class TextRecord:
    """Canonical text record extracted from a question JSONL or corpus source."""

    record_id: str
    source: str
    question_text: str
    full_text: str
    normalized_question: str
    normalized_full: str
    question_sha256: str
    full_sha256: str
    question_ngrams: frozenset[tuple[str, ...]]
    full_ngrams: frozenset[tuple[str, ...]]


def normalize_text(text: str) -> str:
    """Normalize Vietnamese/English text via Unicode NFC, lowercasing, and punctuation cleanup."""
    nfc = unicodedata.normalize("NFC", text).lower()
    cleaned_chars = [
        " " if unicodedata.category(ch).startswith(("P", "S")) else ch for ch in nfc
    ]
    return WHITESPACE_RE.sub(" ", "".join(cleaned_chars)).strip()


def normalized_sha256(text: str) -> str:
    """Return SHA-256 hex digest of normalized text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def extract_word_ngrams(
    normalized_text: str,
    n: int = DEFAULT_NGRAM_SIZE,
) -> frozenset[tuple[str, ...]]:
    """Extract word n-gram set from normalized text (gracefully handles short texts < n words)."""
    tokens = normalized_text.split()
    if not tokens:
        return frozenset()
    if len(tokens) < n:
        return frozenset({tuple(tokens)})
    return frozenset(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def jaccard_similarity(
    left: frozenset[tuple[str, ...]],
    right: frozenset[tuple[str, ...]],
) -> float:
    """Compute exact Jaccard similarity between two n-gram sets."""
    if not left or not right:
        return 0.0
    union_size = len(left | right)
    if union_size == 0:
        return 0.0
    return len(left & right) / union_size


def _build_minhash_coefficients(
    num_perm: int = MINHASH_NUM_PERM,
    seed: int = 42,
) -> tuple[tuple[int, int], ...]:
    """Generate deterministic linear hash coefficients (a, b) mod MINHASH_PRIME."""
    coeffs: list[tuple[int, int]] = []
    for idx in range(num_perm):
        digest_a = hashlib.sha256(f"mh-a-{seed}-{idx}".encode()).digest()
        digest_b = hashlib.sha256(f"mh-b-{seed}-{idx}".encode()).digest()
        a = (int.from_bytes(digest_a[:8], "big") % (MINHASH_PRIME - 1)) + 1
        b = int.from_bytes(digest_b[:8], "big") % MINHASH_PRIME
        coeffs.append((a, b))
    return tuple(coeffs)


DEFAULT_MINHASH_COEFFS = _build_minhash_coefficients()


def minhash_signature(
    shingles: frozenset[tuple[str, ...]],
    coeffs: tuple[tuple[int, int], ...] = DEFAULT_MINHASH_COEFFS,
) -> tuple[int, ...]:
    """Compute a deterministic MinHash signature over a set of token shingles."""
    if not shingles:
        return tuple(MINHASH_PRIME for _ in coeffs)
    hashed_shingles = [
        int.from_bytes(
            hashlib.sha256(" ".join(shingle).encode("utf-8")).digest()[:8],
            "big",
        )
        % MINHASH_PRIME
        for shingle in shingles
    ]
    return tuple(
        min((a * val + b) % MINHASH_PRIME for val in hashed_shingles)
        for a, b in coeffs
    )


def minhash_jaccard(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    """Estimate Jaccard similarity from two equal-length MinHash signatures."""
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    matches = sum(1 for x, y in zip(sig_a, sig_b, strict=True) if x == y)
    return matches / len(sig_a)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two numeric vectors using pure stdlib."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError("Embedding vectors must be non-empty and share the same dimension")
    dot = sum(float(x) * float(y) for x, y in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(float(x) * float(x) for x in vec_a))
    norm_b = math.sqrt(sum(float(y) * float(y) for y in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _extract_record_texts(item: dict[str, Any], fallback_id: str) -> tuple[str, str, str]:
    """Extract (record_id, question_or_primary_text, full_text) from a JSON object."""
    record_id = str(
        item.get("question_id")
        or item.get("sample_id")
        or item.get("chunk_id")
        or item.get("id")
        or fallback_id
    )
    if "question_text" in item:
        q_text = str(item["question_text"])
        options = item.get("options", [])
        option_parts: list[str] = []
        if isinstance(options, list):
            for opt in options:
                if isinstance(opt, dict):
                    option_parts.append(str(opt.get("text", "")))
                else:
                    option_parts.append(str(opt))
        elif isinstance(options, dict):
            option_parts.extend(str(v) for v in options.values())
        full_text = " ".join([q_text, *option_parts]).strip()
        return record_id, q_text, full_text

    if "messages" in item and isinstance(item["messages"], list):
        user_turns = [
            str(msg.get("content", ""))
            for msg in item["messages"]
            if isinstance(msg, dict) and msg.get("role") == "user"
        ]
        joined = " ".join(user_turns).strip()
        return record_id, joined, joined

    body = str(item.get("text") or item.get("content") or "")
    return record_id, body, body


def build_text_record(
    record_id: str,
    source: str,
    question_text: str,
    full_text: str,
    ngram_size: int = DEFAULT_NGRAM_SIZE,
) -> TextRecord:
    """Create a normalized, n-gram-indexed TextRecord."""
    norm_q = normalize_text(question_text)
    norm_full = normalize_text(full_text)
    return TextRecord(
        record_id=record_id,
        source=source,
        question_text=question_text,
        full_text=full_text,
        normalized_question=norm_q,
        normalized_full=norm_full,
        question_sha256=hashlib.sha256(norm_q.encode("utf-8")).hexdigest(),
        full_sha256=hashlib.sha256(norm_full.encode("utf-8")).hexdigest(),
        question_ngrams=extract_word_ngrams(norm_q, n=ngram_size),
        full_ngrams=extract_word_ngrams(norm_full, n=ngram_size),
    )


def load_text_records(
    path: Path,
    source_label: str,
    ngram_size: int = DEFAULT_NGRAM_SIZE,
) -> list[TextRecord]:
    """Load text records from a JSONL/JSON/Markdown/text file or corpus directory."""
    if not path.exists():
        raise FileNotFoundError(f"Source path not found: {path}")

    if path.is_dir():
        records: list[TextRecord] = []
        for child in sorted(path.rglob("*")):
            if child.is_file() and child.suffix.lower() in {".jsonl", ".json", ".md", ".txt"}:
                records.extend(
                    load_text_records(
                        child,
                        source_label=f"{source_label}:{child.name}",
                        ngram_size=ngram_size,
                    )
                )
        return records

    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records = []
        for line_no, raw_line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            rec_id, q_text, full_text = _extract_record_texts(item, f"{path.stem}:{line_no}")
            records.append(build_text_record(rec_id, source_label, q_text, full_text, ngram_size))
        return records

    if suffix == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8"))
        items = parsed if isinstance(parsed, list) else [parsed]
        records = []
        for idx, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object in {path} at index {idx - 1}")
            rec_id, q_text, full_text = _extract_record_texts(item, f"{path.stem}:{idx}")
            records.append(build_text_record(rec_id, source_label, q_text, full_text, ngram_size))
        return records

    # Markdown / plain-text corpus file split by blank-line paragraphs
    raw_text = path.read_text(encoding="utf-8")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text) if p.strip()]
    return [
        build_text_record(f"{path.stem}:P{idx:04d}", source_label, para, para, ngram_size)
        for idx, para in enumerate(paragraphs, start=1)
    ]


def load_embeddings_file(path: Path) -> dict[str, list[float]]:
    """Load local precomputed embeddings JSON mapping record_id -> float vector."""
    if not path.is_file():
        raise FileNotFoundError(f"Embeddings file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object mapping id -> vector in {path}")
    vectors: dict[str, list[float]] = {}
    for key, vec in raw.items():
        if not isinstance(vec, list) or not vec:
            raise ValueError(f"Invalid embedding vector for {key!r} in {path}")
        vectors[str(key)] = [float(x) for x in vec]
    return vectors


def check_leakage(
    val_records: Sequence[TextRecord],
    candidate_records: Sequence[TextRecord],
    *,
    ngram_threshold: float = DEFAULT_NGRAM_THRESHOLD,
    cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
    embeddings: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Run 3-layer leakage detection of ``candidate_records`` against ``val_records``."""
    exact_matches: list[dict[str, Any]] = []
    ngram_matches: list[dict[str, Any]] = []
    cosine_matches: list[dict[str, Any]] = []

    val_by_q_sha: dict[str, list[TextRecord]] = {}
    val_by_full_sha: dict[str, list[TextRecord]] = {}
    for val_rec in val_records:
        if val_rec.normalized_question:
            val_by_q_sha.setdefault(val_rec.question_sha256, []).append(val_rec)
        if val_rec.normalized_full:
            val_by_full_sha.setdefault(val_rec.full_sha256, []).append(val_rec)

    for cand in candidate_records:
        # Layer 1: Exact normalized SHA-256
        exact_hits: dict[str, TextRecord] = {}
        for matched in val_by_q_sha.get(cand.question_sha256, []):
            exact_hits[matched.record_id] = matched
        for matched in val_by_full_sha.get(cand.full_sha256, []):
            exact_hits[matched.record_id] = matched

        for val_rec in exact_hits.values():
            exact_matches.append(
                {
                    "candidate_id": cand.record_id,
                    "candidate_source": cand.source,
                    "val_id": val_rec.record_id,
                    "match_type": "exact_normalized_sha256",
                    "sha256": cand.question_sha256,
                }
            )

        # Layer 2: 5-gram Jaccard > ngram_threshold (strict > per TRAINING_PLAN §2.1)
        for val_rec in val_records:
            if val_rec.record_id in exact_hits:
                continue
            q_jaccard = jaccard_similarity(cand.question_ngrams, val_rec.question_ngrams)
            full_jaccard = jaccard_similarity(cand.full_ngrams, val_rec.full_ngrams)
            best_jaccard = max(q_jaccard, full_jaccard)
            if best_jaccard > ngram_threshold:
                ngram_matches.append(
                    {
                        "candidate_id": cand.record_id,
                        "candidate_source": cand.source,
                        "val_id": val_rec.record_id,
                        "match_type": "ngram_jaccard",
                        "jaccard": round(best_jaccard, 6),
                        "threshold": ngram_threshold,
                    }
                )

            # Layer 3: Optional dense cosine similarity > cosine_threshold
            if embeddings is not None:
                cand_vec = embeddings.get(cand.record_id)
                val_vec = embeddings.get(val_rec.record_id)
                if cand_vec is not None and val_vec is not None:
                    sim = cosine_similarity(cand_vec, val_vec)
                    if sim > cosine_threshold:
                        cosine_matches.append(
                            {
                                "candidate_id": cand.record_id,
                                "candidate_source": cand.source,
                                "val_id": val_rec.record_id,
                                "match_type": "embedding_cosine",
                                "cosine": round(sim, 6),
                                "threshold": cosine_threshold,
                            }
                        )

    total_leaks = len(exact_matches) + len(ngram_matches) + len(cosine_matches)
    return {
        "val_holdout_count": len(val_records),
        "candidate_records_checked": len(candidate_records),
        "thresholds": {
            "ngram_size": DEFAULT_NGRAM_SIZE,
            "ngram_jaccard_gt": ngram_threshold,
            "cosine_gt": cosine_threshold,
            "embeddings_enabled": embeddings is not None,
        },
        "leakage_count": total_leaks,
        "exact_match_count": len(exact_matches),
        "ngram_match_count": len(ngram_matches),
        "cosine_match_count": len(cosine_matches),
        "passed": total_leaks == 0,
        "exact_matches": exact_matches,
        "ngram_matches": ngram_matches,
        "cosine_matches": cosine_matches,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for check_leakage.py."""
    parser = argparse.ArgumentParser(
        description=(
            "Check for data leakage between val_holdout.jsonl and dev/train/corpus sources "
            "(Exact SHA-256 + 5-gram Jaccard > 0.40 + optional cosine > 0.88)."
        )
    )
    parser.add_argument(
        "--val-holdout",
        required=True,
        type=Path,
        help="Path to locked val_holdout.jsonl.",
    )
    parser.add_argument(
        "--dev-tuning",
        type=Path,
        default=None,
        help="Optional path to dev_tuning.jsonl.",
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=None,
        help="Optional path to train/SFT JSONL file.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="Optional path to corpus_clean directory or file.",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=None,
        help="Optional local JSON file mapping record_id -> float embedding vector.",
    )
    parser.add_argument(
        "--ngram-threshold",
        type=float,
        default=DEFAULT_NGRAM_THRESHOLD,
        help="5-gram Jaccard threshold (default: 0.40).",
    )
    parser.add_argument(
        "--cosine-threshold",
        type=float,
        default=DEFAULT_COSINE_THRESHOLD,
        help="Cosine similarity threshold when --embeddings is given (default: 0.88).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path to save the JSON leakage report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on zero leakage and 1 on leakage or error."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        val_records = load_text_records(args.val_holdout, source_label="val_holdout")
        candidates: list[TextRecord] = []
        if args.dev_tuning is not None:
            candidates.extend(load_text_records(args.dev_tuning, source_label="dev_tuning"))
        if args.train is not None:
            candidates.extend(load_text_records(args.train, source_label="train"))
        if args.corpus is not None:
            candidates.extend(load_text_records(args.corpus, source_label="corpus_clean"))

        embeddings = load_embeddings_file(args.embeddings) if args.embeddings else None
        report = check_leakage(
            val_records,
            candidates,
            ngram_threshold=args.ngram_threshold,
            cosine_threshold=args.cosine_threshold,
            embeddings=embeddings,
        )
    except Exception as exc:
        print(f"[FATAL LEAKAGE CHECK ERROR] {exc}", file=sys.stderr)
        return 1

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")

    if not report["passed"]:
        print(
            f"[LEAKAGE DETECTED] Found {report['leakage_count']} leakage violation(s) "
            f"(exact={report['exact_match_count']}, ngram={report['ngram_match_count']}, "
            f"cosine={report['cosine_match_count']}).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
