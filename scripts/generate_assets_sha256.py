#!/usr/bin/env python3
"""Generate container-path assets.sha256 (LF endings) for Dockerfile.models."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    index_dir = root / "data" / "index"
    models_dir = root / "models"
    out_file = root / "assets.sha256"

    if not index_dir.is_dir() or not models_dir.is_dir():
        print("[ERROR] Missing data/index or models directory.", file=sys.stderr)
        return 2

    entries: list[tuple[str, Path]] = []

    for p in sorted(index_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(index_dir).as_posix()
            entries.append((f"/data/index/{rel}", p))

    for p in sorted(models_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(models_dir).as_posix()
            # Exclude hidden cache files if any
            if any(part.startswith(".") for part in p.relative_to(models_dir).parts):
                continue
            entries.append((f"/models/{rel}", p))

    entries.sort(key=lambda item: item[0])
    lines = [f"{sha256_file(local_path)}  {container_path}" for container_path, local_path in entries]

    # Always write strict Unix LF line endings for Linux sha256sum --strict --check
    out_file.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(f"[OK] Wrote {out_file} ({len(lines)} entries, strict LF).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
