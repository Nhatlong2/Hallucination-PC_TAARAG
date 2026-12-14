"""Restore verified PC-TAARAG model files from the published binary parts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import BinaryIO

CHUNK_BYTES = 8 * 1024 * 1024
FORMAT_NAME = "pc-taarag-weight-parts-v1"
MAX_PART_BYTES = 1_900_000_000
SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")
PATH_COMPONENT_RE = re.compile(r"[A-Za-z0-9_.-]+")
REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)


@dataclass(frozen=True, slots=True)
class Part:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class ModelFile:
    path: str
    size: int
    sha256: str
    parts: tuple[Part, ...]


def _component(value: object) -> str:
    if (
        not isinstance(value, str)
        or not PATH_COMPONENT_RE.fullmatch(value)
        or value.endswith(".")
        or PureWindowsPath(value).is_reserved()
    ):
        raise ValueError(f"Unsafe path component: {value!r}")
    return value


def _file_path(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("Model path must be a string")
    components = [_component(component) for component in value.split("/")]
    if len(components) < 2 or components[0] != "frozen_models":
        raise ValueError(f"Model path must be below frozen_models: {value!r}")
    return value


def _size(value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"Invalid byte count: {value!r}")
    return value


def _sha256(value: object) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ValueError(f"Invalid SHA-256: {value!r}")
    return value.lower()


def _manifest(path: Path) -> list[ModelFile]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("format") != FORMAT_NAME:
        raise ValueError("Unsupported weight manifest format")
    part_limit = _size(raw.get("part_size_limit_bytes"))
    if part_limit > MAX_PART_BYTES:
        raise ValueError("Manifest part size limit exceeds 1,900,000,000 bytes")
    entries = raw.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("The manifest must contain model files")

    seen_files: set[str] = set()
    seen_parts: set[str] = set()
    files: list[ModelFile] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise TypeError("Invalid model manifest entry")
        name = _file_path(entry.get("path"))
        expected_size = _size(entry.get("bytes"))
        if name.casefold() in seen_files:
            raise ValueError(f"Duplicate model path: {name}")
        seen_files.add(name.casefold())

        entries_for_file = entry.get("parts")
        if not isinstance(entries_for_file, list) or not entries_for_file:
            raise ValueError(f"Model file has no parts: {name}")
        parts: list[Part] = []
        for item in entries_for_file:
            if not isinstance(item, dict):
                raise TypeError(f"Invalid part entry for {name}")
            part = Part(
                _component(item.get("file")),
                _size(item.get("bytes")),
                _sha256(item.get("sha256")),
            )
            if part.size > part_limit or part.name.casefold() in seen_parts:
                raise ValueError(f"Part exceeds size limit or is duplicated: {part.name}")
            seen_parts.add(part.name.casefold())
            parts.append(part)
        if sum(part.size for part in parts) != expected_size:
            raise ValueError(f"Part sizes do not sum to the model size: {name}")
        files.append(ModelFile(name, expected_size, _sha256(entry.get("sha256")), tuple(parts)))
    return files


def _check_components(path: Path) -> None:
    for component in (*reversed(path.parents), path):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & REPARSE_POINT
        ):
            raise ValueError(f"Symlinks and reparse points are not allowed: {component}")


def _root(path: Path) -> Path:
    absolute = path.absolute()
    _check_components(absolute)
    if not absolute.is_dir():
        raise ValueError(f"Directory does not exist: {absolute}")
    return absolute.resolve(strict=True)


def _check_size(path: Path, size: int) -> None:
    _check_components(path)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size != size:
        raise ValueError(f"Invalid file type or byte count: {path}")


def _check_installed(dst: Path, model: ModelFile) -> None:
    _check_size(dst, model.size)
    with dst.open("rb") as source:
        sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    if sha256 != model.sha256:
        raise ValueError(f"Existing model differs from the manifest: {dst}")


def _join_parts(part_dir: Path, model: ModelFile, output: BinaryIO | None) -> None:
    merged = hashlib.sha256()
    merged_size = 0
    for part in model.parts:
        path = part_dir / part.name
        _check_size(path, part.size)
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as source:
            while chunk := source.read(CHUNK_BYTES):
                size += len(chunk)
                if size > part.size:
                    raise ValueError(f"Part exceeds its manifest size: {path}")
                digest.update(chunk)
                merged.update(chunk)
                if output is not None:
                    output.write(chunk)
        if size != part.size or digest.hexdigest() != part.sha256:
            raise ValueError(f"Part verification failed: {path}")
        merged_size += size
    if merged_size != model.size or merged.hexdigest() != model.sha256:
        raise ValueError(f"Merged model verification failed: {model.path}")


def _restore(part_dir: Path, target_dir: Path, model: ModelFile) -> None:
    dst = target_dir.joinpath(*model.path.split("/"))
    _check_components(dst)
    if dst.exists():
        _check_installed(dst, model)
        _join_parts(part_dir, model, None)
        return

    dst.parent.mkdir(parents=True, exist_ok=True)
    _check_components(dst.parent)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=".restore-", suffix=".tmp", dir=dst.parent, delete=False
        ) as output:
            temp_path = Path(output.name)
            _join_parts(part_dir, model, output)
            output.flush()
            os.fsync(output.fileno())
        try:
            if os.name == "nt":
                temp_path.rename(dst)
            else:
                os.link(temp_path, dst)
        except FileExistsError:
            _check_installed(dst, model)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts-dir", type=Path, default=repo.parent / "release-assets")
    parser.add_argument("--target-dir", type=Path, default=repo)
    args = parser.parse_args()

    try:
        manifest_path = repo / "frozen_models" / "weights-parts.json"
        _check_components(manifest_path)
        files = _manifest(manifest_path)
        parts_dir = _root(args.parts_dir)
        target_dir = _root(args.target_dir)
        for model in files:
            _restore(parts_dir, target_dir, model)
            print(f"PASS {model.sha256}  {model.path}", flush=True)
    except (OSError, TypeError, ValueError) as error:
        print(f"Restore failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
