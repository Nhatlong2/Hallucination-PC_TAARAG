"""Unified Run Provenance Collector (S2-11 / FR-012 / NFR-003).

Captures complete reproducibility metadata for every benchmark, smoke gate, ablation,
and competition run without adding neural parameters or external dependencies:
- ``git_commit`` (full 40-char SHA) + ``git_dirty`` + ``patch_sha256`` (SHA-256 of
  ``git diff HEAD`` whenever working tree has uncommitted patches)
- ``docker_image_digest`` (from ``PC_TAARAG_IMAGE_DIGEST`` or container digest file)
- ``models`` (component names, model IDs, commit revisions, expected SHA-256 maps)
- ``index`` (index_dir, index_version, embedding_model, embedding_dim, SHA256SUMS digest)
- ``effective_runtime_config`` (effective backend, timeout, token budgets, flags, seed)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def get_git_provenance(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Return full git commit SHA, dirty flag, and patch SHA-256 when patched."""
    commit_sha = "unknown"
    git_dirty = False
    patch_sha256: str | None = None
    try:
        res_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res_sha.returncode == 0 and res_sha.stdout.strip():
            commit_sha = res_sha.stdout.strip()

        res_status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res_status.returncode == 0 and res_status.stdout.strip():
            git_dirty = True
            res_diff = subprocess.run(
                ["git", "diff", "HEAD"],
                cwd=repo_root,
                capture_output=True,
                timeout=10,
                check=False,
            )
            if res_diff.returncode == 0:
                payload = res_diff.stdout or res_status.stdout.encode("utf-8")
                patch_sha256 = _sha256_bytes(payload)
    except OSError:
        pass

    if commit_sha == "unknown":
        env_sha = (os.environ.get("PC_TAARAG_GIT_COMMIT") or "").strip()
        if env_sha:
            commit_sha = env_sha

    return {
        "git_commit": commit_sha,
        "git_dirty": git_dirty,
        "patch_sha256": patch_sha256,
    }


def get_docker_image_digest(env: Mapping[str, str] | None = None) -> str | None:
    """Resolve locked container image digest from env or container marker file."""
    source = os.environ if env is None else env
    for key in ("PC_TAARAG_IMAGE_DIGEST", "DOCKER_IMAGE_DIGEST"):
        val = (source.get(key) or "").strip()
        if val:
            return val
    marker = Path("/etc/pc_taarag_image_digest")
    if marker.is_file():
        val = marker.read_text(encoding="utf-8").strip()
        if val:
            return val
    return None


def _summarize_manifest_models(manifest_path: Path | str | None) -> list[dict[str, Any]]:
    if manifest_path is None:
        return []
    p = Path(manifest_path)
    if not p.is_file():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:  # noqa: BLE001
        return []
    out: list[dict[str, Any]] = []
    for comp in raw.get("components", []):
        if not isinstance(comp, Mapping):
            continue
        out.append(
            {
                "component": comp.get("component"),
                "model_name": comp.get("model_name"),
                "revision": comp.get("revision"),
                "is_neural": bool(comp.get("is_neural", True)),
                "adapter_state": comp.get("adapter_state", "none"),
                "expected_sha256": comp.get("expected_sha256") or {},
            }
        )
    return out


def _summarize_index(index_dir: Path | str | None) -> dict[str, Any] | None:
    if index_dir is None:
        return None
    root = Path(index_dir)
    if not root.is_dir():
        return {"index_dir": str(root), "exists": False}
    meta_path = root / "index_meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta = {}
    return {
        "index_dir": str(root),
        "index_version": meta.get("index_version"),
        "embedding_model": meta.get("embedding_model"),
        "embedding_dim": meta.get("embedding_dim"),
        "parent_count": meta.get("parent_count"),
        "child_count": meta.get("child_count"),
        "sha256sums_sha256": _sha256_file(root / "SHA256SUMS"),
    }


def collect_run_provenance(
    *,
    repo_root: Path = REPO_ROOT,
    manifest_path: Path | str | None = None,
    index_dir: Path | str | None = None,
    effective_runtime_config: Mapping[str, Any] | None = None,
    models_override: list[dict[str, Any]] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Assemble complete S2-11 provenance envelope for reports & smoke gates."""
    git_info = get_git_provenance(repo_root=repo_root)
    models = (
        list(models_override)
        if models_override is not None
        else _summarize_manifest_models(manifest_path)
    )
    return {
        "git_commit": git_info["git_commit"],
        "git_dirty": git_info["git_dirty"],
        "patch_sha256": git_info["patch_sha256"],
        "docker_image_digest": get_docker_image_digest(env=env),
        "manifest_path": str(manifest_path) if manifest_path is not None else None,
        "manifest_sha256": (
            _sha256_file(Path(manifest_path)) if manifest_path is not None else None
        ),
        "models": models,
        "index": _summarize_index(index_dir),
        "effective_runtime_config": dict(effective_runtime_config or {}),
    }
