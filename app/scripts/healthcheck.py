#!/usr/bin/env python3
"""Container Healthcheck & Fail-Fast Pre-Flight Integrity Verifier (M4-T05 / TC-OFF-002).

Supports two operational modes:
1. **Default Docker HEALTHCHECK mode** (no ``--preflight`` flag):
   Verifies the container ready marker written by ``scripts/entrypoint.sh``, locks on
   all 5 offline env vars, ``PC_TAARAG_ENV`` / ``TOOL_MODE`` safety, core imports, and
   optionally pings ``--check-llm-url`` if requested.
2. **Pre-Flight Integrity mode** (``--preflight`` — called by ``entrypoint.sh`` Step 2
   and tested by ``TC-OFF-002``):
   Inspects ``/models`` and ``/data/index`` before inference starts, failing fast with
   exit code ``1`` and the exact missing/corrupted file path whenever:
   - ``parameter_manifest.json`` is missing or unreadable
   - Any neural component directory is missing
   - Any shard referenced in ``model.safetensors.index.json`` or
     ``pytorch_model.bin.index.json`` is missing or 0 bytes (``TC-OFF-002``)
   - Any neural component has zero weight files (``.safetensors`` / ``pytorch_model*.bin``)
   - ``index_dir/SHA256SUMS`` or ``models_dir/SHA256SUMS`` has a missing or corrupted file
   - ``PC_TAARAG_ENV=competition`` is combined with ``TOOL_MODE=stub``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.build_index import verify_index_sha256sums  # noqa: E402

REQUIRED_OFFLINE_ENV_VARS: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "VLLM_DO_NOT_TRACK": "1",
    "DO_NOT_TRACK": "1",
}

DEFAULT_READY_FILE = Path(os.environ.get("PC_TAARAG_READY_FILE", "/tmp/pc_taarag_ready.json"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_manifest_component_path(raw_path: str, manifest_dir: Path, models_dir: Path) -> Path:
    cand = Path(raw_path)
    raw_posix = raw_path.replace("\\", "/")
    if raw_posix.startswith("/models/"):
        if cand.is_absolute() and cand.exists():
            return cand
        rel = raw_posix[len("/models/") :]
        return models_dir / rel
    if cand.is_absolute():
        return cand
    rel_to_manifest = manifest_dir / cand
    if rel_to_manifest.exists():
        return rel_to_manifest
    return models_dir / cand


def _check_sharded_index_files(model_dir: Path) -> list[str]:
    """Verify every weight shard listed in HF sharded index JSON exists and is non-empty."""
    errors: list[str] = []
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        idx_path = model_dir / index_name
        if not idx_path.is_file():
            continue
        try:
            idx_data = json.loads(idx_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Corrupted shard index JSON {idx_path}: {exc}")
            continue
        weight_map = idx_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            errors.append(f"Empty or invalid weight_map in shard index {idx_path}")
            continue
        declared_shards = sorted({str(fname) for fname in weight_map.values()})
        for shard_rel in declared_shards:
            shard_path = model_dir / shard_rel
            if not shard_path.is_file():
                errors.append(
                    f"Missing weight shard referenced by {idx_path}: {shard_path}"
                )
            elif shard_path.stat().st_size <= 0:
                errors.append(
                    f"Zero-byte corrupted weight shard referenced by {idx_path}: {shard_path}"
                )
    return errors


def _verify_sha256sums_file(
    base_dir: Path,
    *,
    required: bool = False,
    require_complete: bool = False,
) -> list[str]:
    """Verify a directory's SHA256SUMS file, failing closed when required (S2-02)."""
    sha_file = base_dir / "SHA256SUMS"
    if not sha_file.is_file():
        if required:
            return [f"Missing required SHA256SUMS manifest in {base_dir}: {sha_file}"]
        return []
    try:
        res = verify_index_sha256sums(base_dir, require_complete=require_complete)
    except Exception as exc:  # noqa: BLE001
        return [f"Malformed or unreadable SHA256SUMS in {base_dir}: {exc}"]
    if res["passed"]:
        return []
    errors: list[str] = []
    if not res.get("verified_files") and not res.get("missing_files") and not res.get("mismatches"):
        errors.append(f"Empty SHA256SUMS manifest in {base_dir}: {sha_file}")
    for rel in res.get("missing_files", []):
        errors.append(f"Missing file declared in {sha_file}: {base_dir / rel}")
    for rel in res.get("missing_from_manifest", []):
        errors.append(f"Required index artifact missing from {sha_file}: {rel}")
    for mismatch in res.get("mismatches", []):
        if isinstance(mismatch, dict):
            rel = mismatch.get("file", "unknown")
            errors.append(f"SHA-256 mismatch in {sha_file}: {base_dir / str(rel)}")
        else:
            errors.append(f"SHA-256 mismatch in {sha_file}: {mismatch}")
    if not errors:
        errors.append(f"SHA256SUMS verification failed in {base_dir}")
    return errors


def verify_preflight_integrity(
    *,
    models_dir: Path,
    manifest_path: Path,
    index_dir: Path | None = None,
    require_index: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Verify weights, shard completeness, SHA256SUMS, and competition guards (TC-OFF-002)."""
    source_env = os.environ if env is None else env
    errors: list[str] = []
    checked_components: list[dict[str, Any]] = []

    # 1. Competition environment & stub-tool guard
    env_mode = source_env.get("PC_TAARAG_ENV", "").strip().lower()
    tool_mode = (
        source_env.get("PC_TAARAG_TOOL_MODE") or source_env.get("TOOL_MODE") or ""
    ).strip().lower()
    if env_mode == "competition" and tool_mode == "stub":
        errors.append(
            "SECURITY VIOLATION: TOOL_MODE='stub' is strictly forbidden when "
            "PC_TAARAG_ENV='competition'."
        )

    # 2. Models directory & manifest existence
    if not models_dir.is_dir():
        errors.append(f"Missing models directory: {models_dir}")
    if not manifest_path.is_file():
        errors.append(f"Missing parameter manifest file: {manifest_path}")
        return {
            "passed": False,
            "models_dir": str(models_dir),
            "manifest_path": str(manifest_path),
            "checked_components": checked_components,
            "errors": errors,
        }

    try:
        manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Failed to parse parameter manifest {manifest_path}: {exc}")
        return {
            "passed": False,
            "models_dir": str(models_dir),
            "manifest_path": str(manifest_path),
            "checked_components": checked_components,
            "errors": errors,
        }

    # 3. Verify every neural component directory, shard index completeness, and weight files
    manifest_dir = manifest_path.parent
    for entry in manifest_raw.get("components", []):
        if not isinstance(entry, dict):
            continue
        comp_name = str(entry.get("component", "unknown"))
        if entry.get("is_neural", True) is False:
            checked_components.append(
                {"component": comp_name, "is_neural": False, "status": "ok"}
            )
            continue

        raw_local = str(entry.get("local_path", ""))
        comp_dir = _resolve_manifest_component_path(raw_local, manifest_dir, models_dir)
        comp_errors: list[str] = []

        if not comp_dir.is_dir():
            comp_errors.append(f"Missing neural component directory for {comp_name!r}: {comp_dir}")
        else:
            # Verify all shards declared in HF index JSON (TC-OFF-002 exact missing shard check)
            comp_errors.extend(_check_sharded_index_files(comp_dir))

            # Verify at least one non-empty weight file exists
            weight_files = sorted(
                [
                    *comp_dir.glob("*.safetensors"),
                    *comp_dir.glob("pytorch_model*.bin"),
                ]
            )
            if not weight_files:
                comp_errors.append(
                    f"Missing weight files (.safetensors or pytorch_model*.bin) in {comp_dir}"
                )
            else:
                for wf in weight_files:
                    if wf.stat().st_size <= 0:
                        comp_errors.append(f"Zero-byte corrupted weight file: {wf}")

            # Verify auxiliary weight files if declared
            for aux_rel in entry.get("auxiliary_weight_files", []):
                aux_path = comp_dir / str(aux_rel)
                if not aux_path.is_file():
                    comp_errors.append(f"Missing auxiliary weight file: {aux_path}")

            # Verify expected_sha256 map if declared
            expected_sha = entry.get("expected_sha256")
            if isinstance(expected_sha, dict):
                for rel_name, digest_hex in expected_sha.items():
                    target = comp_dir / str(rel_name)
                    if not target.is_file():
                        comp_errors.append(
                            f"Missing weight file declared in expected_sha256: {target}"
                        )
                    elif _sha256_file(target).lower() != str(digest_hex).strip().lower():
                        comp_errors.append(f"SHA-256 mismatch for weight file: {target}")

        errors.extend(comp_errors)
        checked_components.append(
            {
                "component": comp_name,
                "local_path": str(comp_dir),
                "is_neural": True,
                "status": "ok" if not comp_errors else "failed",
                "error_count": len(comp_errors),
            }
        )

    # 4. Verify optional SHA256SUMS in models_dir & mandatory complete SHA256SUMS in index_dir
    if models_dir.is_dir():
        errors.extend(_verify_sha256sums_file(models_dir, required=False, require_complete=False))

    strict_index_sha = bool(require_index or env_mode == "competition")
    if index_dir is not None:
        if require_index and not index_dir.is_dir():
            errors.append(f"Missing frozen index directory: {index_dir}")
        elif index_dir.is_dir():
            errors.extend(
                _verify_sha256sums_file(
                    index_dir,
                    required=strict_index_sha,
                    require_complete=strict_index_sha,
                )
            )
            # S2-01: Cross-check index_meta.json embedding model/dim against parameter manifest
            meta_path = index_dir / "index_meta.json"
            if meta_path.is_file():
                try:
                    idx_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    idx_dim = idx_meta.get("embedding_dim")
                    idx_emb = str(idx_meta.get("embedding_model") or "").strip().lower()
                    for entry in manifest_raw.get("components", []):
                        if isinstance(entry, dict) and entry.get("component") == "embedding_model":
                            m_name = str(entry.get("model_name") or "").strip().lower()
                            if idx_emb and m_name and idx_emb != m_name:
                                errors.append(
                                    f"Embedding mismatch: index_meta.json has {idx_emb!r} "
                                    f"but manifest declares {m_name!r}"
                                )
                            if "e5-base" in m_name and idx_dim not in (None, 768):
                                errors.append(
                                    f"Embedding dim mismatch: {m_name!r} requires 768, "
                                    f"index_meta.json has {idx_dim}"
                                )
                            if ("bge-m3" in m_name or "vietnamese_embedding" in m_name or "vietnamese-embedding" in m_name) and idx_dim not in (None, 1024):
                                errors.append(
                                    f"Embedding dim mismatch: {m_name!r} requires 1024, "
                                    f"index_meta.json has {idx_dim}"
                                )
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"Unreadable index_meta.json in {index_dir}: {exc}")

    return {
        "passed": len(errors) == 0,
        "models_dir": str(models_dir),
        "manifest_path": str(manifest_path),
        "index_dir": str(index_dir) if index_dir is not None else None,
        "checked_components": checked_components,
        "errors": errors,
    }


def check_container_health(
    *,
    ready_file: Path = DEFAULT_READY_FILE,
    require_ready_marker: bool = True,
    llm_health_url: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run lightweight Docker HEALTHCHECK verifying readiness, offline env, and imports."""
    source_env = os.environ if env is None else env
    errors: list[str] = []

    for var_name, expected in REQUIRED_OFFLINE_ENV_VARS.items():
        actual = source_env.get(var_name)
        if actual != expected:
            errors.append(f"Offline env {var_name} expected {expected!r}, got {actual!r}")

    env_mode = source_env.get("PC_TAARAG_ENV", "").strip().lower()
    tool_mode = (
        source_env.get("PC_TAARAG_TOOL_MODE") or source_env.get("TOOL_MODE") or ""
    ).strip().lower()
    if env_mode == "competition" and tool_mode == "stub":
        errors.append("TOOL_MODE='stub' detected under PC_TAARAG_ENV='competition'")

    if require_ready_marker:
        if not ready_file.is_file():
            errors.append(f"Entrypoint ready marker missing: {ready_file}")
        else:
            try:
                marker = json.loads(ready_file.read_text(encoding="utf-8"))
                if not marker.get("ready"):
                    errors.append(f"Entrypoint ready marker not ready: {ready_file}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Unreadable ready marker {ready_file}: {exc}")

    # Verify core runtime packages import cleanly
    try:
        import src.config.loader  # noqa: F401
        import src.contracts.models  # noqa: F401
        import src.orchestrator.state_machine  # noqa: F401
        import src.tools.registry  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Core runtime import failed: {type(exc).__name__}: {exc}")

    if llm_health_url:
        try:
            with httpx.Client(trust_env=False, timeout=2.5) as client:
                resp = client.get(llm_health_url)
                if resp.status_code != 200:
                    errors.append(
                        f"Local LLM healthcheck returned HTTP {resp.status_code} ({llm_health_url})"
                    )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Local LLM healthcheck failed ({llm_health_url}): {exc}")

    return {
        "healthy": len(errors) == 0,
        "ready_file": str(ready_file),
        "errors": errors,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PC-TAARAG Docker Healthcheck & Pre-Flight Integrity Verifier."
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run fail-fast pre-flight weights/shards/SHA256SUMS check (TC-OFF-002).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("/models"),
        help="Mounted models directory (default: /models).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to parameter_manifest.json (defaults to <models-dir>/parameter_manifest.json).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("/data/index"),
        help="Mounted frozen index directory (default: /data/index).",
    )
    parser.add_argument(
        "--require-index",
        action="store_true",
        help="Fail if --index-dir does not exist.",
    )
    parser.add_argument(
        "--ready-file",
        type=Path,
        default=DEFAULT_READY_FILE,
        help="Path to entrypoint ready marker JSON.",
    )
    parser.add_argument(
        "--no-ready-marker",
        action="store_true",
        help="Skip ready marker file check (useful outside entrypoint).",
    )
    parser.add_argument(
        "--check-llm-url",
        default=os.environ.get("PC_TAARAG_HEALTH_LLM_URL", "").strip() or None,
        help="Optional local LLM /health URL to ping during Docker HEALTHCHECK.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.preflight:
        manifest_path = args.manifest
        if manifest_path is None:
            default_primary = args.models_dir / "parameter_manifest.json"
            default_stack_b = args.models_dir / "parameter_manifest.stack_b.json"
            manifest_path = default_primary if default_primary.is_file() else default_stack_b

        report = verify_preflight_integrity(
            models_dir=args.models_dir,
            manifest_path=manifest_path,
            index_dir=args.index_dir,
            require_index=args.require_index,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if not report["passed"]:
            for err in report["errors"]:
                print(f"[PREFLIGHT FATAL] {err}", file=sys.stderr)
            return 1
        return 0

    report = check_container_health(
        ready_file=args.ready_file,
        require_ready_marker=not args.no_ready_marker,
        llm_health_url=args.check_llm_url,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["healthy"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
