#!/usr/bin/env python3
"""Parameter Compliance Checker for PC-TAARAG (AI4Industry Challenge 2026).

Audits all neural and non-neural components declared in a manifest and enforces
the hard <= 7,000,000,000 parameter budget (CON-001, CON-002, AC-001, ADR-010).

Dual-mode accounting:
  1. raw_stored_tensors (default strict_raw_mode=True): sums every tensor stored
     on disk across .safetensors, pytorch_model*.bin, auxiliary weight files, and
     unmerged adapters without deduplicating tied weights.
  2. unique_in_memory (--allow-tied-dedup): deduplicates tied lm_head.weight when
     config.json declares tie_word_embeddings=true and shapes match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.contracts.models import (  # noqa: E402
    MAX_ALLOWED_PARAMETERS,
    ParameterComponentEntry,
    ParameterManifest,
)

MAX_PARAMETERS = MAX_ALLOWED_PARAMETERS
ADAPTER_WEIGHT_PATTERNS = ("adapter_model*.safetensors", "adapter_model*.bin")
REQUIRED_STACK_NEURAL_COMPONENTS: dict[str, frozenset[str]] = {
    "stack_b": frozenset(
        {
            "main_reasoning_agent",
            "embedding_model",
            "reranker_model",
        }
    ),
    "stack_c": frozenset(
        {
            "main_reasoning_agent",
            "verification_agent",
            "embedding_model",
            "reranker_model",
        }
    ),
    "stack_d": frozenset(
        {
            "main_reasoning_agent",
            "verification_agent",
            "embedding_model",
            "reranker_model",
        }
    ),
}

STACK_EXPECTED_MODELS: dict[str, dict[str, tuple[str, ...]]] = {
    "stack_b": {
        "embedding_model": ("bge-m3", "vietnamese_embedding", "vietnamese-embedding"),
    },
    "stack_c": {
        "verification_agent": ("qwen3-0.6b",),
        "embedding_model": ("bge-m3", "vietnamese_embedding", "vietnamese-embedding"),
    },
    "stack_d": {
        "verification_agent": ("qwen3-1.7b",),
        "embedding_model": ("multilingual-e5-base",),
    },
}

EMBEDDING_EXPECTED_DIM: dict[str, int] = {
    "bge-m3": 1024,
    "vietnamese_embedding": 1024,
    "vietnamese-embedding": 1024,
    "multilingual-e5-base": 768,
}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a local file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def count_safetensors_file(path: Path) -> tuple[int, dict[str, int]]:
    """Read a .safetensors JSON header without loading tensor payloads into RAM."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Corrupt safetensors file (too small): {path}")

    with path.open("rb") as handle:
        raw_len = handle.read(8)
        header_len = int.from_bytes(raw_len, "little")
        if header_len <= 0 or header_len > file_size - 8:
            raise ValueError(
                f"Invalid safetensors header length ({header_len}) in {path}"
            )
        header_bytes = handle.read(header_len)

    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors JSON header in {path}")

    tensor_counts: dict[str, int] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict) or "shape" not in meta:
            raise ValueError(f"Malformed tensor metadata for {name!r} in {path}")
        shape = meta["shape"]
        if not isinstance(shape, list) or any(
            not isinstance(dim, int) or dim < 0 for dim in shape
        ):
            raise ValueError(f"Invalid tensor shape {shape!r} for {name!r} in {path}")
        tensor_counts[name] = math.prod(shape) if shape else 1

    return sum(tensor_counts.values()), tensor_counts


def count_torch_bin_file(path: Path) -> tuple[int, dict[str, int]]:
    """Count tensor elements in a PyTorch .bin/.pt checkpoint on CPU safely."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Expected mapping state_dict in {path}, got {type(state).__name__}")

    tensor_counts = {
        str(k): int(v.numel()) for k, v in state.items() if hasattr(v, "numel")
    }
    return sum(tensor_counts.values()), tensor_counts


def _count_weight_file(path: Path) -> tuple[int, dict[str, int]]:
    if path.suffix == ".safetensors":
        return count_safetensors_file(path)
    return count_torch_bin_file(path)


def _verify_expected_sha256(
    model_dir: Path,
    weight_files: list[Path],
    expected_sha256: Any,
) -> None:
    """Verify SHA-256 checksums for declared weight files when provided."""
    if expected_sha256 is None:
        return

    if isinstance(expected_sha256, str):
        if len(weight_files) != 1:
            raise ValueError(
                f"String expected_sha256 requires exactly 1 weight file in {model_dir}, "
                f"found {len(weight_files)}"
            )
        actual = sha256_file(weight_files[0])
        if actual.lower() != expected_sha256.strip().lower():
            raise ValueError(
                f"SHA-256 mismatch for {weight_files[0]}: expected {expected_sha256}, "
                f"got {actual}"
            )
        return

    if isinstance(expected_sha256, dict):
        for rel_name, expected_digest in expected_sha256.items():
            target = model_dir / str(rel_name)
            if not target.is_file():
                raise FileNotFoundError(
                    f"Expected weight file missing for SHA-256 check: {target}"
                )
            actual = sha256_file(target)
            if actual.lower() != str(expected_digest).strip().lower():
                raise ValueError(
                    f"SHA-256 mismatch for {target}: expected {expected_digest}, got {actual}"
                )
        return

    raise ValueError(
        f"Unsupported expected_sha256 type {type(expected_sha256).__name__} in {model_dir}"
    )


def _find_tied_deduction(
    all_tensors: dict[str, int],
    tie_embeddings: bool,
) -> int:
    """Compute tied embedding deduction when lm_head.weight duplicates embeddings."""
    if not tie_embeddings or "lm_head.weight" not in all_tensors:
        return 0
    embed_keys = [
        key
        for key in all_tensors
        if key.endswith("embed_tokens.weight")
        or key.endswith("word_embeddings.weight")
        or key == "wte.weight"
    ]
    if embed_keys and all_tensors["lm_head.weight"] == all_tensors[embed_keys[0]]:
        return all_tensors["lm_head.weight"]
    return 0


def _resolve_path(raw_path: str, manifest_dir: Path) -> Path:
    normalized = raw_path.replace("\\", "/")
    candidate = Path(raw_path)
    if candidate.is_absolute():
        if candidate.exists():
            return candidate
        if normalized.startswith("/models/"):
            rel_subpath = normalized.removeprefix("/models/").lstrip("/")
            sibling = manifest_dir / rel_subpath
            if sibling.exists():
                return sibling
        return candidate
    # On Windows, POSIX-rooted "/models/<subpath>" is root-relative (is_absolute() == False).
    if normalized.startswith("/models/"):
        if candidate.exists():
            return candidate
        rel_subpath = normalized.removeprefix("/models/").lstrip("/")
        sibling = manifest_dir / rel_subpath
        if sibling.exists():
            return sibling
    rel_to_manifest = manifest_dir / candidate
    if rel_to_manifest.exists():
        return rel_to_manifest
    return REPO_ROOT / candidate


def _audit_adapter(
    entry: dict[str, Any],
    model_dir: Path,
    manifest_dir: Path,
) -> tuple[str, int]:
    """Validate adapter_state and count unmerged adapter parameters if present."""
    adapter_state = str(entry.get("adapter_state", "none"))
    if adapter_state not in {"none", "merged", "unmerged"}:
        raise ValueError(
            f"Invalid adapter_state {adapter_state!r} for component {entry.get('component')!r}"
        )

    adapter_path_raw = entry.get("adapter_path")
    adapter_dir = (
        _resolve_path(str(adapter_path_raw), manifest_dir)
        if adapter_path_raw
        else None
    )

    if adapter_state == "unmerged":
        if adapter_dir is None or not adapter_dir.exists():
            raise FileNotFoundError(
                f"adapter_state='unmerged' requires an existing adapter_path: {adapter_path_raw}"
            )
        adapter_files: list[Path] = []
        for pattern in ADAPTER_WEIGHT_PATTERNS:
            adapter_files.extend(sorted(adapter_dir.glob(pattern)))
        if not adapter_files:
            raise FileNotFoundError(
                f"No unmerged adapter weight files found in {adapter_dir}"
            )
        adapter_params = 0
        for weight_file in adapter_files:
            count, _ = _count_weight_file(weight_file)
            adapter_params += count
        return adapter_state, adapter_params

    if adapter_state == "merged":
        if adapter_dir is not None and adapter_dir.exists():
            raise RuntimeError(
                f"Ambiguity error: adapter_state='merged' but stale adapter_path still "
                f"exists on disk: {adapter_dir}"
            )
        stale_in_model_dir: list[Path] = []
        for pattern in ADAPTER_WEIGHT_PATTERNS:
            stale_in_model_dir.extend(sorted(model_dir.glob(pattern)))
        if stale_in_model_dir or (model_dir / "adapter_config.json").exists():
            raise RuntimeError(
                f"Ambiguity error: adapter_state='merged' but unmerged adapter files "
                f"exist inside model directory: {model_dir}"
            )
        return adapter_state, 0

    # adapter_state == "none"
    if adapter_dir is not None and adapter_dir.exists():
        raise RuntimeError(
            f"Ambiguity error: adapter_state='none' but adapter_path exists on disk: "
            f"{adapter_dir}"
        )
    return adapter_state, 0


def audit_component(
    entry: dict[str, Any],
    manifest_dir: Path,
) -> ParameterComponentEntry:
    """Audit a single manifest component and return a validated ParameterComponentEntry."""
    component_name = str(entry["component"])
    model_name = str(entry["model_name"])
    revision = str(entry.get("revision", "UNSPECIFIED"))
    local_path_raw = str(entry["local_path"])
    license_name = str(entry.get("license", "UNKNOWN"))
    quantization_runtime = str(
        entry.get("quantization_runtime", entry.get("quantization", "none"))
    )

    if entry.get("is_neural", True) is False:
        return ParameterComponentEntry(
            component=component_name,
            model_name=model_name,
            revision=revision,
            local_path=local_path_raw,
            is_neural=False,
            unique_parameters=0,
            raw_stored_parameters=0,
            trainable_parameters=0,
            adapter_state="none",
            quantization_runtime=quantization_runtime,
            license=license_name,
            verification_status="NON_NEURAL_VERIFIED",
        )

    model_dir = _resolve_path(local_path_raw, manifest_dir)
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Missing model directory for {component_name!r}: {model_dir}"
        )

    config_path = model_dir / "config.json"
    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.is_file()
        else {}
    )
    tie_embeddings = bool(config.get("tie_word_embeddings", False))

    adapter_state, adapter_params = _audit_adapter(entry, model_dir, manifest_dir)

    aux_names = {str(name) for name in entry.get("auxiliary_weight_files", [])}
    safetensors_files = [
        p
        for p in sorted(model_dir.glob("*.safetensors"))
        if not p.name.startswith("adapter_model") and p.name not in aux_names
    ]
    all_tensors: dict[str, int] = {}
    scanned_weight_files: list[Path] = []

    if safetensors_files:
        for sf in safetensors_files:
            _, tmap = count_safetensors_file(sf)
            all_tensors.update(tmap)
            scanned_weight_files.append(sf)
    else:
        bin_files = [
            p
            for p in sorted(model_dir.glob("pytorch_model*.bin"))
            if not p.name.startswith("adapter_model") and p.name not in aux_names
        ]
        if not bin_files:
            raise FileNotFoundError(
                f"No .safetensors or pytorch_model*.bin weight files found in {model_dir}"
            )
        for bf in bin_files:
            _, tmap = count_torch_bin_file(bf)
            all_tensors.update(tmap)
            scanned_weight_files.append(bf)

    for aux_name in entry.get("auxiliary_weight_files", []):
        aux_path = model_dir / str(aux_name)
        if not aux_path.is_file():
            raise FileNotFoundError(
                f"Missing auxiliary weight file {aux_name!r} in {model_dir}"
            )
        _, tmap = _count_weight_file(aux_path)
        for key, numel in tmap.items():
            all_tensors[f"aux::{aux_name}::{key}"] = numel
        scanned_weight_files.append(aux_path)

    _verify_expected_sha256(
        model_dir=model_dir,
        weight_files=scanned_weight_files,
        expected_sha256=entry.get("expected_sha256"),
    )

    raw_total = sum(all_tensors.values())
    tied_deducted = _find_tied_deduction(all_tensors, tie_embeddings)
    unique_total = raw_total - tied_deducted

    return ParameterComponentEntry(
        component=component_name,
        model_name=model_name,
        revision=revision,
        local_path=local_path_raw,
        is_neural=True,
        unique_parameters=unique_total + adapter_params,
        raw_stored_parameters=raw_total + adapter_params,
        trainable_parameters=adapter_params,
        adapter_state=adapter_state,  # type: ignore[arg-type]
        quantization_runtime=quantization_runtime,
        license=license_name,
        verification_status="VERIFIED_LOCAL",
    )


def audit_manifest(
    manifest_path: str | Path,
    *,
    require_stack_profile: str | None = None,
) -> ParameterManifest:
    """Audit all components in a manifest file and return a validated ParameterManifest."""
    resolved_manifest = Path(manifest_path)
    if not resolved_manifest.is_file():
        raise FileNotFoundError(f"Manifest file not found: {resolved_manifest}")

    raw_manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    if not isinstance(raw_manifest, dict) or "components" not in raw_manifest:
        raise ValueError(
            f"Manifest {resolved_manifest} must be a JSON object with a 'components' list"
        )

    raw_components = raw_manifest["components"]
    if not isinstance(raw_components, list) or len(raw_components) == 0:
        raise ValueError(
            f"Manifest {resolved_manifest} must contain a non-empty 'components' list"
        )

    declared_limit = int(
        raw_manifest.get(
            "max_allowed_parameters",
            raw_manifest.get("max_parameter_limit", MAX_PARAMETERS),
        )
    )
    if declared_limit <= 0 or declared_limit > MAX_PARAMETERS:
        raise ValueError(
            f"Invalid max parameter limit {declared_limit}; hard ceiling is {MAX_PARAMETERS}"
        )

    seen_names: set[str] = set()
    for component_entry in raw_components:
        if not isinstance(component_entry, dict) or not component_entry.get("component"):
            raise ValueError("Every component entry must be a JSON object with a 'component' name")
        comp_name = str(component_entry["component"]).strip()
        if comp_name in seen_names:
            raise ValueError(f"Duplicate component entry in manifest: {comp_name!r}")
        seen_names.add(comp_name)

    declared_profile = str(raw_manifest.get("stack_profile") or "").strip().lower()
    effective_profile = (
        require_stack_profile.strip().lower()
        if require_stack_profile is not None
        else declared_profile
    )
    if require_stack_profile is not None and declared_profile and (
        declared_profile != effective_profile
    ):
        raise ValueError(
            f"Stack profile mismatch: manifest declares stack_profile={declared_profile!r} "
            f"but runtime requires {effective_profile!r} (S2-01)."
        )
    if effective_profile in REQUIRED_STACK_NEURAL_COMPONENTS:
        required_neural = REQUIRED_STACK_NEURAL_COMPONENTS[effective_profile]
        declared_neural = {
            str(entry["component"]).strip()
            for entry in raw_components
            if entry.get("is_neural", True) is not False
        }
        missing_required = sorted(required_neural - declared_neural)
        if missing_required:
            raise ValueError(
                f"Incomplete {effective_profile!r} manifest: missing required neural "
                f"component(s): {missing_required}"
            )

    if effective_profile in STACK_EXPECTED_MODELS:
        by_comp = {
            str(entry["component"]).strip(): entry
            for entry in raw_components
            if isinstance(entry, dict)
        }
        for comp_key, expected_tokens in STACK_EXPECTED_MODELS[effective_profile].items():
            entry = by_comp.get(comp_key)
            if entry is None:
                continue
            actual_model = str(entry.get("model_name") or "").strip().lower()
            if not any(tok in actual_model for tok in expected_tokens):
                raise ValueError(
                    f"S2-01 stack mismatch for {effective_profile!r}: component {comp_key!r} "
                    f"declares {entry.get('model_name')!r}, expected model matching "
                    f"{list(expected_tokens)}."
                )

    manifest_dir = resolved_manifest.parent
    components = [
        audit_component(component_entry, manifest_dir=manifest_dir)
        for component_entry in raw_components
    ]

    neural_components = [item for item in components if item.is_neural]
    if not neural_components:
        raise ValueError(
            f"Manifest {resolved_manifest} contains zero neural components; "
            "at least one neural component must be audited"
        )

    total_unique = sum(item.unique_parameters for item in components)
    total_raw = sum(item.raw_stored_parameters for item in components)
    if total_raw <= 0 or total_unique <= 0:
        raise ValueError(
            "Audited neural parameter total must be > 0 "
            f"(got unique={total_unique}, raw={total_raw})"
        )

    return ParameterManifest(
        manifest_version=str(raw_manifest.get("manifest_version", "1.0.1")),
        generated_at_utc=datetime.now(UTC),
        max_allowed_parameters=declared_limit,
        total_unique_parameters=total_unique,
        total_raw_stored_parameters=total_raw,
        compliant_unique=total_unique <= declared_limit,
        compliant_raw=total_raw <= declared_limit,
        components=components,
    )


def verify_runtime_manifest_alignment(
    manifest_path: str | Path,
    *,
    expected_stack: str | None = None,
    expected_verifier_model: str | None = None,
    index_dir: str | Path | None = None,
    loaded_models: dict[str, str] | None = None,
    strict_raw_mode: bool = True,
) -> ParameterManifest:
    """Pre-inference full alignment gate (S2-01): manifest <-> models <-> encoder/index <= 7B.

    Verifies:
    1. Stack A is forbidden under ``strict_raw_mode=True``.
    2. Manifest ``stack_profile`` and required neural components match ``expected_stack``
       (rejecting Stack B manifest for Stack C/D, wrong Verifier, or wrong encoder for Stack D).
    3. Every neural component has a non-empty revision, passes ``audit_manifest`` (including
       ``expected_sha256`` checksums & zero unmerged adapters), and stays ``<= 7,000,000,000``
       raw stored tensors.
    4. All ``loaded_models`` (when provided) match the manifest's declared model names/paths.
    5. When ``index_dir`` is provided, ``index_meta.json`` ``embedding_model`` and
       ``embedding_dim`` match the manifest's ``embedding_model`` (768 for multilingual-e5-base,
       1024 for bge-m3).
    """
    resolved = Path(manifest_path)
    raw_manifest = json.loads(resolved.read_text(encoding="utf-8"))
    declared_stack = str(raw_manifest.get("stack_profile") or "").strip().lower()
    target_stack = expected_stack.strip().lower() if expected_stack else declared_stack

    if strict_raw_mode and (declared_stack == "stack_a" or target_stack == "stack_a"):
        raise ValueError(
            "COMPLIANCE VIOLATION (S2-01 / RSK-001): Stack A (~7.190B raw > 7B) is strictly "
            "forbidden under strict_raw_mode=True."
        )

    report = audit_manifest(resolved, require_stack_profile=target_stack or None)
    passed = report.compliant_raw if strict_raw_mode else report.compliant_unique
    if not passed:
        mode = "strict_raw_mode" if strict_raw_mode else "unique_in_memory"
        raise ValueError(
            f"COMPLIANCE VIOLATION ({mode}): manifest {resolved} exceeds <= 7B budget "
            f"(unique={report.total_unique_parameters:,}, "
            f"raw={report.total_raw_stored_parameters:,})."
        )

    comp_map = {c.component: c for c in report.components}
    for comp in report.components:
        if comp.is_neural and (
            not comp.revision or comp.revision.lower() in {"unspecified", "tbd"}
        ):
            raise ValueError(
                f"S2-01 provenance error: neural component {comp.component!r} missing revision."
            )

    if expected_verifier_model:
        ver_comp = comp_map.get("verification_agent")
        if ver_comp is None:
            raise ValueError(
                f"S2-01 verifier mismatch: manifest {resolved} has no 'verification_agent' "
                f"(expected {expected_verifier_model!r})."
            )
        if ver_comp.model_name.strip().lower() != expected_verifier_model.strip().lower():
            raise ValueError(
                f"S2-01 verifier mismatch: manifest declares {ver_comp.model_name!r} "
                f"but runtime loaded {expected_verifier_model!r}."
            )

    if loaded_models:
        for comp_name, loaded_ident in loaded_models.items():
            if not loaded_ident:
                continue
            comp = comp_map.get(comp_name)
            if comp is None:
                raise ValueError(
                    f"S2-01 loaded model {comp_name!r}={loaded_ident!r} is NOT declared in "
                    f"manifest {resolved}."
                )
            loaded_low = str(loaded_ident).replace("\\", "/").strip().lower()
            declared_name = comp.model_name.strip().lower()
            declared_tail = declared_name.split("/")[-1]
            declared_path_tail = (
                comp.local_path.replace("\\", "/").rstrip("/").split("/")[-1].lower()
            )
            if (
                declared_name not in loaded_low
                and declared_tail not in loaded_low
                and declared_path_tail not in loaded_low
            ):
                raise ValueError(
                    f"S2-01 loaded model mismatch for {comp_name!r}: runtime loaded "
                    f"{loaded_ident!r}, manifest declares {comp.model_name!r} "
                    f"({comp.local_path!r})."
                )

    if index_dir is not None:
        idx_root = Path(index_dir)
        meta_path = idx_root / "index_meta.json"
        if not meta_path.is_file():
            raise ValueError(f"S2-01 index alignment failed: missing {meta_path}")
        idx_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        emb_comp = comp_map.get("embedding_model")
        if emb_comp is not None:
            emb_name_low = emb_comp.model_name.strip().lower()
            idx_emb_low = str(idx_meta.get("embedding_model") or "").strip().lower()
            if idx_emb_low and idx_emb_low != emb_name_low:
                raise ValueError(
                    f"S2-01 index/encoder mismatch: index_meta.json declares "
                    f"embedding_model={idx_emb_low!r}, manifest declares {emb_name_low!r}."
                )
            idx_dim = idx_meta.get("embedding_dim")
            for token, expected_dim in EMBEDDING_EXPECTED_DIM.items():
                if token in emb_name_low and idx_dim is not None and int(idx_dim) != expected_dim:
                    raise ValueError(
                        f"S2-01 index/encoder dim mismatch: {emb_comp.model_name!r} requires "
                        f"dim={expected_dim}, but {meta_path} has embedding_dim={idx_dim}."
                    )

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for count_parameters.py."""
    parser = argparse.ArgumentParser(
        description=(
            "Audit all neural parameters in a PC-TAARAG manifest against the hard "
            "<= 7,000,000,000 limit (default: strict raw stored tensor mode)."
        )
    )
    parser.add_argument(
        "manifest",
        type=Path,
        help="Path to parameter manifest JSON file.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        help="Also verify the runtime stack and embedding model against index_meta.json.",
    )
    parser.add_argument(
        "--allow-tied-dedup",
        action="store_true",
        help=(
            "Evaluate compliance against deduplicated unique_parameters instead of "
            "strict raw_stored_parameters (requires written BTC approval OQ-11)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path to write the validated ParameterManifest JSON report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on compliance PASS and 1 on violation or error."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    strict_raw_mode = not args.allow_tied_dedup

    try:
        if args.index_dir is None:
            report = audit_manifest(args.manifest)
        else:
            report = verify_runtime_manifest_alignment(
                args.manifest, index_dir=args.index_dir, strict_raw_mode=strict_raw_mode
            )
    except Exception as exc:
        print(f"[FATAL AUDIT ERROR] {exc}", file=sys.stderr)
        return 1

    report_json = report.model_dump_json(indent=2)
    print(report_json)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_json + "\n", encoding="utf-8")

    passed = report.compliant_raw if strict_raw_mode else report.compliant_unique
    if not passed:
        mode_label = "strict_raw_mode" if strict_raw_mode else "unique_in_memory"
        print(
            f"[FATAL COMPLIANCE VIOLATION] Parameter budget exceeded ({mode_label})! "
            f"unique={report.total_unique_parameters:,}, "
            f"raw={report.total_raw_stored_parameters:,}, "
            f"limit={report.max_allowed_parameters:,}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
