#!/usr/bin/env python3
"""Hardware Profile Selector for BTC competition day (M7-T01 / DEPLOYMENT_GUIDE.md §1 & §5).

Detects the real GPU VRAM (via ``HardwareMonitor.probe_hardware()`` which wraps
``pynvml`` / ``torch.cuda`` / ``nvidia-smi``) and recommends one of the four packaged
hardware profiles, together with the exact Compose files and environment variables to
launch the offline stack in well under 2 minutes:

=========================  ==========================  =============================
VRAM detected              Profile                     Compose file
=========================  ==========================  =============================
``>= 40 GB``               ``TIER_HIGH``               ``docker-compose.offline.yml``
``20 - 39.99 GB``          ``TIER_MID``                ``docker-compose.offline.yml``
``12 - 19.99 GB``          ``TIER_LOW``                ``docker-compose.llama.yml``
``< 12 GB`` / no GPU       ``TIER_CPU_FALLBACK``       ``docker-compose.cpu.yml``
=========================  ==========================  =============================

``PC_TAARAG_HW_PROFILE`` (or ``--profile``) always overrides auto-detection. Stack A is never
emitted: every profile only enables strict-7B eligible stacks (``stack_b`` default).

This script adds **0 neural parameters** and performs no network access.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config.loader import (  # noqa: E402
    HW_PROFILE_FILE_MAP,
    HardwareProfileConfig,
    load_hardware_profile,
    resolve_hw_profile_name,
)

HW_PROFILES_DIR = REPO_ROOT / "configs" / "hw_profiles"

# DEPLOYMENT_GUIDE.md §1 VRAM thresholds (GB). GPUs report slightly less than their marketing
# capacity (e.g. 39.6 GB for a "40 GB" A100), so a small tolerance is applied on detection.
TIER_HIGH_MIN_VRAM_GB = 40.0
TIER_MID_MIN_VRAM_GB = 20.0
TIER_LOW_MIN_VRAM_GB = 12.0
VRAM_TOLERANCE_GB = 0.75

PROFILE_COMPOSE_FILES: dict[str, str] = {
    "TIER_HIGH": "docker-compose.offline.yml",
    "TIER_MID": "docker-compose.offline.yml",
    "TIER_LOW": "docker-compose.llama.yml",
    "TIER_CPU_FALLBACK": "docker-compose.cpu.yml",
}

VALID_PROFILES: tuple[str, ...] = tuple(HW_PROFILE_FILE_MAP.keys())


def classify_vram_gb(vram_gb: float | None) -> str:
    """Map detected VRAM (GB) to a hardware profile name (``None`` / ``<12 GB`` -> CPU)."""
    if vram_gb is None or vram_gb <= 0.0:
        return "TIER_CPU_FALLBACK"
    effective = float(vram_gb) + VRAM_TOLERANCE_GB
    if effective >= TIER_HIGH_MIN_VRAM_GB:
        return "TIER_HIGH"
    if effective >= TIER_MID_MIN_VRAM_GB:
        return "TIER_MID"
    if effective >= TIER_LOW_MIN_VRAM_GB:
        return "TIER_LOW"
    return "TIER_CPU_FALLBACK"


def _resolve_compose_file(profile_name: str, llm_engine: str) -> str:
    """Resolve the matching Compose manifest for ``(profile_name, llm_engine)``."""
    if profile_name == "TIER_CPU_FALLBACK":
        return "docker-compose.cpu.yml"
    if llm_engine == "llama-server":
        return "docker-compose.llama.yml"
    return "docker-compose.offline.yml"


def _profile_env(
    profile: HardwareProfileConfig,
    *,
    llm_engine: str | None = None,
) -> dict[str, str]:
    """Derive Compose interpolation variables from the validated profile YAML."""
    effective_engine = llm_engine or profile.llm_engine
    env: dict[str, str] = {
        "PC_TAARAG_HW_PROFILE": profile.profile_name,
        "PC_TAARAG_LLM_ENGINE": effective_engine,
        "PC_TAARAG_ENV": "competition",
    }
    if effective_engine == "vllm":
        env["VLLM_MAX_MODEL_LEN"] = str(profile.max_model_len)
        env["VLLM_GPU_MEMORY_UTILIZATION"] = f"{profile.gpu_memory_utilization:.2f}"
    elif profile.profile_name == "TIER_CPU_FALLBACK":
        env["LLAMA_CTX_SIZE"] = str(profile.max_model_len)
        env["LLAMA_N_GPU_LAYERS"] = "0"
    else:
        env["LLAMA_CTX_SIZE"] = str(profile.max_model_len)
        env["LLAMA_N_GPU_LAYERS"] = "99"
    return env


def select_profile(
    *,
    vram_gb: float | None,
    ram_gb: float | None = None,
    override: str | None = None,
    llm_engine: str | None = None,
    profiles_dir: Path = HW_PROFILES_DIR,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Return the full deployment recommendation (profile, compose files, env, command)."""
    warnings: list[str] = []
    if override is not None and override.strip():
        profile_name = resolve_hw_profile_name(override)
        source = "override"
    else:
        profile_name = classify_vram_gb(vram_gb)
        source = "auto_detect"

    profile = load_hardware_profile(profile_name, profiles_dir)
    if "stack_a" in profile.allowed_stacks:  # pragma: no cover - guarded by config schema
        raise RuntimeError("Stack A is INELIGIBLE under strict 7B and must never be enabled.")

    effective_engine = profile.llm_engine
    effective_precision = profile.weight_precision
    if llm_engine is not None and llm_engine.strip():
        req_engine = llm_engine.strip().lower()
        supported_engines = [profile.llm_engine]
        if profile.fallback_llm_engine:
            supported_engines.append(profile.fallback_llm_engine)
        if req_engine not in supported_engines:
            raise ValueError(
                f"llm_engine={req_engine!r} is not supported for {profile_name} "
                f"(supported: {supported_engines})."
            )
        effective_engine = req_engine
        if req_engine == profile.fallback_llm_engine and profile.fallback_weight_precision:
            effective_precision = profile.fallback_weight_precision

    if source == "override" and vram_gb is not None and vram_gb > 0:
        detected = classify_vram_gb(vram_gb)
        if detected != profile_name:
            warnings.append(
                f"Override {profile_name} differs from VRAM-detected profile {detected} "
                f"({vram_gb:.1f} GB); verify GPU memory before launching."
            )
    if ram_gb is not None and ram_gb + 0.5 < profile.min_ram_gb:
        warnings.append(
            f"Detected RAM {ram_gb:.1f} GB is below the {profile.min_ram_gb:.0f} GB "
            f"recommended for {profile_name}."
        )

    compose_file = _resolve_compose_file(profile_name, effective_engine)
    env = _profile_env(profile, llm_engine=effective_engine)
    env_file = ".env.hw"
    prefix = f"{base_dir.as_posix()}/" if base_dir is not None else ""
    command = (
        f"docker compose -f {prefix}{compose_file} --env-file {prefix}{env_file} up -d"
    )
    return {
        "profile": profile_name,
        "selection_source": source,
        "detected_vram_gb": None if vram_gb is None else round(float(vram_gb), 2),
        "detected_ram_gb": None if ram_gb is None else round(float(ram_gb), 2),
        "llm_engine": effective_engine,
        "weight_precision": effective_precision,
        "allowed_stacks": list(profile.allowed_stacks),
        "default_stack": profile.default_stack,
        "compose_file": compose_file,
        "env_file": env_file,
        "env": env,
        "command": command,
        "warnings": warnings,
    }


def render_env_file(decision: Mapping[str, Any]) -> str:
    """Render ``KEY=VALUE`` lines accepted by ``docker compose --env-file``."""
    lines = [
        "# PC-TAARAG hardware profile (generated by scripts/select_hw_profile.py)",
        f"# profile={decision['profile']} source={decision['selection_source']}",
    ]
    for key, value in decision["env"].items():
        lines.append(f"{key}={value}")
    return "\n".join(lines) + "\n"


def probe_vram_ram_gb() -> tuple[float | None, float | None, bool]:
    """Probe real hardware without ever raising (returns ``vram_gb, ram_gb, cuda``)."""
    from src.observability.hw_monitor import HardwareMonitor

    snap = HardwareMonitor().probe_hardware()
    vram_gb = None if snap.vram_total_mb is None else snap.vram_total_mb / 1024.0
    ram_gb = None if snap.ram_total_mb is None else snap.ram_total_mb / 1024.0
    return vram_gb, ram_gb, bool(snap.cuda_available)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select the PC-TAARAG hardware profile and emit docker compose commands."
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Force a profile (TIER_HIGH|TIER_MID|TIER_LOW|TIER_CPU_FALLBACK). "
        "Defaults to PC_TAARAG_HW_PROFILE, then VRAM auto-detection.",
    )
    parser.add_argument(
        "--auto-detect",
        action="store_true",
        help=(
            "Explicitly run hardware auto-detection (ignores ambient "
            "PC_TAARAG_HW_PROFILE unless --profile is set)."
        ),
    )
    parser.add_argument(
        "--llm-engine",
        choices=["vllm", "llama-server"],
        default=None,
        help=(
            "Optional serving engine override supported by the selected profile "
            "(e.g. 'vllm' AWQ on TIER_LOW)."
        ),
    )
    parser.add_argument("--vram-gb", type=float, default=None, help="Simulate detected VRAM (GB).")
    parser.add_argument("--ram-gb", type=float, default=None, help="Simulate detected RAM (GB).")
    parser.add_argument(
        "--format",
        choices=["json", "env", "command"],
        default="json",
        help="Output format: full JSON decision, KEY=VALUE env file, or docker compose command.",
    )
    parser.add_argument(
        "--write-env",
        type=Path,
        default=None,
        help="Write the generated Compose env file (default name: .env.hw) to this path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    vram_gb, ram_gb = args.vram_gb, args.ram_gb
    if vram_gb is None:
        probed_vram, probed_ram, cuda_ok = probe_vram_ram_gb()
        vram_gb = probed_vram if cuda_ok else None
        ram_gb = ram_gb if ram_gb is not None else probed_ram

    if args.profile:
        override = args.profile
    elif args.auto_detect:
        override = None
    else:
        override = os.environ.get("PC_TAARAG_HW_PROFILE", "").strip() or None
    engine_override = args.llm_engine or (
        None if args.auto_detect else (os.environ.get("PC_TAARAG_LLM_ENGINE", "").strip() or None)
    )
    try:
        decision = select_profile(
            vram_gb=vram_gb,
            ram_gb=ram_gb,
            override=override,
            llm_engine=engine_override,
        )
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    for warning in decision["warnings"]:
        print(f"[WARN] {warning}", file=sys.stderr)

    if args.write_env is not None:
        args.write_env.parent.mkdir(parents=True, exist_ok=True)
        args.write_env.write_text(render_env_file(decision), encoding="utf-8")

    if args.format == "env":
        sys.stdout.write(render_env_file(decision))
    elif args.format == "command":
        print(shlex.join(shlex.split(decision["command"])))
    else:
        print(json.dumps(decision, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
