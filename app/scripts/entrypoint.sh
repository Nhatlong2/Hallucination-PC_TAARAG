#!/usr/bin/env bash
# PC-TAARAG — Fail-Fast 5-Step Competition Boot Entrypoint (M4-T05 / DEPLOYMENT_GUIDE.md §5.1)
# STRICTLY LF Unix line endings (no CRLF). Enforces CON-001, CON-004, CON-009, TC-OFF-002.

set -euo pipefail

APP_DIR="${PC_TAARAG_APP_DIR:-/app}"
MODELS_DIR="${PC_TAARAG_MODELS_DIR:-/models}"
INDEX_DIR="${PC_TAARAG_INDEX_DIR:-/data/index}"
LOG_DIR="${PC_TAARAG_LOG_DIR:-/logs}"
READY_FILE="${PC_TAARAG_READY_FILE:-/tmp/pc_taarag_ready.json}"

# Resolve parameter manifest path (prefers explicit PARAMETER_MANIFEST, then /models/parameter_manifest.json)
if [[ -n "${PARAMETER_MANIFEST:-}" ]]; then
  MANIFEST_PATH="${PARAMETER_MANIFEST}"
elif [[ -f "${MODELS_DIR}/parameter_manifest.json" ]]; then
  MANIFEST_PATH="${MODELS_DIR}/parameter_manifest.json"
elif [[ -f "${MODELS_DIR}/parameter_manifest.stack_b.json" ]]; then
  MANIFEST_PATH="${MODELS_DIR}/parameter_manifest.stack_b.json"
else
  MANIFEST_PATH="${MODELS_DIR}/parameter_manifest.json"
fi

echo "[ENTRYPOINT] PC-TAARAG Boot Sequence (ENV=${PC_TAARAG_ENV:-competition}, PROFILE=${PC_TAARAG_HW_PROFILE:-TIER_MID})" >&2

# Guard: Hard-block TOOL_MODE=stub when PC_TAARAG_ENV=competition
if [[ "${PC_TAARAG_ENV:-competition}" == "competition" ]]; then
  if [[ "${PC_TAARAG_TOOL_MODE:-}" == "stub" || "${TOOL_MODE:-}" == "stub" ]]; then
    echo "[ENTRYPOINT FATAL] TOOL_MODE=stub is strictly forbidden when PC_TAARAG_ENV=competition." >&2
    exit 1
  fi
fi

# =============================================================================
# STEP 1: Hardware Probe -> /logs/boot.jsonl (never crashes on CPU-only host)
# =============================================================================
echo "[ENTRYPOINT 1/5] Probing hardware environment..." >&2
python3 - "${LOG_DIR}" <<'PYEOF'
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from src.observability.hw_monitor import HardwareMonitor

log_dir = Path(sys.argv[1])
snapshot = HardwareMonitor().probe_hardware()
record = {
    "timestamp_utc": datetime.now(UTC).isoformat(),
    "event_type": "boot_probe",
    "payload": snapshot.model_dump(mode="json"),
}
try:
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "boot.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
except OSError as exc:
    print(f"[ENTRYPOINT WARN] Could not write {log_dir / 'boot.jsonl'}: {exc}", file=sys.stderr)
print(
    f"[ENTRYPOINT 1/5] Hardware probed: gpu={snapshot.gpu_name or 'CPU-only'}, "
    f"cuda={snapshot.cuda_available}, ram_total_mb={snapshot.ram_total_mb}",
    file=sys.stderr,
)
PYEOF

# =============================================================================
# STEP 2: Integrity & SHA-256 Check (TC-OFF-002 — fail-fast on missing shards)
# =============================================================================
echo "[ENTRYPOINT 2/5] Running integrity & SHA-256 pre-flight check..." >&2
EXTRA_PREFLIGHT_ARGS=()
if [[ "${PC_TAARAG_ENV:-competition}" == "competition" ]]; then
  if [[ ! -s "${INDEX_DIR}/SHA256SUMS" ]]; then
    echo "[ENTRYPOINT FATAL] Missing or empty ${INDEX_DIR}/SHA256SUMS in competition mode (S2-02)." >&2
    exit 1
  fi
  (cd "${INDEX_DIR}" && sha256sum -c SHA256SUMS >&2)
  EXTRA_PREFLIGHT_ARGS+=(--require-index)
elif [[ -f "${INDEX_DIR}/SHA256SUMS" ]]; then
  (cd "${INDEX_DIR}" && sha256sum -c SHA256SUMS >&2)
fi

python3 "${APP_DIR}/scripts/healthcheck.py" \
  --preflight \
  --models-dir "${MODELS_DIR}" \
  --manifest "${MANIFEST_PATH}" \
  --index-dir "${INDEX_DIR}" \
  "${EXTRA_PREFLIGHT_ARGS[@]}" >&2

# =============================================================================
# STEP 3: Strict Raw Parameter Compliance Gate (<= 7,000,000,000 — TC-PARAM-001)
# =============================================================================
echo "[ENTRYPOINT 3/5] Auditing neural parameters (strict raw mode <= 7B)..." >&2
python3 "${APP_DIR}/scripts/count_parameters.py" "${MANIFEST_PATH}" >&2

# =============================================================================
# STEP 4: Pre-warm Core Runtime, 16 P0 Tools & Optional Index Sanity Check
# =============================================================================
echo "[ENTRYPOINT 4/5] Pre-warming core runtime and verifying P0 schemas..." >&2
python3 - "${INDEX_DIR}" <<'PYEOF'
import sys
from pathlib import Path
from src.config.loader import load_app_config
from src.ingestion.docstore import SQLiteDocStore
from src.tools.schemas import P0_TOOL_SCHEMAS

cfg = load_app_config()
assert len(P0_TOOL_SCHEMAS) == 16, f"Expected 16 P0 schemas, got {len(P0_TOOL_SCHEMAS)}"
idx_dir = Path(sys.argv[1])
db_path = idx_dir / "docstore.sqlite"
if db_path.is_file():
    with SQLiteDocStore.open_readonly(db_path) as store:
        n_children = len(store.iter_all_children())
    print(f"[ENTRYPOINT 4/5] Pre-warmed docstore.sqlite ({n_children} child chunks, p0_tools={len(P0_TOOL_SCHEMAS)}).", file=sys.stderr)
else:
    print(
        f"[ENTRYPOINT 4/5] Core runtime pre-warmed (stack={cfg.stack_profile}, "
        f"strict_raw_mode={cfg.strict_raw_mode}, p0_tools={len(P0_TOOL_SCHEMAS)}).",
        file=sys.stderr,
    )
PYEOF

# =============================================================================
# STEP 5: Ready Marker & Handoff to Primary Command
# =============================================================================
python3 - "${READY_FILE}" "${MANIFEST_PATH}" <<'PYEOF'
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

ready_path = Path(sys.argv[1])
manifest_path = sys.argv[2]
ready_path.parent.mkdir(parents=True, exist_ok=True)
ready_path.write_text(
    json.dumps(
        {
            "ready": True,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "env": os.environ.get("PC_TAARAG_ENV", "competition"),
            "hw_profile": os.environ.get("PC_TAARAG_HW_PROFILE", "TIER_MID"),
            "manifest_path": manifest_path,
        },
        indent=2,
    ) + "\n",
    encoding="utf-8",
)
PYEOF
echo "[ENTRYPOINT 5/5] System HEALTHY. Executing command: $*" >&2

exec "$@"
