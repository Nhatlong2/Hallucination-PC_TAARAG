#!/usr/bin/env python3
"""Localhost Web Demo Server for PC-TAARAG (AI4Industry Challenge 2026).

Serves the demo and its offline browser OCR worker on the same origin as
``GET /health`` and ``POST /predict``. Captured frames stay in the browser.

Design guarantees:
- ``demo/`` is excluded from the official BTC submission package by
  ``scripts/package_submission.py``'s allowlist.
- Competition endpoints ``GET /health`` and ``POST /predict`` preserve exact BTC
  contracts (``{"question_id", "answer"}``).
- Each inference turn invokes the real ``PredictService`` / active Stack B pipeline
  (defaulting to the top-ranked Colab OCR v3 ``Adaptive Fast-Path`` profile, with live
  selection across the 4 top Colab configurations and additional Stack B profiles)
  **exactly once**; ``GET /api/demo/trace`` is strictly read-only.
- ``GET /api/demo/status`` only reports ``real_inference_ready = True`` when preflight
  (weights/manifest/index) passes AND the local LLM backend responds with the expected
  served model name and configured GGUF file, if specified.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.healthcheck import (  # noqa: E402
    DEFAULT_READY_FILE,
    REQUIRED_OFFLINE_ENV_VARS,
    verify_preflight_integrity,
)
from scripts.run_batch import _resolve_default_path, enforce_real_tool_mode_guard  # noqa: E402

from demo.cancellation import (  # noqa: E402
    CANCEL_ON_DISCONNECT_HEADER,
    CancellableDemoTransport,
    cancel_on_disconnect,
)
from demo.profiles import (  # noqa: E402
    DEFAULT_DEMO_PIPELINE_PROFILE_ID,
    DEFAULT_FAST_PATH_RERANK_THRESHOLD,
    DEMO_EXEC_TOKEN_META_KEY,
    DEMO_PIPELINE_PROFILE_IDS,
    DEMO_PROFILE_META_KEY,
    DemoPipelineRouter,
    resolve_demo_profile_id,
    validate_fast_path_threshold,
)
from src.adapters.btc_io import BTCIOAdapter  # noqa: E402
from src.adapters.http_server import (  # noqa: E402
    DEFAULT_HOST,
    DEFAULT_PORT,
    MAX_BODY_BYTES,
    PredictService,
    build_sanitized_trace,
)
from src.contracts.models import (  # noqa: E402
    MAX_ALLOWED_PARAMETERS,
    AgentState,
    FinalAnswer,
)
from src.ingestion.build_index import verify_index_sha256sums  # noqa: E402

DEMO_DIR = Path(__file__).resolve().parent
WEB_DIR = DEMO_DIR / "web"
FIXTURES_PATH = DEMO_DIR / "fixtures" / "demo_cases.json"
_SAFE_FIGURE_NAME_RE = re.compile(r"^hinh_\d+_\d+\.png$")
_SAFE_MASCOT_NAME_RE = re.compile(r"^(idle|thinking|formula|confident|cautious)\.webp$")


def _resolve_figures_dir() -> Path:
    env_dir = os.environ.get("PC_TAARAG_FIGURES_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    for cand in (
        Path("/app/assets/figures"),
        REPO_ROOT / "assets" / "figures",
        REPO_ROOT.parent / "assets" / "figures",
    ):
        if cand.is_dir():
            return cand
    return REPO_ROOT / "assets" / "figures"


def _resolve_mascot_dir() -> Path:
    env_dir = os.environ.get("PC_TAARAG_MASCOT_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    for cand in (
        Path("/app/assets/mascot"),
        REPO_ROOT / "assets" / "mascot",
        REPO_ROOT.parent / "assets" / "mascot",
    ):
        if cand.is_dir():
            return cand
    return REPO_ROOT / "assets" / "mascot"


def _extract_answer_confidence(answer: FinalAnswer) -> tuple[float | None, dict[str, float]]:
    """Extract normalized top fusion confidence and per-option scores from FinalAnswer."""
    scores: dict[str, float] = {}
    if isinstance(answer.fusion_scores, dict):
        for raw_key, raw_val in answer.fusion_scores.items():
            lbl = raw_key.value if hasattr(raw_key, "value") else str(raw_key)
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                continue
            if math.isfinite(val):
                scores[lbl] = round(val, 4)
    if not scores:
        return None, {}
    selected = [
        lbl.value if hasattr(lbl, "value") else str(lbl)
        for lbl in (answer.answers or [answer.answer])
    ]
    selected_vals = [scores[s] for s in selected if s in scores]
    if len(selected) > 1 and selected_vals:
        conf = min(1.0, round(sum(selected_vals), 4))
    else:
        conf = round(max(scores.values()), 4)
    return max(0.0, min(1.0, conf)), scores


class _ConfidenceStore:
    """Thread-safe bounded cache of top fusion confidence per question_id for demo UI."""

    def __init__(self, max_entries: int = 64) -> None:
        self._lock = threading.Lock()
        self._max_entries = max(1, int(max_entries))
        self._records: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def record(self, answer: FinalAnswer) -> None:
        conf, scores = _extract_answer_confidence(answer)
        if conf is None and not scores:
            return
        qid = str(answer.question_id)
        with self._lock:
            self._records[qid] = {"confidence": conf, "fusion_scores": scores}
            self._records.move_to_end(qid)
            while len(self._records) > self._max_entries:
                self._records.popitem(last=False)

    def enrich(self, trace: dict[str, Any]) -> dict[str, Any]:
        qid = str(trace.get("question_id") or "").strip()
        if not qid:
            return trace
        with self._lock:
            rec = self._records.get(qid)
        if rec is None:
            return trace
        enriched = dict(trace)
        if enriched.get("confidence") is None and rec.get("confidence") is not None:
            enriched["confidence"] = rec["confidence"]
        if not enriched.get("fusion_scores") and rec.get("fusion_scores"):
            enriched["fusion_scores"] = dict(rec["fusion_scores"])
        return enriched


def _resolve_model_dir(
    models_dir: Path,
    preferred_names: Sequence[str],
    fallback_paths: Sequence[str],
) -> Path:
    for name in preferred_names:
        cand = models_dir / name
        if cand.is_dir():
            return cand
    for raw in fallback_paths:
        p = Path(raw)
        if p.is_dir():
            return p
    return models_dir / preferred_names[0]

# These bytes correspond to the audited Vietnamese LSTM in the OCR manifest.
OCR_RAW_PARAMETERS = 418_314
OCR_SHA256 = {
    "ocr/vie.traineddata": "79df64caf7bcfb2a27df5042ecb6121e196eada34da774956995747636d5bfa1",
    "ocr/tesseract-core-simd-lstm.js": (
        "be3504705d7111d1d1f3f7f9dff326c26d334031ede36e31c4d3cf883027e982"
    ),
    "ocr/tesseract-core-simd-lstm.wasm": (
        "187d76742dfc0d8929f0b49a619f145bb6370730776c7bd0d3e20c6b2098808d"
    ),
}
OCR_WORKER_PATH = "/assets/ocr/recognizer.worker.js"
OCR_WORKER_CSP = "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'"

ALLOWED_STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/assets/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/assets/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/assets/ocr/ocr.js": ("ocr/ocr.js", "text/javascript; charset=utf-8"),
    "/assets/ocr/recognition.js": ("ocr/recognition.js", "text/javascript; charset=utf-8"),
    OCR_WORKER_PATH: ("ocr/recognizer.worker.js", "text/javascript; charset=utf-8"),
    "/assets/ocr/tesseract-core-simd-lstm.js": (
        "ocr/tesseract-core-simd-lstm.js",
        "text/javascript; charset=utf-8",
    ),
    "/assets/ocr/tesseract-core-simd-lstm.wasm": (
        "ocr/tesseract-core-simd-lstm.wasm",
        "application/wasm",
    ),
    "/assets/ocr/vie.traineddata": ("ocr/vie.traineddata", "application/octet-stream"),
}

STRICT_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "worker-src 'self'; "
    "media-src 'self' blob:; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "font-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)

COMPETITION_DEADLINE_S = 90
DEMO_DEFAULT_HARD_TIMEOUT_S = 120.0
DEMO_MAX_HARD_TIMEOUT_S = 180.0


def enforce_offline_env_defaults() -> dict[str, str]:
    """Lock offline & no-telemetry environment variables for demo runtime."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    applied: dict[str, str] = {}
    for key, expected in REQUIRED_OFFLINE_ENV_VARS.items():
        os.environ[key] = expected
        applied[key] = expected
    return applied


def _is_allowed_local_backend_url(url: str) -> bool:
    """Permit backend health probes only to loopback or internal Docker service hostnames."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host in {"127.0.0.1", "localhost", "::1", "local-llm-server", "pc-taarag-llm"}:
        return True
    # Allow private single-label Docker Compose service names (no dots)
    return "." not in host and all(ch.isalnum() or ch in "-_" for ch in host)


def probe_local_llm_backend(
    base_url: str,
    *,
    expected_model: str = "main-agent",
    expected_model_file: str | None = None,
    timeout_s: float = 2.5,
) -> dict[str, Any]:
    """Check the served alias and optionally the llama.cpp model file from ``/props``."""
    clean_base = base_url.rstrip("/")
    if not _is_allowed_local_backend_url(clean_base):
        return {
            "reachable": False,
            "model_matched": False,
            "served_models": [],
            "error": "Disallowed non-local LLM backend URL.",
        }

    models_url = clean_base if clean_base.endswith("/models") else f"{clean_base}/models"
    req = urllib.request.Request(models_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                return {
                    "reachable": False,
                    "model_matched": False,
                    "served_models": [],
                    "error": f"LLM /models HTTP {resp.status}",
                }
            payload = json.loads(raw)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return {
            "reachable": False,
            "model_matched": False,
            "served_models": [],
            "error": f"Không kết nối được Local LLM backend: {type(exc).__name__}",
        }

    served: list[str] = []
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("id"):
                    served.append(str(item["id"]))
        models_alt = payload.get("models")
        if isinstance(models_alt, list):
            for item in models_alt:
                if isinstance(item, dict) and (item.get("name") or item.get("model")):
                    served.append(str(item.get("name") or item.get("model")))
    deduped = sorted(set(served))
    matched = expected_model in deduped
    result: dict[str, Any] = {
        "reachable": True,
        "model_matched": matched,
        "served_models": deduped,
        "error": None
        if matched
        else (
            f"Backend đã chạy nhưng chưa phục vụ đúng model '{expected_model}' "
            f"(hiện có: {', '.join(deduped) or 'không có'})."
        ),
    }
    if matched and expected_model_file is not None:
        props_url = clean_base.removesuffix("/models").removesuffix("/v1") + "/props"
        req = urllib.request.Request(props_url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
                props = json.loads(resp.read(128 * 1024))
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            props = None
        if isinstance(props, dict) and isinstance(props.get("model_path"), str):
            loaded_file = props["model_path"]
            result["served_model_file"] = PurePosixPath(loaded_file).name
            result["served_model_precision"] = props.get("model_ftype")
            result["model_matched"] = loaded_file == expected_model_file
        else:
            result["model_matched"] = False
        if not result["model_matched"]:
            result["error"] = (
                "Backend không xác nhận tệp mô hình "
                f"{PurePosixPath(expected_model_file).name}."
            )
    return result


def load_demo_fixtures(path: Path = FIXTURES_PATH) -> dict[str, Any]:
    """Load synthetic demonstration cases (keeping answer keys separate from payloads)."""
    if not path.is_file():
        return {"fixture_version": "0.0.0", "cases": []}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        return {"fixture_version": "0.0.0", "cases": []}
    return data


def read_sanitized_trace_from_audit(
    audit_path: Path,
    *,
    run_id: str,
    question_id: str,
    adapter: BTCIOAdapter,
) -> dict[str, Any] | None:
    """Fallback read-only trace lookup from ``audit_{run_id}.jsonl`` matching run & question."""
    if not audit_path.is_file():
        return None
    matched_row: dict[str, Any] | None = None
    try:
        for line in audit_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                isinstance(obj, dict)
                and obj.get("event_type") == "question_completed"
                and obj.get("run_id") == run_id
                and obj.get("question_id") == question_id
            ):
                matched_row = obj
    except OSError:
        return None

    if matched_row is None:
        return None
    payload = matched_row.get("payload")
    if not isinstance(payload, dict):
        return None
    fa_raw = payload.get("final_answer")
    st_raw = payload.get("agent_state")
    if not isinstance(fa_raw, dict):
        return None
    try:
        final_answer = FinalAnswer.model_validate(fa_raw)
        agent_state = AgentState.model_validate(st_raw) if isinstance(st_raw, dict) else None
    except Exception:  # noqa: BLE001
        return None

    formatted = adapter.format_single_question_response(final_answer)
    trace = build_sanitized_trace(
        trace_id=f"audit-{run_id}-{question_id}",
        run_id=run_id,
        answer=final_answer,
        state=agent_state,
        adapter_response=formatted,
        elapsed_ms=final_answer.metrics.total_latency_ms,
        multi_answer_format=adapter.multi_answer_format,
        lowercase_label=adapter.lowercase_label,
    )
    conf, scores = _extract_answer_confidence(final_answer)
    if conf is not None:
        trace["confidence"] = conf
    if scores:
        trace["fusion_scores"] = scores
    return trace


class DemoStatusProvider:
    """Computes truthful real-inference readiness without ever fabricating status."""

    def __init__(
        self,
        *,
        service: PredictService,
        mode: str,
        base_url: str,
        expected_model: str,
        models_dir: Path,
        manifest_path: Path,
        index_dir: Path,
        expected_model_file: str | None = None,
        llm_probe_fn: Callable[[], dict[str, Any]] | None = None,
        preflight_fn: Callable[[], dict[str, Any]] | None = None,
        parameter_summary: dict[str, Any] | None = None,
        pipeline_router: DemoPipelineRouter | None = None,
    ) -> None:
        self._service = service
        self._mode = mode
        self._base_url = base_url
        self._expected_model = expected_model
        self._expected_model_file = expected_model_file
        self._models_dir = models_dir
        self._manifest_path = manifest_path
        self._index_dir = index_dir
        self._llm_probe_fn = llm_probe_fn
        self._preflight_fn = preflight_fn
        self._pipeline_router = pipeline_router
        self._parameter_summary = parameter_summary or {
            "stack_profile": "stack_b",
            "verifier_enabled": False,
            "max_allowed_parameters": MAX_ALLOWED_PARAMETERS,
            "verified_raw_parameters": None,
            "demo_added_neural_parameters": 0,
        }
        self._cached_preflight: dict[str, Any] | None = None
        self._cached_preflight_ts: float = 0.0

    def _check_boot_ready_marker(self) -> dict[str, Any] | None:
        """Fast-path check reusing entrypoint.sh's boot-verified preflight + live index SHA."""
        if not DEFAULT_READY_FILE.is_file():
            return None
        try:
            marker = json.loads(DEFAULT_READY_FILE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(marker, dict) or marker.get("ready") is not True:
            return None
        if not (self._models_dir.is_dir() and self._manifest_path.is_file()):
            return None
        idx_res = verify_index_sha256sums(self._index_dir, require_complete=True)
        if not idx_res.get("passed"):
            return {
                "passed": False,
                "errors": [f"Index SHA256SUMS failed: {idx_res.get('mismatches') or 'missing'}"],
            }
        return {"passed": True, "errors": [], "source": "entrypoint_ready_marker_plus_index_sha"}

    def _run_preflight(self, *, refresh: bool = False) -> dict[str, Any]:
        if not refresh and self._cached_preflight is not None:
            return self._cached_preflight
        if self._preflight_fn is not None:
            res = self._preflight_fn()
        else:
            fast = None if refresh else self._check_boot_ready_marker()
            if fast is not None:
                res = fast
            else:
                res = verify_preflight_integrity(
                    models_dir=self._models_dir,
                    manifest_path=self._manifest_path,
                    index_dir=self._index_dir,
                    require_index=True,
                )
        self._cached_preflight = res
        self._cached_preflight_ts = time.monotonic()
        return res

    def _read_index_version(self) -> str | None:
        meta_path = self._index_dir / "index_meta.json"
        if not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        except Exception:  # noqa: BLE001
            return None
        if isinstance(meta, dict):
            ver = str(meta.get("index_version") or "").strip()
            if ver:
                return ver
        return None

    def _probe_llm(self) -> dict[str, Any]:
        if self._llm_probe_fn is not None:
            return self._llm_probe_fn()
        return probe_local_llm_backend(
            self._base_url,
            expected_model=self._expected_model,
            expected_model_file=self._expected_model_file,
        )

    def get_status(self, *, refresh: bool = False) -> dict[str, Any]:
        health = self._service.health()
        missing: list[str] = []

        if self._mode == "fixture_mock":
            preflight_ok = False
            llm_info = {
                "reachable": False,
                "model_matched": False,
                "served_models": [],
                "error": "Đang chạy chế độ Fixture Smoke Test (KHÔNG phải suy luận thật).",
            }
            missing.append(
                "Chế độ Fixture Smoke Test đang bật — tắt cờ --fixture-smoke-mode "
                "để chạy suy luận thật."
            )
            real_ready = False
        else:
            preflight = self._run_preflight(refresh=refresh)
            preflight_ok = bool(preflight.get("passed"))
            if not preflight_ok:
                for err in preflight.get("errors", [])[:4]:
                    missing.append(f"Preflight: {str(err)[:160]}")
            llm_info = self._probe_llm()
            if not llm_info.get("reachable"):
                missing.append(str(llm_info.get("error") or "Local LLM backend chưa phản hồi."))
            elif not llm_info.get("model_matched"):
                missing.append(
                    str(
                        llm_info.get("error")
                        or f"Model '{self._expected_model}' chưa được phục vụ trên backend."
                    )
                )
            real_ready = bool(
                preflight_ok and llm_info.get("reachable") and llm_info.get("model_matched")
            )

        offline_ok = all(
            os.environ.get(k) == v for k, v in REQUIRED_OFFLINE_ENV_VARS.items()
        )
        cfg_desc = (
            self._pipeline_router.describe_configs()
            if self._pipeline_router is not None
            else None
        )
        return {
            "http_ok": True,
            "mode": self._mode,
            "real_inference_ready": real_ready,
            "preflight_passed": preflight_ok,
            "llm_backend_reachable": bool(llm_info.get("reachable")),
            "served_model_matched": bool(llm_info.get("model_matched")),
            "served_models": list(llm_info.get("served_models") or []),
            "expected_model": self._expected_model,
            "served_model_file": llm_info.get("served_model_file"),
            "served_model_precision": llm_info.get("served_model_precision"),
            "missing_requirements": missing,
            "env": health["env"],
            "hw_profile": health["hw_profile"],
            "llm_backend": health["llm_backend"],
            "hard_timeout_s": health["hard_timeout_s"],
            "max_time_budget_s": min(
                self._service.max_hard_timeout_s,
                float(health["hard_timeout_s"]),
            ),
            "competition_deadline_s": COMPETITION_DEADLINE_S,
            "offline_locked": offline_ok,
            "index_version": self._read_index_version(),
            "adapter": self._service.adapter_config(),
            "parameter_budget": self._parameter_summary,
            "run_id": self._service.run_id,
            "switching_supported": cfg_desc is not None,
            "active_profile_id": cfg_desc["active_profile_id"] if cfg_desc is not None else None,
            "active_profile": cfg_desc["active_profile"] if cfg_desc is not None else None,
            "available_profiles": cfg_desc["profiles"] if cfg_desc is not None else [],
            "fast_path_rerank_threshold": (
                cfg_desc["fast_path_rerank_threshold"] if cfg_desc is not None else None
            ),
        }


def _make_demo_handler(
    *,
    service: PredictService,
    status_provider: DemoStatusProvider,
    web_dir: Path,
    fixtures_path: Path,
    audit_log_path: Path | None,
    pipeline_router: DemoPipelineRouter | None = None,
    figures_dir: Path | None = None,
    mascot_dir: Path | None = None,
    manifest_path: Path | None = None,
    confidence_store: _ConfidenceStore | None = None,
) -> type[BaseHTTPRequestHandler]:
    # The shared lab endpoint exposes only the competition profile. The
    # original local demo can still switch profiles and look up past runs.
    shared_web = os.environ.get("PC_TAARAG_BTC_WEB") == "1"
    resolved_figures_dir = (figures_dir or _resolve_figures_dir()).resolve()
    resolved_mascot_dir = (mascot_dir or _resolve_mascot_dir()).resolve()

    class _DemoHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "PC-TAARAG-Demo"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Never log question contents to stdout/stderr

        def _send_bytes(
            self,
            status: int,
            raw: bytes,
            content_type: str,
            *,
            extra_headers: dict[str, str] | None = None,
            csp: bool = False,
        ) -> None:
            self.send_response(int(status))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            has_cache_control = bool(
                extra_headers
                and any(k.lower() == "cache-control" for k in extra_headers)
            )
            if not has_cache_control:
                self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if csp:
                self.send_header("Content-Security-Policy", STRICT_CSP_HEADER)
                self.send_header(
                    "Permissions-Policy", "display-capture=(self), camera=(), microphone=()"
                )
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _send_json(
            self,
            status: int,
            body: dict[str, Any],
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self._send_bytes(
                status,
                raw,
                "application/json; charset=utf-8",
                extra_headers=extra_headers,
            )

        def _read_json_body(self) -> tuple[bool, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"Content-Length must be in 1..{MAX_BODY_BYTES} bytes."},
                )
                return False, None
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8-sig"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": f"Malformed JSON: {exc}"[:500]}
                )
                return False, None
            return True, payload

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)

            if path == "/health":
                self._send_json(HTTPStatus.OK, service.health())
                return

            if path == "/api/demo/status":
                refresh = query.get("refresh", ["0"])[0] in {"1", "true", "yes"}
                status = status_provider.get_status(refresh=refresh)
                if shared_web:
                    status["switching_supported"] = False
                    status["available_profiles"] = []
                self._send_json(HTTPStatus.OK, status)
                return

            if path == "/api/demo/audit":
                status = status_provider.get_status(refresh=False)
                audit_payload = _build_judge_audit_payload(
                    manifest_path=manifest_path,
                    figures_dir=resolved_figures_dir,
                    offline_locked=bool(status.get("offline_locked", True)),
                    index_version=status.get("index_version"),
                )
                self._send_json(HTTPStatus.OK, audit_payload)
                return

            if path.startswith("/assets/figures/"):
                fname = path[len("/assets/figures/") :]
                if not _SAFE_FIGURE_NAME_RE.fullmatch(fname):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid figure filename"})
                    return
                target = (resolved_figures_dir / fname).resolve()
                try:
                    target.relative_to(resolved_figures_dir)
                except ValueError:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
                    return
                if not target.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Figure not found"})
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    target.read_bytes(),
                    "image/png",
                    extra_headers={"Cache-Control": "public, max-age=86400"},
                )
                return

            if path.startswith("/assets/mascot/"):
                fname = path[len("/assets/mascot/") :]
                if not _SAFE_MASCOT_NAME_RE.fullmatch(fname):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid mascot filename"})
                    return
                target = (resolved_mascot_dir / fname).resolve()
                try:
                    target.relative_to(resolved_mascot_dir)
                except ValueError:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
                    return
                if not target.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Mascot sprite not found"})
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    target.read_bytes(),
                    "image/webp",
                    extra_headers={"Cache-Control": "public, max-age=86400"},
                    csp=True,
                )
                return

            if shared_web and path in {"/api/demo/configs", "/api/demo/fixtures"}:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            if path == "/api/demo/configs":
                if pipeline_router is not None:
                    self._send_json(HTTPStatus.OK, pipeline_router.describe_configs())
                else:
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "switching_supported": False,
                            "active_profile_id": None,
                            "default_profile_id": None,
                            "active_profile": None,
                            "fast_path_rerank_threshold": None,
                            "in_flight": False,
                            "priority_profile_ids": [],
                            "profiles": [],
                        },
                    )
                return

            if path == "/api/demo/fixtures":
                self._send_json(HTTPStatus.OK, load_demo_fixtures(fixtures_path))
                return

            if path == "/api/demo/trace":
                qid = (query.get("question_id", [""])[0] or "").strip() or None
                trace_id = (query.get("trace_id", [""])[0] or "").strip() or None
                req_run_id = (query.get("run_id", [""])[0] or "").strip() or None
                if shared_web and not trace_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "trace_id required"})
                    return
                trace = service.get_trace(
                    question_id=qid,
                    trace_id=trace_id,
                    run_id=req_run_id,
                )
                if (
                    not shared_web
                    and trace is None
                    and audit_log_path is not None
                    and qid is not None
                ):
                    adapter_cfg = service.adapter_config()
                    trace = read_sanitized_trace_from_audit(
                        audit_log_path,
                        run_id=req_run_id or service.run_id,
                        question_id=qid,
                        adapter=BTCIOAdapter(
                            lowercase_label=bool(adapter_cfg["lowercase_label"]),
                            multi_answer_format=adapter_cfg["multi_answer_format"],
                            multi_answer_delimiter=str(adapter_cfg["multi_answer_delimiter"]),
                        ),
                    )
                if trace is None:
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "found": False,
                            "trace": None,
                            "reason": "Chưa ghi nhận trace cho lượt này.",
                        },
                    )
                    return
                if pipeline_router is not None:
                    trace = pipeline_router.enrich_trace(
                        trace, trace_id=trace_id, question_id=qid
                    )
                if confidence_store is not None:
                    trace = confidence_store.enrich(trace)
                self._send_json(HTTPStatus.OK, {"found": True, "trace": trace})
                return

            if path in ALLOWED_STATIC_FILES:
                rel_name, mime = ALLOWED_STATIC_FILES[path]
                target = (web_dir / rel_name).resolve()
                try:
                    target.relative_to(web_dir.resolve())
                except ValueError:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
                    return
                if not target.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static asset not found"})
                    return
                content = target.read_bytes()
                expected = OCR_SHA256.get(rel_name)
                if expected and hashlib.sha256(content).hexdigest() != expected:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "OCR asset integrity failure"}
                    )
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    content,
                    mime,
                    csp=(path in {"/", "/index.html"}),
                    extra_headers=(
                        {"Content-Security-Policy": OCR_WORKER_CSP}
                        if path == OCR_WORKER_PATH else None
                    ),
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urllib.parse.urlsplit(self.path).path
            if shared_web:
                requested = self.headers.get("X-PC-TAARAG-Profile-Id", "").strip().lower()
                fixed_profile = (
                    pipeline_router.active_profile_id
                    if pipeline_router is not None
                    else DEFAULT_DEMO_PIPELINE_PROFILE_ID
                ).strip().lower()
                if path == "/api/demo/config" or (requested and requested != fixed_profile):
                    self.close_connection = True
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Fixed competition profile"})
                    return
            if path == "/api/demo/config":
                if pipeline_router is None:
                    self._send_json(
                        HTTPStatus.CONFLICT,
                        {
                            "error": (
                                "Chuyển đổi cấu hình runtime chưa được kích hoạt trên server này."
                            )
                        },
                    )
                    return
                ok, payload = self._read_json_body()
                if not ok:
                    return
                if not isinstance(payload, dict):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Request body must be a JSON object."},
                    )
                    return
                try:
                    result = pipeline_router.set_active_profile(payload.get("profile_id"))
                except ValueError as exc:
                    self._send_json(
                        HTTPStatus.UNPROCESSABLE_ENTITY,
                        {
                            "error": str(exc),
                            "valid_profile_ids": list(DEMO_PIPELINE_PROFILE_IDS),
                        },
                    )
                    return
                self._send_json(HTTPStatus.OK, result)
                return

            if path != "/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            ok, payload = self._read_json_body()
            if not ok:
                return

            exec_token: str | None = None
            snapshot_pid: str | None = None
            dispatch_payload: Any = payload
            if pipeline_router is not None:
                raw_hdr_pid = (self.headers.get("X-PC-TAARAG-Profile-Id") or "").strip()
                requested_pid: str | None = None
                if raw_hdr_pid:
                    try:
                        requested_pid = resolve_demo_profile_id(
                            raw_hdr_pid, allow_default_on_empty=False
                        )
                    except ValueError as exc:
                        self._send_json(
                            HTTPStatus.UNPROCESSABLE_ENTITY,
                            {
                                "error": str(exc),
                                "valid_profile_ids": list(DEMO_PIPELINE_PROFILE_IDS),
                            },
                        )
                        return
                if isinstance(payload, dict):
                    exec_token = uuid.uuid4().hex
                    snapshot_pid = pipeline_router.prepare_request(
                        exec_token, requested_profile_id=requested_pid
                    )
                    dispatch_payload = {
                        k: v
                        for k, v in payload.items()
                        if k not in {DEMO_EXEC_TOKEN_META_KEY, DEMO_PROFILE_META_KEY}
                    }
                    raw_meta = dispatch_payload.get("metadata")
                    if raw_meta is None:
                        dispatch_payload["metadata"] = {DEMO_EXEC_TOKEN_META_KEY: exec_token}
                    elif isinstance(raw_meta, dict):
                        cleaned_meta = {
                            k: v
                            for k, v in raw_meta.items()
                            if k not in {DEMO_EXEC_TOKEN_META_KEY, DEMO_PROFILE_META_KEY}
                        }
                        cleaned_meta[DEMO_EXEC_TOKEN_META_KEY] = exec_token
                        dispatch_payload["metadata"] = cleaned_meta
                    else:
                        dispatch_payload[DEMO_EXEC_TOKEN_META_KEY] = exec_token
                else:
                    snapshot_pid = requested_pid or pipeline_router.active_profile_id

            try:
                if self.headers.get(CANCEL_ON_DISCONNECT_HEADER) == "1":
                    with cancel_on_disconnect(self.connection) as wait_for_result:
                        status, body, trace_id = service.predict_with_trace_id(
                            dispatch_payload, wait_for_result=wait_for_result
                        )
                else:
                    status, body, trace_id = service.predict_with_trace_id(dispatch_payload)
            except asyncio.CancelledError:
                if pipeline_router is not None:
                    pipeline_router.discard_request(exec_token)
                self.close_connection = True
                return
            except Exception:
                if pipeline_router is not None and exec_token is not None:
                    pipeline_router.discard_request(exec_token)
                raise

            headers: dict[str, str] = {"X-PC-TAARAG-Run-Id": service.run_id}
            if trace_id:
                headers["X-PC-TAARAG-Trace-Id"] = trace_id
                if pipeline_router is not None:
                    executed_pid = pipeline_router.bind_trace_id(
                        trace_id,
                        question_id=str(body.get("question_id") or ""),
                        exec_token=exec_token,
                        fallback_profile_id=snapshot_pid,
                    )
                    headers["X-PC-TAARAG-Profile-Id"] = executed_pid
            elif pipeline_router is not None and exec_token is not None:
                pipeline_router.discard_request(exec_token)
            try:
                self._send_json(status, body, extra_headers=headers)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    return _DemoHandler


def _with_browser_ocr(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Include the same audited LSTM once, even with a combined deployment manifest."""
    revision = OCR_SHA256["ocr/vie.traineddata"]
    if not entries:
        return entries
    # A combined audit can refer to these same weights by their previous desktop name.
    other = [entry for entry in entries if entry.get("revision") != revision]
    traineddata = WEB_DIR / "ocr/vie.traineddata"
    verified = (
        traineddata.is_file() and hashlib.sha256(traineddata.read_bytes()).hexdigest() == revision
    )
    browser_ocr = {
        "component": "browser_ocr",
        "model_name": "tesseract-ocr/tessdata_fast/vie",
        "revision": revision,
        "is_neural": True,
        "estimated_raw_stored_parameters": OCR_RAW_PARAMETERS,
        "quantization_runtime": "int8",
        "license": "Apache-2.0",
        "verification_status": "VERIFIED_LOCAL" if verified else "OCR_CHECK_REQUIRED",
    }
    return [*other, browser_ocr]


def _build_judge_audit_payload(
    *,
    manifest_path: Path | None,
    figures_dir: Path,
    offline_locked: bool,
    index_version: str | None = None,
) -> dict[str, Any]:
    """Return structured parameter, license, figure, and air-gap audit data for judges."""
    models_out: list[dict[str, Any]] = []
    total_raw = 0
    max_allowed = MAX_ALLOWED_PARAMETERS
    manifest_ver = "2.0.0-l40s"
    if manifest_path is not None and manifest_path.is_file():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            max_allowed = int(raw.get("max_allowed_parameters", MAX_ALLOWED_PARAMETERS))
            manifest_ver = str(raw.get("manifest_version", manifest_ver))
            entries = [entry for entry in raw.get("components", []) if isinstance(entry, dict)]
            for entry in _with_browser_ocr(entries):
                p_raw = int(
                    entry.get("estimated_raw_stored_parameters")
                    or entry.get("raw_stored_parameters")
                    or 0
                )
                if entry.get("is_neural", True):
                    total_raw += p_raw
                models_out.append(
                    {
                        "component": str(entry.get("component", "")),
                        "model_name": str(entry.get("model_name", "")),
                        "is_neural": bool(entry.get("is_neural", True)),
                        "params_exact": p_raw,
                        "params_billions": round(p_raw / 1_000_000_000, 6),
                        "quantization_runtime": str(entry.get("quantization_runtime", "")),
                        "license": str(entry.get("license", "")),
                        "verification_status": str(entry.get("verification_status", "")),
                    }
                )
        except (OSError, TypeError, ValueError, AttributeError):
            # A partial manifest must never pass the parameter audit.
            models_out.clear()
            total_raw = 0
    fig_count = len(list(figures_dir.glob("*.png"))) if figures_dir.is_dir() else 0
    total_b = round(total_raw / 1_000_000_000, 6)
    allowed_lics = {"apache-2.0", "mit"}
    all_lic_ok = all(
        (m["license"].strip().lower() in allowed_lics) for m in models_out if m["is_neural"]
    )
    ocr_ok = all(m["verification_status"] != "OCR_CHECK_REQUIRED" for m in models_out)
    passed = (
        bool(models_out) and total_raw <= max_allowed and all_lic_ok and offline_locked and ocr_ok
    )
    return {
        "status": "PASS" if passed else "CHECK_REQUIRED",
        "passed": passed,
        "manifest_version": manifest_ver,
        "offline_locked": offline_locked,
        "index_version": index_version,
        "figures_count": fig_count,
        "safety_limit_billions": 6.0,
        "hard_limit_billions": round(max_allowed / 1_000_000_000, 3),
        "total_params_exact": total_raw,
        "total_params_billions": total_b,
        "models": models_out,
    }


def make_demo_server(
    *,
    service: PredictService,
    status_provider: DemoStatusProvider,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    web_dir: Path = WEB_DIR,
    fixtures_path: Path = FIXTURES_PATH,
    audit_log_path: Path | None = None,
    pipeline_router: DemoPipelineRouter | None = None,
    figures_dir: Path | None = None,
    mascot_dir: Path | None = None,
    manifest_path: Path | None = None,
    confidence_store: _ConfidenceStore | None = None,
) -> ThreadingHTTPServer:
    """Construct the same-origin localhost demo HTTP server (``port=0`` for tests)."""
    handler = _make_demo_handler(
        service=service,
        status_provider=status_provider,
        web_dir=web_dir,
        fixtures_path=fixtures_path,
        audit_log_path=audit_log_path,
        pipeline_router=pipeline_router,
        figures_dir=figures_dir,
        mascot_dir=mascot_dir,
        manifest_path=manifest_path,
        confidence_store=confidence_store,
    )
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def _read_manifest_param_summary(manifest_path: Path) -> dict[str, Any]:
    """Read Stack B manifest metadata (never claiming verified count without audit)."""
    summary: dict[str, Any] = {
        "stack_profile": "stack_b",
        "verifier_enabled": False,
        "max_allowed_parameters": MAX_ALLOWED_PARAMETERS,
        "verified_raw_parameters": None,
        "demo_added_neural_parameters": 0,
    }
    if manifest_path.is_file():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                summary["stack_profile"] = str(raw.get("stack_profile", "stack_b"))
                summary["max_allowed_parameters"] = int(
                    raw.get("max_allowed_parameters", MAX_ALLOWED_PARAMETERS)
                )
                neural = [entry for entry in raw.get("components", []) if entry.get("is_neural")]
                if neural:
                    neural = _with_browser_ocr(neural)
                    summary["demo_added_neural_parameters"] = OCR_RAW_PARAMETERS
                for entry in neural:
                    if entry.get("component") == "main_reasoning_agent":
                        summary["checkpoint_model_id"] = entry["model_name"]
                        summary["checkpoint_precision"] = entry["quantization_runtime"]
                if neural and all(
                    entry.get("verification_status") == "VERIFIED_LOCAL" for entry in neural
                ):
                    summary["verified_raw_parameters"] = sum(
                        int(
                            entry.get("estimated_raw_stored_parameters")
                            or entry["raw_stored_parameters"]
                        )
                        for entry in neural
                    )
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            summary["verified_raw_parameters"] = None
    recheck = REPO_ROOT / "docs/implementation/reports/M0-T04-param-audit.json"
    if manifest_path.name == "parameter_manifest.stack_b.json" and recheck.is_file():
        try:
            data = json.loads(recheck.read_text(encoding="utf-8-sig"))
            if data.get("compliant_raw") is True:
                summary["verified_raw_parameters"] = (
                    int(data["total_raw_stored_parameters"])
                    + summary["demo_added_neural_parameters"]
                )
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            return summary
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PC-TAARAG Localhost Demo Server (http://127.0.0.1:8080)."
    )
    parser.add_argument("--host", default=os.environ.get("PC_TAARAG_DEMO_HOST", DEFAULT_HOST))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("PC_TAARAG_DEMO_PORT", DEFAULT_PORT))
    )
    parser.add_argument("--hard-timeout-s", type=float, default=DEMO_DEFAULT_HARD_TIMEOUT_S)
    parser.add_argument("--soft-time-cap-s", type=float, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--hw-profile", default=None)
    parser.add_argument("--llm-backend", choices=["vllm", "llama-server"], default=None)
    parser.add_argument("--llm-timeout", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--bge-model-path", type=Path, default=None)
    parser.add_argument("--reranker-model-path", type=Path, default=None)
    parser.add_argument(
        "--base-url", default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
    )
    parser.add_argument("--model-name", default=os.environ.get("SERVED_MODEL_NAME", "main-agent"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--rrf-top-n", type=int, default=None)
    parser.add_argument("--rerank-top-k", type=int, default=None)
    parser.add_argument("--max-context-tokens", type=int, default=None)
    parser.add_argument("--rerank-max-length", type=int, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--run-id", default="localhost-demo")
    parser.add_argument("--lowercase-label", action="store_true")
    parser.add_argument(
        "--multi-answer-format", choices=["csv_string", "list"], default="csv_string"
    )
    parser.add_argument(
        "--pipeline-profile",
        default=None,
        help=(
            "Initial Stack B demo pipeline profile (default: PC_TAARAG_DEMO_PROFILE or "
            f"{DEFAULT_DEMO_PIPELINE_PROFILE_ID!r}; valid: {', '.join(DEMO_PIPELINE_PROFILE_IDS)})."
        ),
    )
    parser.add_argument(
        "--fast-path-rerank-threshold",
        type=float,
        default=None,
        help=(
            "Step-0 max_rerank_score threshold below which Adaptive Fast-Path routes to E06 "
            "(default: PC_TAARAG_FAST_PATH_RERANK_THRESHOLD or "
            f"{DEFAULT_FAST_PATH_RERANK_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--fixture-smoke-mode",
        action="store_true",
        help="Non-competition UI smoke test mode only (forbidden when PC_TAARAG_ENV=competition).",
    )
    return parser


def resolve_demo_profile_settings(args: argparse.Namespace) -> tuple[str, float]:
    """Resolve and validate initial ``(pipeline_profile_id, fast_path_rerank_threshold)``."""
    raw_profile = (
        args.pipeline_profile
        if args.pipeline_profile is not None
        else os.environ.get("PC_TAARAG_DEMO_PROFILE")
    )
    profile_id = resolve_demo_profile_id(raw_profile, allow_default_on_empty=True)

    raw_thr: Any = args.fast_path_rerank_threshold
    if raw_thr is None:
        env_thr = os.environ.get("PC_TAARAG_FAST_PATH_RERANK_THRESHOLD", "").strip()
        raw_thr = env_thr if env_thr else DEFAULT_FAST_PATH_RERANK_THRESHOLD
    threshold = validate_fast_path_threshold(raw_thr)
    return profile_id, threshold


def resolve_demo_runtime_config(args: argparse.Namespace) -> tuple[Any, float, float, float]:
    """Resolve demo runtime config (<=180s) while keeping core 60s competition guards intact."""
    from src.config.loader import load_app_config, resolve_effective_runtime_budget

    demo_hard_timeout_s = float(args.hard_timeout_s)
    if not math.isfinite(demo_hard_timeout_s) or not (
        5.0 < demo_hard_timeout_s <= DEMO_MAX_HARD_TIMEOUT_S
    ):
        raise ValueError(
            f"Demo hard_timeout_s ({demo_hard_timeout_s}s) must be in "
            f"(5, {DEMO_MAX_HARD_TIMEOUT_S:g}] seconds."
        )

    base_cfg = load_app_config(args.config, hw_profile=args.hw_profile)
    if args.llm_timeout is not None:
        demo_llm_timeout_s = float(args.llm_timeout)
        if not math.isfinite(demo_llm_timeout_s) or not (
            0.0 < demo_llm_timeout_s <= demo_hard_timeout_s
        ):
            raise ValueError(
                f"Demo llm_timeout ({demo_llm_timeout_s}s) must be in "
                f"(0, {demo_hard_timeout_s:g}] seconds."
            )
    elif demo_hard_timeout_s > 60.0:
        demo_llm_timeout_s = min(120.0, demo_hard_timeout_s)
    else:
        demo_llm_timeout_s = min(float(base_cfg.llm.request_timeout_s), demo_hard_timeout_s)

    max_soft = max(0.5, demo_hard_timeout_s - (5.0 if demo_hard_timeout_s > 6.0 else 1.0))
    if args.soft_time_cap_s is not None:
        raw_soft = float(args.soft_time_cap_s)
        if not math.isfinite(raw_soft) or not (0.0 < raw_soft < demo_hard_timeout_s):
            raise ValueError(
                f"Demo soft_time_cap_s ({raw_soft}s) must be in "
                f"(0, {demo_hard_timeout_s:g}) seconds."
            )
        demo_soft_time_cap_s = min(raw_soft, max_soft)
    elif demo_hard_timeout_s > 60.0:
        demo_soft_time_cap_s = min(
            max(float(base_cfg.budget.soft_time_cap_s), demo_hard_timeout_s - 30.0),
            max_soft,
        )
    else:
        demo_soft_time_cap_s = min(
            float(base_cfg.budget.soft_time_cap_s),
            max_soft,
        )

    capped_hard = min(demo_hard_timeout_s, 60.0)
    capped_llm = min(demo_llm_timeout_s, capped_hard)
    config = resolve_effective_runtime_budget(
        base_cfg,
        llm_timeout_s=capped_llm,
        max_tokens=args.max_tokens,
        hard_timeout_s=capped_hard,
        llm_backend=args.llm_backend,
    )
    return config, demo_hard_timeout_s, demo_soft_time_cap_s, demo_llm_timeout_s


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    enforce_offline_env_defaults()

    env_mode = os.environ.get("PC_TAARAG_ENV", "competition").strip().lower()
    if args.fixture_smoke_mode and env_mode == "competition":
        print(
            "[FATAL GUARDRAIL] --fixture-smoke-mode is strictly forbidden when "
            "PC_TAARAG_ENV=competition.",
            file=sys.stderr,
        )
        return 2

    try:
        enforce_real_tool_mode_guard()
    except RuntimeError as exc:
        print(f"[FATAL GUARDRAIL] {exc}", file=sys.stderr)
        return 2

    try:
        initial_profile_id, fast_path_threshold = resolve_demo_profile_settings(args)
    except ValueError as exc:
        print(f"[FATAL DEMO CONFIG] {exc}", file=sys.stderr)
        return 2

    models_dir = args.models_dir or _resolve_default_path("/models", "frozen_models")
    manifest_env = os.environ.get("PARAMETER_MANIFEST", "").strip()
    manifest_path = args.manifest or (
        Path(manifest_env)
        if manifest_env
        else (
            models_dir / "parameter_manifest.json"
            if (models_dir / "parameter_manifest.json").is_file()
            else models_dir / "parameter_manifest.stack_b.json"
        )
    )
    index_dir = args.index_dir or _resolve_default_path("/data/index", "data/index")
    bge_path = args.bge_model_path or _resolve_model_dir(
        models_dir,
        ("Vietnamese_Embedding", "bge-m3"),
        ("/models/Vietnamese_Embedding", "/models/bge-m3", "frozen_models/bge-m3"),
    )
    rr_path = args.reranker_model_path or _resolve_model_dir(
        models_dir,
        ("Vietnamese_Reranker", "bge-reranker-v2-m3"),
        (
            "/models/Vietnamese_Reranker",
            "/models/bge-reranker-v2-m3",
            "frozen_models/bge-reranker-v2-m3",
        ),
    )
    log_dir = args.log_dir or (Path("/logs") if Path("/logs").exists() else Path("logs"))

    config, demo_hard_timeout_s, demo_soft_time_cap_s, demo_llm_timeout_s = (
        resolve_demo_runtime_config(args)
    )
    adapter = BTCIOAdapter(
        lowercase_label=args.lowercase_label,
        multi_answer_format=args.multi_answer_format,
    )
    param_summary = _read_manifest_param_summary(manifest_path)

    from src.observability.audit_logger import StructuredAuditLogger

    audit_logger = StructuredAuditLogger(log_dir, run_id=args.run_id)

    if args.fixture_smoke_mode:
        confidence_store = _ConfidenceStore()
        router = DemoPipelineRouter.build_fixture_smoke(
            audit_logger=audit_logger,
            default_profile_id=initial_profile_id,
            fast_path_rerank_threshold=fast_path_threshold,
        )

        def _smoke_run_with_conf(q: Any) -> tuple[FinalAnswer, AgentState]:
            ans, st = router.run(q)
            confidence_store.record(ans)
            return ans, st

        service = PredictService(
            _smoke_run_with_conf,
            adapter=adapter,
            hard_timeout_s=demo_hard_timeout_s,
            max_hard_timeout_s=DEMO_MAX_HARD_TIMEOUT_S,
            hw_profile=config.hardware_profile.profile_name,
            llm_backend=config.hardware_profile.llm_engine,
            run_id=args.run_id,
            enable_trace_capture=True,
        )
        status_provider = DemoStatusProvider(
            service=service,
            mode="fixture_mock",
            base_url=args.base_url,
            expected_model=args.model_name,
            models_dir=models_dir,
            manifest_path=manifest_path,
            index_dir=index_dir,
            parameter_summary=param_summary,
            pipeline_router=router,
        )
        server = make_demo_server(
            service=service,
            status_provider=status_provider,
            host=args.host,
            port=args.port,
            audit_log_path=audit_logger.log_path,
            pipeline_router=router,
            manifest_path=manifest_path,
            confidence_store=confidence_store,
        )
        print(
            f"[PC-TAARAG DEMO FIXTURE-SMOKE] http://{args.host}:{server.server_address[1]} "
            f"(profile={initial_profile_id}, NON-COMPETITION MOCK MODE)",
            file=sys.stderr,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            service.close()
        return 0

    from src.agents.llm_client import LocalLLMClient
    from src.observability.hw_monitor import HardwareMonitor
    from src.retrieval.hybrid_engine import HybridRetrievalEngine
    from src.retrieval.reranker import BGERerankerLocal

    ret_updates: dict[str, Any] = {}
    if args.rrf_top_n is not None:
        ret_updates["rrf_top_n"] = max(1, int(args.rrf_top_n))
    if args.rerank_top_k is not None:
        ret_updates["rerank_top_k"] = max(1, int(args.rerank_top_k))
    if args.max_context_tokens is not None:
        ret_updates["max_context_tokens"] = max(256, int(args.max_context_tokens))
    if ret_updates:
        config = config.model_copy(
            update={"retrieval": config.retrieval.model_copy(update=ret_updates)}
        )

    engine: HybridRetrievalEngine | None = None
    service = None
    try:
        custom_reranker = None
        if args.rerank_max_length is not None:
            custom_reranker = BGERerankerLocal(
                model_path=rr_path,
                device=args.device,
                use_fp16=args.fp16,
                max_length=max(128, int(args.rerank_max_length)),
                lazy_load=False,
            )
        engine = HybridRetrievalEngine.from_frozen_index(
            index_dir,
            reranker=custom_reranker,
            bge_model_path=bge_path,
            reranker_model_path=rr_path if custom_reranker is None else None,
            app_config=config,
            device=args.device,
            use_fp16=args.fp16,
            lazy_load_models=False,
            parallel_channels=str(args.device).strip().lower().startswith("cuda"),
        )
        warmup_info = engine.warmup()
        print(f"[PC-TAARAG DEMO] Retrieval warmup complete: {warmup_info}", file=sys.stderr)
        with LocalLLMClient(
            base_url=args.base_url,
            model_name=args.model_name,
            backend=config.hardware_profile.llm_engine,
            max_retries=config.llm.http_retries,
            retry_backoff_s=config.llm.retry_backoff_s,
            default_timeout_s=demo_llm_timeout_s,
            transport=CancellableDemoTransport(),
        ) as llm_client:
            router = DemoPipelineRouter.build_live(
                llm_client=llm_client,
                retrieval_engine=engine,
                config=config,
                audit_logger=audit_logger,
                hw_monitor=HardwareMonitor(),
                default_profile_id=initial_profile_id,
                fast_path_rerank_threshold=fast_path_threshold,
                demo_hard_timeout_s=demo_hard_timeout_s,
                demo_soft_time_cap_s=demo_soft_time_cap_s,
                demo_llm_timeout_s=demo_llm_timeout_s,
                e04_max_tokens=args.max_tokens,
            )
            # Best-effort warm-up: pre-fill CPU BGE allocator and local LLM KV prefix cache
            # matching the initial active pipeline profile so Question #1 runs smoothly.
            try:
                engine.search_knowledge("RS-485", top_k=1)
                warm_spec, warm_owner = router.warmup_target()
                if warm_spec.experiment_id == "E04" or warm_spec.fast_path_mode == "auto":
                    from src.evaluation.baselines import RAG_SYSTEM_PROMPT

                    llm_client.generate_safe(
                        [
                            {"role": "system", "content": RAG_SYSTEM_PROMPT},
                            {"role": "user", "content": "Warmup."},
                        ],
                        tools=None,
                        max_tokens=1,
                        timeout=max(90.0, demo_llm_timeout_s),
                    )
                elif warm_owner is not None and hasattr(warm_owner, "tool_registry"):
                    from src.agents.prompt_builder import build_main_system_prompt

                    _schemas = warm_owner.tool_registry.export_openai_schemas()
                    _sys = build_main_system_prompt([s["function"]["name"] for s in _schemas])
                    llm_client.generate_safe(
                        [
                            {"role": "system", "content": _sys},
                            {"role": "user", "content": "Warmup."},
                        ],
                        tools=_schemas,
                        max_tokens=1,
                        timeout=max(90.0, demo_llm_timeout_s),
                    )
            except Exception as _warm_exc:  # noqa: BLE001
                print(
                    f"[PC-TAARAG DEMO WARN] Warm-up skipped: {type(_warm_exc).__name__}",
                    file=sys.stderr,
                )
            confidence_store = _ConfidenceStore()

            def _live_run_with_conf(q: Any) -> tuple[FinalAnswer, AgentState]:
                ans, st = router.run(q)
                confidence_store.record(ans)
                return ans, st

            service = PredictService(
                _live_run_with_conf,
                adapter=adapter,
                hard_timeout_s=demo_hard_timeout_s,
                max_hard_timeout_s=DEMO_MAX_HARD_TIMEOUT_S,
                hw_profile=config.hardware_profile.profile_name,
                llm_backend=config.hardware_profile.llm_engine,
                run_id=args.run_id,
                enable_trace_capture=True,
            )
            status_provider = DemoStatusProvider(
                service=service,
                mode="live_real",
                base_url=args.base_url,
                expected_model=args.model_name,
                expected_model_file=os.environ.get("PC_TAARAG_DEMO_MODEL_FILE") or None,
                models_dir=models_dir,
                manifest_path=manifest_path,
                index_dir=index_dir,
                parameter_summary=param_summary,
                pipeline_router=router,
            )
            server = make_demo_server(
                service=service,
                status_provider=status_provider,
                host=args.host,
                port=args.port,
                audit_log_path=audit_logger.log_path,
                pipeline_router=router,
                manifest_path=manifest_path,
                confidence_store=confidence_store,
            )
            print(
                f"[PC-TAARAG DEMO LIVE] listening on http://{args.host}:{server.server_address[1]} "
                f"(hw_profile={config.hardware_profile.profile_name}, "
                f"pipeline_profile={initial_profile_id}, "
                f"backend={config.hardware_profile.llm_engine}, model={args.model_name})",
                file=sys.stderr,
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
    except Exception as exc:  # noqa: BLE001
        print(f"[FATAL DEMO SERVER ERROR] {exc}", file=sys.stderr)
        return 1
    finally:
        if service is not None:
            service.close()
        if engine is not None:
            engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
