"""Run the pinned vLLM engine and the PC-TAARAG web app in one container."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from threading import Event
from types import FrameType
from typing import Any

APP_PYTHON = "/opt/pc-taarag/bin/python3.11"
PROFILE = "adaptive_fast_path_additive"
MODEL = "/models/Qwen3-4B-Instruct-2507-ft-v2"
ENGINE = (
    "/opt/pc-taarag/vllm",
    "serve",
    MODEL,
    "--served-model-name",
    "main-agent",
    "--host",
    "127.0.0.1",
    "--port",
    "8000",
    "--dtype",
    "bfloat16",
    "--max-model-len",
    "16384",
    "--gpu-memory-utilization",
    "0.70",
    "--max-num-seqs",
    "4",
    "--enable-prefix-caching",
    "--enable-auto-tool-choice",
    "--tool-call-parser",
    "hermes",
    "--seed",
    "42",
)
WEB = (
    APP_PYTHON,
    "-m",
    "demo.server",
    "--host",
    "0.0.0.0",
    "--port",
    "8080",
    "--device",
    "cuda",
    "--fp16",
    "--hard-timeout-s",
    "60",
    "--soft-time-cap-s",
    "20",
    "--run-id",
    "l40s-hybrid",
)


def app_env() -> dict[str, str]:
    """Keep Python 3.11 and its CUDA libraries out of the engine's interpreter."""
    return {
        **os.environ,
        "PATH": "/opt/pc-taarag/bin:" + os.environ["PATH"],
        "PYTHONHOME": "/opt/pc-taarag",
        "PYTHONPATH": "/app",
        "LD_LIBRARY_PATH": "/opt/pc-taarag/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
    }


def probe(port: int, path: str) -> dict[str, Any]:
    """Only probe loopback. Never follow redirects or use ambient proxies."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        if response.status == 200:
            data = json.loads(response.read())
            if isinstance(data, dict):
                return data
    except (OSError, http.client.HTTPException, ValueError):
        pass
    finally:
        connection.close()
    return {}


def engine_ready() -> bool:
    models = probe(8000, "/v1/models").get("data")
    return isinstance(models, list) and any(
        isinstance(model, dict) and model.get("id") == "main-agent" for model in models
    )


def healthy() -> bool:
    # The web status endpoint performs a fresh /v1/models probe on every request.
    status = probe(8080, "/api/demo/status")
    profile = status.get("active_profile") or {}
    return (
        status.get("mode") == "live_real"
        and status.get("real_inference_ready") is True
        and status.get("offline_locked") is True
        and status.get("switching_supported") is False
        and status.get("active_profile_id") == PROFILE
        and profile.get("fast_path_mode") == "auto"
        and profile.get("mc_binary_mode") == "additive_only"
    )


def stop_children(children: Sequence[subprocess.Popen[bytes]]) -> None:
    """Stop both process groups, including engine workers, within Compose's grace period."""
    for child in reversed(children):
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    deadline = time.monotonic() + 25
    for child in reversed(children):
        try:
            child.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def run(stop: Event, *, preflight_only: bool) -> int:
    children: list[subprocess.Popen[bytes]] = []

    def launch(command: Sequence[str], *, web_env: bool = False) -> subprocess.Popen[bytes]:
        child = subprocess.Popen(  # noqa: S603
            command, env=app_env() if web_env else None, start_new_session=True
        )
        children.append(child)
        return child

    if os.environ.get("TOOL_MODE") == "stub" or os.environ.get("PC_TAARAG_TOOL_MODE") != "real":
        raise RuntimeError("Competition requires real tools")
    try:
        for command in (
            ("/usr/bin/sha256sum", "--strict", "--check", "/assets.sha256"),
            ("/bin/bash", "/app/scripts/entrypoint.sh", "/bin/true"),
        ):
            check = launch(command, web_env=True)
            while check.poll() is None:
                if stop.wait(0.25):
                    return 0
            children.remove(check)
            if check.returncode:
                return 1
        if preflight_only or stop.is_set():
            return 0

        print("[allinone] Starting FT-V2 BF16 on loopback")
        engine = launch(ENGINE)
        deadline = time.monotonic() + 900
        while not stop.is_set():
            if engine.poll() is not None:
                raise RuntimeError(f"vLLM exited before readiness ({engine.returncode})")
            if engine_ready():
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for main-agent")
            stop.wait(2)
        if stop.is_set():
            return 0

        print("[allinone] main-agent ready, starting web on 8080")
        launch(WEB, web_env=True)
        while not stop.wait(1):
            for child in children:
                if child.poll() is not None:
                    raise RuntimeError(f"{child.args[0]} exited ({child.returncode})")
        return 0
    finally:
        stop_children(children)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("serve", "preflight", "healthcheck"))
    args = parser.parse_args()
    if args.action == "healthcheck":
        return 0 if healthy() else 1
    stop = Event()

    def request_stop(signum: int, frame: FrameType | None) -> None:
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        return run(stop, preflight_only=args.action == "preflight")
    except (OSError, RuntimeError) as error:
        print(f"[allinone] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
