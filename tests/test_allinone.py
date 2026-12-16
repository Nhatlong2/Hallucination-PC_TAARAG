"""Offline checks for the self-contained L40S submission."""

from __future__ import annotations

import re
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import Mock

import pytest
import yaml
from app.scripts import allinone

ROOT = Path(__file__).resolve().parents[1]
ALLINONE_IMAGE = "nhatlong12cc/pc-taarag-allinone"
OCR_BASE = (
    f"{ALLINONE_IMAGE}:2.1.0-l40s"
    "@sha256:04a1e2a04b831f893602b40e8e19d00cfa72b78a79dfaaa1f4d354435866ffff"
)
OCR_PATH = "app/demo/web/ocr/"
OCR_SOURCES = {OCR_PATH + name for name in ("ocr.js", "recognition.js", "recognizer.worker.js")}


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def service(compose: dict[str, Any]) -> dict[str, Any]:
    assert len(compose["services"]) == 1
    return next(iter(compose["services"].values()))


def test_single_image_runs_from_compose_alone(service: dict[str, Any]) -> None:
    assert re.fullmatch(
        r"nhatlong12cc/pc-taarag-allinone:[\w.-]+@sha256:[0-9a-f]{64}", service["image"]
    )
    assert "build" not in service
    assert not service.get("depends_on")
    assert not service.get("env_file") and not service.get("profiles")
    assert service["ports"] == ["9015:8080"]
    assert service["platform"] == "linux/amd64"
    assert not service["healthcheck"].get("disable")
    assert service["healthcheck"]["test"] not in ([], ["NONE"])
    for mount in service.get("volumes", []):
        if isinstance(mount, str):
            if ":" in mount:
                source, target, *_ = mount.split(":")
                assert re.fullmatch(r"[a-zA-Z0-9][\w.-]*", source)
            else:
                target = mount
        else:
            assert mount["type"] != "bind"
            target = mount["target"]
        # A stale volume from the three-container release must not shadow the image.
        assert not target.startswith(("/models", "/data", "/app"))


def test_btc_gpu_selection_and_tunnel(compose: dict[str, Any], service: dict[str, Any]) -> None:
    devices = service["deploy"]["resources"]["reservations"]["devices"]
    assert len(devices) == 1
    device = devices[0]
    assert device["driver"] == "nvidia"
    assert "gpu" in device["capabilities"]
    assert "count" not in device
    assert device["device_ids"] == ["${GPU_ID:-0}"]
    assert compose["networks"]["tunnel-net"] == {"external": True, "name": "tunnel-net"}
    service_networks = service["networks"]
    assert service_networks["tunnel-net"]["aliases"] == [
        "${BTC_TUNNEL_ALIAS:-hallucination-pc-taarag-ai4i-9015}"
    ]
    assert service_networks["frontend"]["gw_priority"] > service_networks["tunnel-net"].get(
        "gw_priority", 0
    )
    frontend = compose["networks"]["frontend"]
    assert frontend["driver_opts"]["com.docker.network.bridge.enable_ip_masquerade"] == "false"


def test_competition_profile_and_internal_llm(service: dict[str, Any]) -> None:
    env = service["environment"]
    assert env["LLM_BASE_URL"] == "http://127.0.0.1:8000/v1"
    assert env["SERVED_MODEL_NAME"] == "main-agent"
    assert env["PC_TAARAG_ENV"] == "competition"
    assert env["PC_TAARAG_TOOL_MODE"] == "real"
    assert env["PC_TAARAG_BTC_WEB"] == "1"
    assert env["PC_TAARAG_DEMO_PROFILE"] == "adaptive_fast_path_additive"
    assert env["PC_TAARAG_CONFIG"] == "/app/configs/competition_ft_v2.yaml"
    config_path = ROOT / env["PC_TAARAG_CONFIG"].lstrip("/")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert config["llm"]["model_id"] == "Qwen/Qwen3-4B-Instruct-2507-ft-v2"
    assert config["paths"]["parameter_manifest"] == env["PARAMETER_MANIFEST"]
    assert config["retrieval"]["mandatory_gate_enabled"] is True
    for flag in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_DATASETS_OFFLINE",
        "VLLM_NO_USAGE_STATS",
        "VLLM_DO_NOT_TRACK",
        "DO_NOT_TRACK",
    ):
        assert env[flag] == "1", flag


def test_build_uses_pinned_model_web_and_vllm_images() -> None:
    dockerfile = (ROOT / "Dockerfile.allinone").read_text(encoding="utf-8")
    images = re.findall(r"(?im)^FROM\s+(?:--platform=\S+\s+)?(\S+)", dockerfile)
    for name in (
        "nhatlong12cc/pc-taarag-models",
        "nhatlong12cc/pc-taarag-app",
        "vllm/vllm-openai",
    ):
        pattern = re.escape(name) + r"(?::[^@]+)?@sha256:[0-9a-f]{64}"
        assert any(re.fullmatch(pattern, image) for image in images), name
    copies = [line for line in dockerfile.splitlines() if line.startswith("COPY ")]
    for asset in ("/models", "/data/index", "/assets.sha256", "/app"):
        assert any(asset in line and "--from=" in line for line in copies), asset
    for asset in OCR_SOURCES:
        assert any(asset in line for line in copies), asset


def test_ocr_overlay_reuses_pinned_allinone(service: dict[str, Any]) -> None:
    dockerfile = (ROOT / "Dockerfile.ocr-allinone").read_text(encoding="utf-8")
    instructions = dockerfile.replace("\\\n", " ").splitlines()
    copies = [line.split()[1:] for line in instructions if line.startswith("COPY ")]
    bases = re.findall(r"(?im)^FROM\s+(?:--platform=\S+\s+)?(\S+)", dockerfile)
    assert bases == [OCR_BASE]
    assert re.search(r"(?im)^(?:RUN|ADD|ENTRYPOINT|CMD)\s", dockerfile) is None
    copied = {asset for copy in copies for asset in copy[:-1] if not asset.startswith("--")}
    assert copied == OCR_SOURCES
    assert {copy[-1] for copy in copies} == {"/" + OCR_PATH}
    tag = service["image"].split("@", 1)[0].rsplit(":", 1)[1]
    assert tag != OCR_BASE.split("@", 1)[0].rsplit(":", 1)[1]
    assert f'org.opencontainers.image.version="{tag}"' in dockerfile


def test_llm_flags_and_runtime_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    args = allinone.ENGINE
    assert args[1:3] == ("serve", "/models/Qwen3-4B-Instruct-2507-ft-v2")
    for flag, value in {
        "--host": "127.0.0.1",
        "--port": "8000",
        "--dtype": "bfloat16",
        "--gpu-memory-utilization": "0.70",
        "--max-model-len": "16384",
        "--max-num-seqs": "4",
        "--tool-call-parser": "hermes",
        "--served-model-name": "main-agent",
        "--seed": "42",
    }.items():
        assert args[args.index(flag) + 1] == value
    assert {"--enable-prefix-caching", "--enable-auto-tool-choice"} <= set(args)
    monkeypatch.setenv("PATH", "/usr/local/bin")
    monkeypatch.delenv("PYTHONHOME", raising=False)
    assert allinone.app_env()["PATH"].startswith("/opt/pc-taarag/bin:")
    assert "PYTHONHOME" not in allinone.os.environ
    assert allinone.WEB[0].endswith("/python3.11")
    assert allinone.WEB[allinone.WEB.index("--hard-timeout-s") + 1] == "60"


def test_readiness_requires_live_engine_and_active_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = Mock(return_value={"data": [{"id": "other"}]})
    monkeypatch.setattr(allinone, "probe", reply)
    assert not allinone.engine_ready()
    reply.return_value = {"data": [{"id": "main-agent"}]}
    assert allinone.engine_ready()
    status = {
        "mode": "live_real",
        "real_inference_ready": True,
        "offline_locked": True,
        "switching_supported": False,
        "active_profile_id": "adaptive_fast_path_additive",
        "active_profile": {"fast_path_mode": "auto", "mc_binary_mode": "additive_only"},
    }
    reply.return_value = status
    assert allinone.healthy()
    for key in status:
        reply.return_value = {**status, key: None}
        assert not allinone.healthy()
    reply.return_value = {**status, "active_profile_id": "adaptive_fast_path_off"}
    assert not allinone.healthy()


def test_preflight_failure_blocks_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    launch = Mock(return_value=Mock(returncode=1))
    monkeypatch.setattr(allinone.subprocess, "Popen", launch)
    monkeypatch.setenv("TOOL_MODE", "stub")
    monkeypatch.setenv("PC_TAARAG_TOOL_MODE", "real")
    with pytest.raises(RuntimeError, match="real tools"):
        allinone.run(Event(), preflight_only=False)
    launch.assert_not_called()
    monkeypatch.setenv("TOOL_MODE", "real")
    assert allinone.run(Event(), preflight_only=False) == 1
    assert launch.call_count == 1
    assert "/assets.sha256" in launch.call_args.args[0]


@pytest.mark.parametrize("failure", ["startup", "engine", "web", "shutdown"])
def test_supervisor_lifecycle(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    monkeypatch.setenv("PC_TAARAG_TOOL_MODE", "real")
    monkeypatch.setenv("TOOL_MODE", "real")
    check = Mock(returncode=0)
    engine = Mock(args=allinone.ENGINE, pid=101)
    engine.poll.side_effect = (
        [1] if failure == "startup" else [None, 1 if failure == "engine" else None]
    )
    web = Mock(args=allinone.WEB, pid=102)
    web.poll.return_value = 2
    launch = Mock(side_effect=[check, check, engine, web])
    terminate = Mock()
    monkeypatch.setattr(allinone.subprocess, "Popen", launch)
    monkeypatch.setattr(allinone.os, "killpg", terminate, raising=False)
    monkeypatch.setattr(allinone, "engine_ready", Mock(return_value=True))
    stop = Mock()
    stop.is_set.return_value = False
    stop.wait.return_value = failure == "shutdown"
    if failure == "shutdown":
        assert allinone.run(stop, preflight_only=False) == 0
    else:
        with pytest.raises(RuntimeError, match="exited"):
            allinone.run(stop, preflight_only=False)
    assert launch.call_args_list[2].kwargs["env"] is None
    assert all(call.kwargs["start_new_session"] for call in launch.call_args_list)
    killed = [call.args[0] for call in terminate.call_args_list]
    assert killed == ([101] if failure == "startup" else [102, 101])
    if failure != "startup":
        assert launch.call_args_list[3].kwargs["env"]["PYTHONPATH"] == "/app"
