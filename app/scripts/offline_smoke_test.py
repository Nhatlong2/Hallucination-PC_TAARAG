#!/usr/bin/env python3
"""Shift-Left Offline Smoke Gate Runner for OFF-S1 through OFF-S4 (TC-OFF-S1..S4).

Executes deterministic offline compliance checks inside ``--network none`` or CI:
  1. Verifies all 5 mandatory offline/no-telemetry environment variables.
  2. Optionally runs ``verify_no_egress.py`` (``--require-no-egress``).
  3. Optionally runs ``count_parameters.py`` in strict raw mode (``--manifest``).
  4. Executes stage-specific smoke tests:
     - ``OFF-S1``: 5-question ``E00`` evaluation smoke.
     - ``OFF-S2``: Local offline Hybrid RAG + Option-Aware (``E04``) smoke loading
       ``bge-m3``, ``bge-reranker-v2-m3``, FAISS, BM25, and ``docstore.sqlite``
       strictly with ``local_files_only=True``.
     - ``OFF-S3``: 20-question full MVP Stack B + 14 real P0 tools.
     - ``OFF-S4`` (M7-T02 Final Release Gate): always enforces ``verify_no_egress.py`` and a
       strict ``<= 7B`` manifest (Stack A forbidden), then runs the ``TC-OFF-002`` pre-flight
       integrity check, deployment-manifest + hardware-profile static audits, and the
       20-question real-tool end-to-end run under ``PC_TAARAG_ENV=competition``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.count_parameters import audit_manifest  # noqa: E402
from scripts.healthcheck import verify_preflight_integrity  # noqa: E402
from scripts.verify_no_egress import (  # noqa: E402
    ConnectFn,
    ResolveFn,
    verify_no_egress,
)

from src.adapters.btc_io import parse_single_question_request  # noqa: E402
from src.agents.llm_client import LocalLLMClient  # noqa: E402
from src.config.loader import (  # noqa: E402
    HW_PROFILE_FILE_MAP,
    load_app_config,
    load_hardware_profile,
    resolve_effective_runtime_budget,
)
from src.evaluation.baselines import E00BaselinePipeline, OneShotRAGPipeline  # noqa: E402
from src.evaluation.runner import (  # noqa: E402
    EvaluationRunner,
    build_e05_agentic_pipeline,
)
from src.ingestion.build_index import verify_index_sha256sums  # noqa: E402
from src.observability.hw_monitor import HardwareMonitor  # noqa: E402
from src.observability.provenance import collect_run_provenance  # noqa: E402
from src.retrieval.dense import TextEncoder  # noqa: E402
from src.retrieval.hybrid_engine import HybridRetrievalEngine  # noqa: E402
from src.retrieval.reranker import CrossEncoderScorer  # noqa: E402

OfflineStage = Literal["OFF-S1", "OFF-S2", "OFF-S3", "OFF-S4"]

REQUIRED_OFFLINE_ENV_VARS: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "VLLM_DO_NOT_TRACK": "1",
    "DO_NOT_TRACK": "1",
}

OFF_S1_SMOKE_QUESTIONS: tuple[dict[str, Any], ...] = (
    {
        "question_id": "OFF-S1-Q01",
        "question_text": "Chuẩn Ethernet nào dùng cấu trúc hình sao và cáp xoắn cặp UTP?",
        "options": [
            {"label": "A", "text": "10BASE-T"},
            {"label": "B", "text": "10BASE2"},
            {"label": "C", "text": "10BASE5"},
            {"label": "D", "text": "Token Ring"},
        ],
        "answer": "A",
    },
    {
        "question_id": "OFF-S1-Q02",
        "question_text": "Cổng TCP mặc định của giao thức Modbus/TCP là bao nhiêu?",
        "options": [
            {"label": "A", "text": "80"},
            {"label": "B", "text": "502"},
            {"label": "C", "text": "443"},
            {"label": "D", "text": "161"},
        ],
        "answer": "B",
    },
    {
        "question_id": "OFF-S1-Q03",
        "question_text": "Chuẩn vật lý phổ biến của PROFIBUS-DP là gì?",
        "options": [
            {"label": "A", "text": "RS-232"},
            {"label": "B", "text": "I2C"},
            {"label": "C", "text": "RS-485"},
            {"label": "D", "text": "SPI"},
        ],
        "answer": "C",
    },
    {
        "question_id": "OFF-S1-Q04",
        "question_text": "Khung chuẩn CAN 2.0B sử dụng định danh bao nhiêu bit?",
        "options": [
            {"label": "A", "text": "7 bit"},
            {"label": "B", "text": "8 bit"},
            {"label": "C", "text": "11 bit"},
            {"label": "D", "text": "29 bit"},
        ],
        "answer": "D",
    },
    {
        "question_id": "OFF-S1-Q05",
        "question_text": "Địa chỉ broadcast của mạng con 192.168.10.0/26 là gì?",
        "options": [
            {"label": "A", "text": "192.168.10.63"},
            {"label": "B", "text": "192.168.10.62"},
            {"label": "C", "text": "192.168.10.127"},
            {"label": "D", "text": "192.168.10.255"},
        ],
        "answer": "A",
    },
)

OFF_S3_SMOKE_QUESTIONS: tuple[dict[str, Any], ...] = (
    *OFF_S1_SMOKE_QUESTIONS,
    {
        "question_id": "OFF-S3-Q06",
        "question_text": "Một PLC có địa chỉ 192.168.10.62/26. Số host khả dụng là bao nhiêu?",
        "options": [
            {"label": "A", "text": "62"},
            {"label": "B", "text": "64"},
            {"label": "C", "text": "30"},
            {"label": "D", "text": "126"},
        ],
        "answer": "A",
    },
    {
        "question_id": "OFF-S3-Q07",
        "question_text": "Liên kết điểm-điểm /31 theo RFC 3021 có bao nhiêu địa chỉ host khả dụng?",
        "options": [
            {"label": "A", "text": "0"},
            {"label": "B", "text": "2"},
            {"label": "C", "text": "1"},
            {"label": "D", "text": "4"},
        ],
        "answer": "B",
    },
    {
        "question_id": "OFF-S3-Q08",
        "question_text": "PLC 10.0.1.15/28 và HMI 10.0.1.20/24 có nằm cùng subnet hai chiều không?",
        "options": [
            {"label": "A", "text": "Có, cùng subnet hai chiều"},
            {"label": "B", "text": "Không, cả hai đều khác mạng"},
            {
                "label": "C",
                "text": "Không hai chiều (bất đối xứng: HMI thấy PLC, PLC không thấy HMI)",
            },
            {"label": "D", "text": "Không xác định được"},
        ],
        "answer": "C",
    },
    {
        "question_id": "OFF-S3-Q09",
        "question_text": "Địa chỉ IPv4 169.254.12.5 thuộc nhóm địa chỉ nào?",
        "options": [
            {"label": "A", "text": "Public unicast"},
            {"label": "B", "text": "Multicast"},
            {"label": "C", "text": "Loopback"},
            {"label": "D", "text": "Link-Local APIPA (169.254.0.0/16)"},
        ],
        "answer": "D",
    },
    {
        "question_id": "OFF-S3-Q10",
        "question_text": "Cổng TCP mặc định 4840 thuộc giao thức công nghiệp nào?",
        "options": [
            {"label": "A", "text": "OPC-UA"},
            {"label": "B", "text": "Modbus/TCP"},
            {"label": "C", "text": "MQTT"},
            {"label": "D", "text": "SNMP"},
        ],
        "answer": "A",
    },
    {
        "question_id": "OFF-S3-Q11",
        "question_text": (
            "Giá trị thanh ghi PLC 16-bit có dấu bù 2 ứng với mã hex 0xFFCE là bao nhiêu?"
        ),
        "options": [
            {"label": "A", "text": "65486"},
            {"label": "B", "text": "-50"},
            {"label": "C", "text": "-49"},
            {"label": "D", "text": "-51"},
        ],
        "answer": "B",
    },
    {
        "question_id": "OFF-S3-Q12",
        "question_text": (
            "CRC-16 Modbus RTU của khung '01 03 00 00 00 02' có cặp byte truyền Lo-Hi là gì?"
        ),
        "options": [
            {"label": "A", "text": "0B C4"},
            {"label": "B", "text": "C0 F1"},
            {"label": "C", "text": "C4 0B"},
            {"label": "D", "text": "F1 C0"},
        ],
        "answer": "C",
    },
    {
        "question_id": "OFF-S3-Q13",
        "question_text": "Khung Modbus RTU '01 83 02 C0 F1' biểu thị ngoại lệ nào?",
        "options": [
            {"label": "A", "text": "Illegal Function (0x01)"},
            {"label": "B", "text": "Server Device Failure (0x04)"},
            {"label": "C", "text": "Acknowledge (0x05)"},
            {"label": "D", "text": "Illegal Data Address (0x02) với CRC hợp lệ"},
        ],
        "answer": "D",
    },
    {
        "question_id": "OFF-S3-Q14",
        "question_text": "Tốc độ truyền 12 Mbps tương đương bao nhiêu KB/s (theo chuẩn SI 10^3)?",
        "options": [
            {"label": "A", "text": "1500 KB/s"},
            {"label": "B", "text": "1200 KB/s"},
            {"label": "C", "text": "9600 KB/s"},
            {"label": "D", "text": "1536 KB/s"},
        ],
        "answer": "A",
    },
    {
        "question_id": "OFF-S3-Q15",
        "question_text": (
            "Thời gian truyền khung 12 byte UART (11 bit/byte) ở tốc độ 9600 bps là bao nhiêu ms?"
        ),
        "options": [
            {"label": "A", "text": "12.500 ms"},
            {"label": "B", "text": "13.750 ms"},
            {"label": "C", "text": "11.000 ms"},
            {"label": "D", "text": "27.500 ms"},
        ],
        "answer": "B",
    },
    {
        "question_id": "OFF-S3-Q16",
        "question_text": (
            "Giá trị log2(16) theo định lý Nyquist ứng với 16 mức tín hiệu bằng bao nhiêu bit?"
        ),
        "options": [
            {"label": "A", "text": "2"},
            {"label": "B", "text": "3"},
            {"label": "C", "text": "4"},
            {"label": "D", "text": "8"},
        ],
        "answer": "C",
    },
    {
        "question_id": "OFF-S3-Q17",
        "question_text": "Chuẩn Ethernet 10BASE2 sử dụng loại cáp và cấu trúc mạng nào?",
        "options": [
            {"label": "A", "text": "Cáp xoắn cặp UTP, hình sao"},
            {"label": "B", "text": "Cáp quang đa mode, hình vòng"},
            {"label": "C", "text": "Cáp đồng trục béo RG-8, hình sao"},
            {"label": "D", "text": "Cáp đồng trục mỏng RG-58, cấu trúc đường thẳng (bus)"},
        ],
        "answer": "D",
    },
    {
        "question_id": "OFF-S3-Q18",
        "question_text": "Mã ngoại lệ Modbus 0x02 báo hiệu lỗi gì trên trạm tớ?",
        "options": [
            {"label": "A", "text": "Illegal Data Address (địa chỉ thanh ghi không hợp lệ)"},
            {"label": "B", "text": "Illegal Function"},
            {"label": "C", "text": "Memory Parity Error"},
            {"label": "D", "text": "Gateway Path Unavailable"},
        ],
        "answer": "A",
    },
    {
        "question_id": "OFF-S3-Q19",
        "question_text": "Cổng mặc định của giao thức SNMP (Agent polling) là cổng nào?",
        "options": [
            {"label": "A", "text": "TCP 80"},
            {"label": "B", "text": "UDP 161"},
            {"label": "C", "text": "TCP 22"},
            {"label": "D", "text": "TCP 502"},
        ],
        "answer": "B",
    },
    {
        "question_id": "OFF-S3-Q20",
        "question_text": "Dung lượng 1 KiB (kibibyte) bằng chính xác bao nhiêu byte?",
        "options": [
            {"label": "A", "text": "1000 byte"},
            {"label": "B", "text": "512 byte"},
            {"label": "C", "text": "1024 byte"},
            {"label": "D", "text": "8192 byte"},
        ],
        "answer": "C",
    },
)


def check_offline_env_vars(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Verify all 5 mandatory offline/no-telemetry environment variables are locked to '1'."""
    source_env = os.environ if env is None else env
    missing_or_invalid: dict[str, dict[str, str | None]] = {}
    for var_name, expected in REQUIRED_OFFLINE_ENV_VARS.items():
        actual = source_env.get(var_name)
        if actual != expected:
            missing_or_invalid[var_name] = {"expected": expected, "actual": actual}
    return {
        "passed": len(missing_or_invalid) == 0,
        "checked_vars": list(REQUIRED_OFFLINE_ENV_VARS.keys()),
        "missing_or_invalid": missing_or_invalid,
    }


def _make_mock_llm_transport() -> httpx.MockTransport:
    answers_iter = iter(["A", "B", "C", "D", "A"])

    def _handler(request: httpx.Request) -> httpx.Response:
        del request
        label = next(answers_iter, "A")
        payload = json.dumps({"answer": label, "rationale": f"Offline smoke mock {label}"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": payload}}],
                "usage": {"prompt_tokens": 96, "completion_tokens": 18},
            },
        )

    return httpx.MockTransport(_handler)


def _run_off_s1_smoke_e00(
    *,
    llm_base_url: str,
    model_name: str,
    mock_llm: bool,
    llm_backend: Literal["vllm", "llama-server"] = "vllm",
    llm_timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Run 5-question E00 smoke test verifying 100% valid {A,B,C,D} output & 0% crash rate."""
    transport = _make_mock_llm_transport() if mock_llm else None
    run_mode: Literal["MOCK_TEST", "SMOKE_TEST"] = "MOCK_TEST" if mock_llm else "SMOKE_TEST"
    bounded_timeout_s = max(1.0, min(float(llm_timeout_s), 55.0))

    with tempfile.TemporaryDirectory(prefix="pc_taarag_off_s1_") as tmp_dir:
        dataset_path = Path(tmp_dir) / "off_s1_smoke_5.jsonl"
        dataset_path.write_text(
            "\n".join(json.dumps(q, ensure_ascii=False) for q in OFF_S1_SMOKE_QUESTIONS) + "\n",
            encoding="utf-8",
        )
        with LocalLLMClient(
            base_url=llm_base_url,
            model_name=model_name,
            backend=llm_backend,
            default_timeout_s=bounded_timeout_s,
            transport=transport,
        ) as llm_client:
            llm_health_ok = True if mock_llm else bool(llm_client.health_check())
            pipeline = E00BaselinePipeline(
                llm_client,
                experiment_id="E00",
                timeout_s=bounded_timeout_s,
            )
            runner = EvaluationRunner(hw_monitor=HardwareMonitor(enable_gpu_probe=False))
            eval_report = runner.evaluate_dataset(
                experiment_id="E00",
                dataset_path=dataset_path,
                pipeline_fn=pipeline.run_question,
                run_mode=run_mode,
                n_boot=100,
            )

    metrics = eval_report["metrics"]
    predictions = eval_report["predictions"]
    fallback_count = sum(
        1
        for row in predictions
        if bool(row.get("fallback_used", False)) or bool(row.get("crashed", False))
    )
    llm_success_count = sum(
        1
        for row in predictions
        if not bool(row.get("fallback_used", False))
        and not bool(row.get("crashed", False))
        and row.get("predicted") in {"A", "B", "C", "D"}
    )
    live_llm_verified = (llm_success_count == 5 and fallback_count == 0) and (
        mock_llm or llm_health_ok
    )
    smoke_passed = (
        metrics["total_questions"] == 5
        and metrics["output_validity_rate"] == 1.0
        and metrics["crash_rate"] == 0.0
        and live_llm_verified
    )
    return {
        "passed": smoke_passed,
        "run_mode": run_mode,
        "submittable": eval_report["submittable"],
        "llm_health_ok": llm_health_ok,
        "total_questions": metrics["total_questions"],
        "llm_success_count": llm_success_count,
        "fallback_count": fallback_count,
        "output_validity_rate": metrics["output_validity_rate"],
        "crash_rate": metrics["crash_rate"],
        "accuracy": metrics["accuracy"],
        "per_question_status": [
            {
                "question_id": row["question_id"],
                "predicted": row.get("predicted"),
                "fallback_used": bool(row.get("fallback_used", False)),
                "crashed": bool(row.get("crashed", False)),
            }
            for row in predictions
        ],
    }


def _resolve_default_path(*candidates: str) -> Path:
    for raw in candidates:
        c_path = Path(raw)
        if c_path.exists():
            return c_path
    return Path(candidates[-1])


def _run_off_s2_smoke_e04(
    *,
    index_dir: Path,
    bge_model_path: Path,
    reranker_model_path: Path,
    device: str = "cpu",
    use_fp16: bool = False,
    mock_llm: bool = False,
    llm_base_url: str = "http://127.0.0.1:8000/v1",
    model_name: str = "main-agent",
    encoder: TextEncoder | None = None,
    reranker: CrossEncoderScorer | None = None,
) -> dict[str, Any]:
    """Run 5-question offline E04 Hybrid RAG + Reranker + Option-aware smoke (TC-OFF-S2)."""
    sha_verification: dict[str, Any] = {"skipped": True, "passed": True}
    if (index_dir / "SHA256SUMS").is_file():
        sha_verification = verify_index_sha256sums(index_dir)
        if not sha_verification["passed"]:
            return {
                "passed": False,
                "error": "Frozen index SHA256SUMS verification failed",
                "sha256_verification": sha_verification,
            }

    try:
        engine = HybridRetrievalEngine.from_frozen_index(
            index_dir,
            encoder=encoder,
            reranker=reranker,
            bge_model_path=None if encoder is not None else bge_model_path,
            reranker_model_path=None if reranker is not None else reranker_model_path,
            device=device,
            use_fp16=use_fp16,
            lazy_load_models=False,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "passed": False,
            "error": f"Failed to load offline RAG stack: {type(exc).__name__}: {exc}",
            "index_dir": str(index_dir),
            "bge_model_path": str(bge_model_path),
            "reranker_model_path": str(reranker_model_path),
        }

    try:
        retrieval_summaries: list[dict[str, Any]] = []
        all_gate_passed = True
        for raw_q in OFF_S1_SMOKE_QUESTIONS:
            q_payload = {k: v for k, v in raw_q.items() if k != "answer"}
            q_obj = parse_single_question_request(q_payload)
            resp = engine.mandatory_retrieve(
                q_obj,
                enable_dense=True,
                enable_sparse=True,
                enable_rerank=True,
                enable_option_aware=True,
            )
            gate_ok = bool(resp.mandatory_gate_passed) and len(resp.evidences) >= 1
            all_gate_passed = all_gate_passed and gate_ok
            retrieval_summaries.append(
                {
                    "question_id": q_obj.question_id,
                    "mandatory_gate_passed": resp.mandatory_gate_passed,
                    "evidence_count": len(resp.evidences),
                    "raw_candidates_count": resp.raw_candidates_count,
                    "max_rerank_score": round(resp.max_rerank_score, 4),
                    "latency_ms": round(resp.latency_ms, 2),
                }
            )

        e04_llm_summary: dict[str, Any] | None = None
        llm_ok = True
        if mock_llm:
            with tempfile.TemporaryDirectory(prefix="pc_taarag_off_s2_") as tmp_dir:
                dataset_path = Path(tmp_dir) / "off_s2_smoke_5.jsonl"
                dataset_path.write_text(
                    "\n".join(json.dumps(q, ensure_ascii=False) for q in OFF_S1_SMOKE_QUESTIONS)
                    + "\n",
                    encoding="utf-8",
                )
                with LocalLLMClient(
                    base_url=llm_base_url,
                    model_name=model_name,
                    transport=_make_mock_llm_transport(),
                ) as llm_client:
                    pipeline = OneShotRAGPipeline(llm_client, engine, experiment_id="E04")
                    runner = EvaluationRunner(hw_monitor=HardwareMonitor(enable_gpu_probe=False))
                    eval_report = runner.evaluate_dataset(
                        experiment_id="E04",
                        dataset_path=dataset_path,
                        pipeline_fn=pipeline.run_question,
                        run_mode="MOCK_TEST",
                        n_boot=100,
                    )
            m = eval_report["metrics"]
            all_mandatory = all(
                bool(row.get("mandatory_retrieval_executed", False))
                for row in eval_report["predictions"]
            )
            llm_ok = (
                m["total_questions"] == 5
                and m["output_validity_rate"] == 1.0
                and m["crash_rate"] == 0.0
                and all_mandatory
            )
            e04_llm_summary = {
                "run_mode": "MOCK_TEST",
                "submittable": eval_report["submittable"],
                "output_validity_rate": m["output_validity_rate"],
                "crash_rate": m["crash_rate"],
                "all_mandatory_retrieval_executed": all_mandatory,
            }

        return {
            "passed": (
                all_gate_passed
                and llm_ok
                and len(retrieval_summaries) == 5
                and not engine.last_degradation_events
            ),
            "run_mode": "MOCK_TEST" if (encoder is not None or mock_llm) else "SMOKE_TEST",
            "index_dir": str(index_dir),
            "sha256_verification": sha_verification,
            "total_questions": len(retrieval_summaries),
            "degradation_events": list(engine.last_degradation_events),
            "retrieval_results": retrieval_summaries,
            "e04_pipeline_smoke": e04_llm_summary,
        }
    finally:
        engine.close()


def _make_off_s3_tool_driving_transport() -> httpx.MockTransport:
    """Deterministic offline LLM transport exercising real P0 tools across 20 OFF-S3 questions."""
    tool_plan: dict[str, tuple[str, dict[str, Any], str]] = {
        "OFF-S1-Q05": ("calculate_subnet", {"cidr": "192.168.10.0/26"}, "A"),
        "OFF-S3-Q06": ("calculate_subnet", {"cidr": "192.168.10.62/26"}, "A"),
        "OFF-S3-Q07": ("calculate_subnet", {"cidr": "10.0.0.0/31"}, "B"),
        "OFF-S3-Q08": (
            "check_same_subnet",
            {
                "ip_a": "10.0.1.15",
                "mask_a": "255.255.255.240",
                "ip_b": "10.0.1.20",
                "mask_b": "255.255.255.0",
            },
            "C",
        ),
        "OFF-S3-Q09": ("validate_ip_address", {"address": "169.254.12.5"}, "D"),
        "OFF-S3-Q10": ("lookup_protocol", {"port_number": 4840}, "A"),
        "OFF-S3-Q11": (
            "convert_number_base",
            {"value": "0xFFCE", "from_base": 16, "bit_width": 16, "signed": True},
            "B",
        ),
        "OFF-S3-Q12": (
            "bitwise_calculator",
            {"operation": "CRC16_MODBUS", "hex_bytes": "01 03 00 00 00 02"},
            "C",
        ),
        "OFF-S3-Q13": (
            "modbus_decoder",
            {"frame_hex": "01 83 02 C0 F1", "mode": "rtu", "direction": "response"},
            "D",
        ),
        "OFF-S3-Q14": (
            "unit_converter",
            {"value": 12, "from_unit": "Mbps", "to_unit": "KB/s"},
            "A",
        ),
        "OFF-S3-Q15": (
            "safe_calculator",
            {"expression": "(11 * 12) / 9600 * 1000", "precision": 3},
            "B",
        ),
        "OFF-S3-Q16": ("safe_calculator", {"expression": "log2(16)", "precision": 2}, "C"),
        "OFF-S3-Q18": (
            "search_error_code",
            {"error_code": "0x02", "protocol_or_vendor": "Modbus"},
            "A",
        ),
        "OFF-S3-Q19": ("lookup_protocol", {"port_number": 161}, "B"),
        "OFF-S3-Q20": (
            "unit_converter",
            {"value": 1, "from_unit": "KiB", "to_unit": "byte"},
            "C",
        ),
    }
    direct_answers = {q["question_id"]: q["answer"] for q in OFF_S3_SMOKE_QUESTIONS}

    def _tool_reply(name: str, args: dict[str, Any], call_id: str) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": json.dumps(args, ensure_ascii=False),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 310, "completion_tokens": 36},
            },
        )

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body["messages"]
        user_msg = str(msgs[1]["content"])
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]

        qid = "OFF-S1-Q01"
        for candidate_id in direct_answers:
            if f"({candidate_id})" in user_msg:
                qid = candidate_id
                break

        ans = tool_plan[qid][2] if qid in tool_plan else direct_answers[qid]
        # Honor Phase 3 FORCE_FINALIZE guided-JSON requests (no `tools` in payload)
        if not body.get("tools"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "answer": ans,
                                        "rationale": f"OFF-S3 force-finalized {ans} for {qid}.",
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 280, "completion_tokens": 28},
                },
            )

        if qid in tool_plan and not tool_msgs:
            t_name, t_args, _ = tool_plan[qid]
            return _tool_reply(t_name, t_args, f"call_{qid}")

        return _tool_reply(
            "submit_answer",
            {
                "answer": ans,
                "rationale": f"OFF-S3 grounded decision {ans} for {qid}.",
            },
            f"submit_{qid}",
        )

    return httpx.MockTransport(_handler)


def _run_off_s3_smoke_mvp_20(
    *,
    index_dir: Path,
    bge_model_path: Path,
    reranker_model_path: Path,
    device: str = "cpu",
    use_fp16: bool = False,
    mock_llm: bool = False,
    llm_base_url: str = "http://127.0.0.1:8000/v1",
    model_name: str = "main-agent",
    llm_backend: Literal["vllm", "llama-server"] = "vllm",
    llm_timeout_s: float = 30.0,
    encoder: TextEncoder | None = None,
    reranker: CrossEncoderScorer | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run 20-question full MVP Stack B + 14 real P0 tools offline gate (TC-OFF-001 / OFF-S3)."""
    source_env = os.environ if env is None else env
    tool_mode_env = (
        source_env.get("PC_TAARAG_TOOL_MODE") or source_env.get("TOOL_MODE") or ""
    ).strip().lower()
    if tool_mode_env == "stub":
        return {
            "passed": False,
            "error": "OFF-S3 forbids TOOL_MODE='stub'; real P0 tools are mandatory.",
        }

    # Verify container runtime image has zero test doubles packaged under /app/tests/fixtures
    in_container_app = Path("/app")
    fixtures_leaked = (
        in_container_app.is_dir() and (in_container_app / "tests" / "fixtures").exists()
    )
    if fixtures_leaked:
        return {
            "passed": False,
            "error": "SECURITY VIOLATION: /app/tests/fixtures must not exist in competition image.",
        }

    # S2-02: OFF-S3 strictly requires a valid, complete SHA256SUMS manifest in index_dir
    if not (index_dir / "SHA256SUMS").is_file():
        return {
            "passed": False,
            "error": f"OFF-S3 requires frozen index SHA256SUMS; missing in {index_dir}",
            "sha256_verification": {"passed": False, "missing_manifest": True},
        }
    try:
        sha_verification = verify_index_sha256sums(index_dir, require_complete=True)
    except Exception as exc:  # noqa: BLE001
        return {
            "passed": False,
            "error": f"Frozen index SHA256SUMS unreadable or malformed: {exc}",
            "sha256_verification": {"passed": False, "error": str(exc)},
        }
    if not sha_verification["passed"]:
        return {
            "passed": False,
            "error": "Frozen index SHA256SUMS verification failed (empty, incomplete, or mismatch)",
            "sha256_verification": sha_verification,
        }

    bounded_timeout_s = max(1.0, min(float(llm_timeout_s), 55.0))
    effective_cfg = resolve_effective_runtime_budget(
        load_app_config(),
        llm_timeout_s=bounded_timeout_s,
        llm_backend=llm_backend,
    )

    try:
        engine = HybridRetrievalEngine.from_frozen_index(
            index_dir,
            encoder=encoder,
            reranker=reranker,
            bge_model_path=None if encoder is not None else bge_model_path,
            reranker_model_path=None if reranker is not None else reranker_model_path,
            device=device,
            use_fp16=use_fp16,
            lazy_load_models=False,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "passed": False,
            "error": f"Failed to load offline MVP RAG stack: {type(exc).__name__}: {exc}",
            "index_dir": str(index_dir),
            "bge_model_path": str(bge_model_path),
            "reranker_model_path": str(reranker_model_path),
        }

    try:
        transport = _make_off_s3_tool_driving_transport() if mock_llm else None
        is_mock_s3 = mock_llm or (encoder is not None) or (reranker is not None)
        run_mode: Literal["MOCK_TEST", "SMOKE_TEST"] = (
            "MOCK_TEST" if is_mock_s3 else "SMOKE_TEST"
        )
        with tempfile.TemporaryDirectory(prefix="pc_taarag_off_s3_") as tmp_dir:
            dataset_path = Path(tmp_dir) / "off_s3_smoke_20.jsonl"
            dataset_path.write_text(
                "\n".join(json.dumps(q, ensure_ascii=False) for q in OFF_S3_SMOKE_QUESTIONS) + "\n",
                encoding="utf-8",
            )
            with LocalLLMClient(
                base_url=llm_base_url,
                model_name=model_name,
                backend=llm_backend,
                default_timeout_s=bounded_timeout_s,
                transport=transport,
            ) as llm_client:
                orchestrator = build_e05_agentic_pipeline(
                    llm_client=llm_client,
                    retrieval_engine=engine,
                    config=effective_cfg,
                    hw_monitor=HardwareMonitor(enable_gpu_probe=False),
                    env_name="competition",
                )
                registered_count = len(orchestrator.tool_registry.allowlist)
                all_real_tools = all(
                    not tool.is_stub
                    for name in orchestrator.tool_registry.allowlist
                    if (tool := orchestrator.tool_registry.get(name)) is not None
                )
                runner = EvaluationRunner(hw_monitor=HardwareMonitor(enable_gpu_probe=False))
                eval_report = runner.evaluate_dataset(
                    experiment_id="E05",
                    dataset_path=dataset_path,
                    pipeline_fn=orchestrator.run,
                    run_mode=run_mode,
                    n_boot=100,
                )

        m = eval_report["metrics"]
        predictions = eval_report["predictions"]
        all_mandatory = all(
            bool(row.get("mandatory_retrieval_executed", False))
            for row in predictions
        )
        fallback_count = sum(
            1
            for row in predictions
            if bool(row.get("fallback_used", False)) or bool(row.get("crashed", False))
        )
        llm_success_count = sum(
            1
            for row in predictions
            if not bool(row.get("fallback_used", False))
            and not bool(row.get("crashed", False))
            and row.get("predicted") in {"A", "B", "C", "D"}
        )
        from src.tools.schemas import P0_TOOL_SCHEMAS

        passed = (
            registered_count == len(P0_TOOL_SCHEMAS)
            and all_real_tools
            and m["total_questions"] == 20
            and m["output_validity_rate"] == 1.0
            and m["crash_rate"] == 0.0
            and all_mandatory
            and llm_success_count == 20
            and fallback_count == 0
            and not engine.last_degradation_events
        )
        return {
            "passed": passed,
            "run_mode": run_mode,
            "llm_backend": llm_backend,
            "llm_timeout_s": bounded_timeout_s,
            "index_dir": str(index_dir),
            "sha256_verification": sha_verification,
            "registered_p0_tools": registered_count,
            "all_real_p0_tools": all_real_tools,
            "no_test_fixtures_in_app": not fixtures_leaked,
            "total_questions": m["total_questions"],
            "llm_success_count": llm_success_count,
            "fallback_count": fallback_count,
            "accuracy": m["accuracy"],
            "output_validity_rate": m["output_validity_rate"],
            "crash_rate": m["crash_rate"],
            "all_mandatory_retrieval_executed": all_mandatory,
            "avg_tool_calls_per_question": m["avg_tool_calls_per_question"],
            "tool_execution_success_rate": m["tool_execution_success_rate"],
            "avg_latency_s": m["avg_latency_s"],
            "p95_latency_s": m["p95_latency_s"],
            "p99_latency_s": m["p99_latency_s"],
            "degradation_events": list(engine.last_degradation_events),
        }
    finally:
        engine.close()


def _audit_deployment_manifests(repo_root: Path) -> dict[str, Any]:
    """Statically audit Compose files shipped with the release (skipped inside the app image)."""
    compose_names = (
        "docker-compose.offline.yml",
        "docker-compose.llama.yml",
        "docker-compose.cpu.yml",
    )
    present = [repo_root / name for name in compose_names if (repo_root / name).is_file()]
    if not present:
        return {
            "passed": True,
            "skipped": True,
            "reason": "Compose files are not packaged inside the runtime image.",
        }

    violations: list[str] = []
    for path in present:
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if "stack_a" in path.read_text(encoding="utf-8").lower():
            violations.append(f"{path.name}: references forbidden Stack A")
        net = (doc.get("networks") or {}).get("offline_internal") or {}
        if net.get("internal") is not True:
            violations.append(f"{path.name}: offline_internal.internal must be true")
        for svc_name, svc in (doc.get("services") or {}).items():
            if svc.get("network_mode") or svc.get("ports"):
                violations.append(f"{path.name}:{svc_name}: network_mode/ports are forbidden")
            for vol in svc.get("volumes", []):
                text = str(vol)
                if (":/models" in text or ":/data/index" in text) and not text.endswith(":ro"):
                    violations.append(f"{path.name}:{svc_name}: {text} must be read-only")
    return {
        "passed": not violations,
        "skipped": False,
        "files_checked": [p.name for p in present],
        "violations": violations,
    }


def _audit_hardware_profiles() -> dict[str, Any]:
    """Validate all 4 packaged hardware profiles and confirm Stack A is never allowed."""
    configs_dir = Path(os.environ.get("PC_TAARAG_CONFIG", "")).parent / "hw_profiles"
    candidates = [
        configs_dir,
        Path("/app/configs/hw_profiles"),
        REPO_ROOT / "configs" / "hw_profiles",
    ]
    profiles_dir = next((c for c in candidates if (c / "tier_mid.yaml").is_file()), None)
    if profiles_dir is None:
        return {"passed": False, "error": "configs/hw_profiles/*.yaml not found"}

    errors: list[str] = []
    loaded: list[str] = []
    for name in HW_PROFILE_FILE_MAP:
        try:
            prof = load_hardware_profile(name, profiles_dir)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        loaded.append(prof.profile_name)
        if "stack_a" in prof.allowed_stacks:
            errors.append(f"{name}: Stack A must not be allowed")
    return {"passed": not errors and len(loaded) == 4, "profiles": loaded, "errors": errors}


def _run_off_s4_release_candidate(
    *,
    manifest_path: Path | None,
    models_dir: Path | None,
    index_dir: Path,
    bge_model_path: Path,
    reranker_model_path: Path,
    device: str = "cpu",
    use_fp16: bool = False,
    mock_llm: bool = False,
    llm_base_url: str = "http://127.0.0.1:8000/v1",
    model_name: str = "main-agent",
    llm_backend: Literal["vllm", "llama-server"] = "vllm",
    llm_timeout_s: float = 30.0,
    encoder: TextEncoder | None = None,
    reranker: CrossEncoderScorer | None = None,
    env: Mapping[str, str] | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Final Release-Candidate gate (``OFF-S4``: ``TC-OFF-001``/``TC-OFF-002``/``TC-PARAM-001``).

    Composes: competition-environment guard, strict 7B manifest (Stack A forbidden), fail-fast
    pre-flight integrity (``TC-OFF-002``), deployment-manifest and hardware-profile static audits,
    and the 20-question real-P0-tool end-to-end inference under ``PC_TAARAG_ENV=competition``.
    ``verify_no_egress`` is enforced by :func:`run_offline_smoke` for this stage.
    """
    source_env = os.environ if env is None else env
    checks: dict[str, Any] = {}

    env_mode = source_env.get("PC_TAARAG_ENV", "").strip().lower()
    tool_mode = (
        source_env.get("PC_TAARAG_TOOL_MODE") or source_env.get("TOOL_MODE") or ""
    ).strip().lower()
    checks["competition_env"] = {
        "passed": env_mode == "competition" and tool_mode != "stub",
        "PC_TAARAG_ENV": env_mode or None,
        "tool_mode": tool_mode or "real",
    }
    if not checks["competition_env"]["passed"]:
        checks["competition_env"]["error"] = (
            "OFF-S4 requires PC_TAARAG_ENV=competition and forbids TOOL_MODE='stub'."
        )
        return {"passed": False, "checks": checks, "error": checks["competition_env"]["error"]}

    if manifest_path is None or not manifest_path.is_file():
        err = f"OFF-S4 requires a parameter manifest (strict <= 7B); not found: {manifest_path}"
        checks["manifest"] = {"passed": False, "error": err}
        return {"passed": False, "checks": checks, "error": err}

    manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    stack_a = (
        str(manifest_raw.get("stack_profile", "")).lower() == "stack_a"
        or "stack_a" in json.dumps(manifest_raw).lower()
    )
    checks["stack_policy"] = {"passed": not stack_a, "stack_a_present": stack_a}

    resolved_models = models_dir or manifest_path.parent
    preflight = verify_preflight_integrity(
        models_dir=resolved_models,
        manifest_path=manifest_path,
        index_dir=index_dir,
        require_index=True,
        env=source_env,
    )
    checks["preflight_tc_off_002"] = {
        "passed": bool(preflight["passed"]),
        "errors": preflight["errors"],
        "checked_components": preflight["checked_components"],
    }
    checks["deployment_manifests"] = _audit_deployment_manifests(repo_root)
    checks["hardware_profiles"] = _audit_hardware_profiles()

    e2e = _run_off_s3_smoke_mvp_20(
        index_dir=index_dir,
        bge_model_path=bge_model_path,
        reranker_model_path=reranker_model_path,
        device=device,
        use_fp16=use_fp16,
        mock_llm=mock_llm,
        llm_base_url=llm_base_url,
        model_name=model_name,
        llm_backend=llm_backend,
        llm_timeout_s=llm_timeout_s,
        encoder=encoder,
        reranker=reranker,
        env=source_env,
    )
    checks["e2e_20_questions"] = e2e

    passed = all(bool(c.get("passed")) for c in checks.values())
    return {"passed": passed, "checks": checks}


def resolve_smoke_llm_backend(
    llm_backend: Literal["vllm", "llama-server"] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Literal["vllm", "llama-server"]:
    """Resolve effective LLM serving backend from explicit flag, env, or active HW profile."""
    if llm_backend is not None:
        return llm_backend
    source_env = os.environ if env is None else env
    env_eng = source_env.get("PC_TAARAG_LLM_ENGINE", "").strip().lower()
    if env_eng in {"vllm", "llama-server"}:
        return env_eng  # type: ignore[return-value]
    return load_app_config(
        hw_profile=source_env.get("PC_TAARAG_HW_PROFILE") or None
    ).hardware_profile.llm_engine


def run_offline_smoke(
    *,
    stage: OfflineStage = "OFF-S1",
    require_no_egress: bool = False,
    manifest_path: Path | None = None,
    models_dir: Path | None = None,
    llm_base_url: str = "http://127.0.0.1:8000/v1",
    model_name: str = "main-agent",
    mock_llm: bool = False,
    llm_backend: Literal["vllm", "llama-server"] | None = None,
    llm_timeout_s: float = 30.0,
    index_dir: Path | None = None,
    bge_model_path: Path | None = None,
    reranker_model_path: Path | None = None,
    device: str = "cpu",
    use_fp16: bool = False,
    env: Mapping[str, str] | None = None,
    connect_fn: ConnectFn | None = None,
    resolve_fn: ResolveFn | None = None,
    encoder: TextEncoder | None = None,
    reranker: CrossEncoderScorer | None = None,
) -> dict[str, Any]:
    """Execute the requested Shift-Left Offline Smoke Gate and return structured evidence."""
    env_check = check_offline_env_vars(env)
    checks: dict[str, Any] = {"offline_env": env_check}
    all_passed = bool(env_check["passed"])

    effective_backend = resolve_smoke_llm_backend(llm_backend, env=env)

    if stage == "OFF-S4":
        # Final Release Gate always enforces no-egress and a strict parameter manifest.
        require_no_egress = True
        if manifest_path is None:
            base_models = models_dir or _resolve_default_path("/models", "frozen_models")
            for cand in ("parameter_manifest.json", "parameter_manifest.stack_b.json"):
                if (base_models / cand).is_file():
                    manifest_path = base_models / cand
                    break

    if require_no_egress:
        egress_kwargs: dict[str, Any] = {}
        if connect_fn is not None:
            egress_kwargs["connect_fn"] = connect_fn
        if resolve_fn is not None:
            egress_kwargs["resolve_fn"] = resolve_fn
        egress_res = verify_no_egress(**egress_kwargs)
        checks["no_egress"] = egress_res
        all_passed = all_passed and bool(egress_res["passed"])
    else:
        checks["no_egress"] = {"skipped": True, "reason": "--require-no-egress not enabled"}

    if manifest_path is not None:
        try:
            manifest = audit_manifest(manifest_path)
            param_ok = bool(manifest.compliant_raw)
            checks["parameter_gate"] = {
                "passed": param_ok,
                "strict_raw_mode": True,
                "total_unique_parameters": manifest.total_unique_parameters,
                "total_raw_stored_parameters": manifest.total_raw_stored_parameters,
                "max_allowed_parameters": manifest.max_allowed_parameters,
            }
            all_passed = all_passed and param_ok
        except Exception as exc:
            checks["parameter_gate"] = {"passed": False, "error": str(exc)}
            all_passed = False
    else:
        checks["parameter_gate"] = {"skipped": True, "reason": "--manifest not provided"}

    if stage == "OFF-S1":
        e00_res = _run_off_s1_smoke_e00(
            llm_base_url=llm_base_url,
            model_name=model_name,
            mock_llm=mock_llm,
            llm_backend=effective_backend,
            llm_timeout_s=llm_timeout_s,
        )
        checks["stage_smoke"] = e00_res
        all_passed = all_passed and bool(e00_res["passed"])
    elif stage == "OFF-S2":
        resolved_index = index_dir or _resolve_default_path("/data/index", "data/index", "data/frozen_index")
        resolved_bge = bge_model_path or _resolve_default_path(
            "/models/Vietnamese_Embedding",
            "models/Vietnamese_Embedding",
            "/models/bge-m3",
            "frozen_models/bge-m3",
        )
        resolved_rr = reranker_model_path or _resolve_default_path(
            "/models/Vietnamese_Reranker",
            "models/Vietnamese_Reranker",
            "/models/bge-reranker-v2-m3",
            "frozen_models/bge-reranker-v2-m3",
        )
        off_s2_res = _run_off_s2_smoke_e04(
            index_dir=resolved_index,
            bge_model_path=resolved_bge,
            reranker_model_path=resolved_rr,
            device=device,
            use_fp16=use_fp16,
            mock_llm=mock_llm,
            llm_base_url=llm_base_url,
            model_name=model_name,
            encoder=encoder,
            reranker=reranker,
        )
        checks["stage_smoke"] = off_s2_res
        all_passed = all_passed and bool(off_s2_res["passed"])
    elif stage == "OFF-S3":
        resolved_index = index_dir or _resolve_default_path("/data/index", "data/index", "data/frozen_index")
        resolved_bge = bge_model_path or _resolve_default_path(
            "/models/Vietnamese_Embedding",
            "models/Vietnamese_Embedding",
            "/models/bge-m3",
            "frozen_models/bge-m3",
        )
        resolved_rr = reranker_model_path or _resolve_default_path(
            "/models/Vietnamese_Reranker",
            "models/Vietnamese_Reranker",
            "/models/bge-reranker-v2-m3",
            "frozen_models/bge-reranker-v2-m3",
        )
        off_s3_res = _run_off_s3_smoke_mvp_20(
            index_dir=resolved_index,
            bge_model_path=resolved_bge,
            reranker_model_path=resolved_rr,
            device=device,
            use_fp16=use_fp16,
            mock_llm=mock_llm,
            llm_base_url=llm_base_url,
            model_name=model_name,
            llm_backend=effective_backend,
            llm_timeout_s=llm_timeout_s,
            encoder=encoder,
            reranker=reranker,
            env=env,
        )
        checks["stage_smoke"] = off_s3_res
        all_passed = all_passed and bool(off_s3_res["passed"])
    else:
        resolved_index = index_dir or _resolve_default_path("/data/index", "data/index", "data/frozen_index")
        resolved_bge = bge_model_path or _resolve_default_path(
            "/models/Vietnamese_Embedding",
            "models/Vietnamese_Embedding",
            "/models/bge-m3",
            "frozen_models/bge-m3",
        )
        resolved_rr = reranker_model_path or _resolve_default_path(
            "/models/Vietnamese_Reranker",
            "models/Vietnamese_Reranker",
            "/models/bge-reranker-v2-m3",
            "frozen_models/bge-reranker-v2-m3",
        )
        off_s4_res = _run_off_s4_release_candidate(
            manifest_path=manifest_path,
            models_dir=models_dir,
            index_dir=resolved_index,
            bge_model_path=resolved_bge,
            reranker_model_path=resolved_rr,
            device=device,
            use_fp16=use_fp16,
            mock_llm=mock_llm,
            llm_base_url=llm_base_url,
            model_name=model_name,
            llm_backend=effective_backend,
            llm_timeout_s=llm_timeout_s,
            encoder=encoder,
            reranker=reranker,
            env=env,
        )
        checks["stage_smoke"] = off_s4_res
        all_passed = all_passed and bool(off_s4_res["passed"])

    is_mock_mode = mock_llm or (encoder is not None) or (reranker is not None)
    prov_index = (
        index_dir or _resolve_default_path("/data/index", "data/frozen_index")
        if stage != "OFF-S1"
        else None
    )
    return {
        "stage": stage,
        "execution_mode": "UNIT_SMOKE_MOCK" if is_mock_mode else "LIVE_OFFLINE_SMOKE",
        "passed": all_passed,
        "provenance": collect_run_provenance(
            manifest_path=manifest_path,
            index_dir=prov_index,
            effective_runtime_config={
                "stage": stage,
                "llm_backend": effective_backend,
                "llm_timeout_s": max(1.0, min(float(llm_timeout_s), 55.0)),
                "model_name": model_name,
                "device": device,
                "fp16": bool(use_fp16),
            },
            env=env,
        ),
        "checks": checks,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for offline_smoke_test.py."""
    parser = argparse.ArgumentParser(
        description="Run PC-TAARAG Shift-Left Offline Smoke Gate (OFF-S1..OFF-S4)."
    )
    parser.add_argument(
        "--stage",
        default="OFF-S1",
        choices=["OFF-S1", "OFF-S2", "OFF-S3", "OFF-S4"],
        help="Offline verification gate stage (default: OFF-S1).",
    )
    parser.add_argument(
        "--require-no-egress",
        action="store_true",
        help="Require verify_no_egress.py to confirm 100%% blocked outbound Internet.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional parameter_manifest.json to audit via strict count_parameters.py.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Models directory for OFF-S4 pre-flight (default: /models or frozen_models).",
    )
    parser.add_argument(
        "--llm-base-url",
        default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="Local LLM OpenAI-compatible base URL.",
    )
    parser.add_argument(
        "--model-name",
        default="main-agent",
        help="Served local model name.",
    )
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="Use offline httpx.MockTransport for 5-question smoke test (no GPU required).",
    )
    parser.add_argument(
        "--llm-backend",
        default=None,
        choices=["vllm", "llama-server"],
        help=(
            "Serving backend dialect ('vllm' or 'llama-server'); defaults to active "
            "hardware profile / PC_TAARAG_LLM_ENGINE."
        ),
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=30.0,
        help="Per-request timeout in seconds for local LLM calls (capped at 55s).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Frozen index directory for OFF-S2+ (default: /data/index or data/frozen_index).",
    )
    parser.add_argument(
        "--bge-model-path",
        type=Path,
        default=None,
        help="Local BGE-M3 directory for OFF-S2+ (default: /models/bge-m3).",
    )
    parser.add_argument(
        "--reranker-model-path",
        type=Path,
        default=None,
        help="Local BGE reranker directory for OFF-S2+ (default: /models/bge-reranker-v2-m3).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for OFF-S2 local encoder/reranker ('cpu' or 'cuda').",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Enable FP16 for CUDA BGE models in OFF-S2.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path to save JSON smoke report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on smoke PASS and 1 on any compliance failure."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    report = run_offline_smoke(
        stage=args.stage,
        require_no_egress=args.require_no_egress,
        manifest_path=args.manifest,
        models_dir=args.models_dir,
        llm_base_url=args.llm_base_url,
        model_name=args.model_name,
        mock_llm=args.mock_llm,
        llm_backend=args.llm_backend,
        llm_timeout_s=args.llm_timeout,
        index_dir=args.index_dir,
        bge_model_path=args.bge_model_path,
        reranker_model_path=args.reranker_model_path,
        device=args.device,
        use_fp16=args.fp16,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
