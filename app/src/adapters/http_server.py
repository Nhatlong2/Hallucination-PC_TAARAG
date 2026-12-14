"""Local HTTP adapter exposing ``GET /health`` and ``POST /predict`` (M7-T01 / OQ-04, FR-013).

Ready for BTC REST-style evaluation while keeping the competition runtime *offline and
dependency-free*: the server is built on the Python standard library
(``http.server.ThreadingHTTPServer``), so **no web framework is added to
``requirements.lock.txt``** (CON-005, CON-009) and nothing is ever published outside the
isolated ``internal: true`` Docker network. It adds **0 neural parameters**.

Contract (``docs/API_CONTRACTS.md §1``, wrapping ``BTCIOAdapter`` + ``AgentOrchestrator``):

* ``GET /health``  -> ``200 {"status": "ok", ...}``
* ``POST /predict`` with a single-question JSON object -> ``200 {"question_id", "answer"}``.
  A parseable question ALWAYS yields a valid answer within ``hard_timeout_s`` (<= 60 s): pipeline
  exceptions or deadline overruns are recovered by the deterministic fallback selector
  (Crash Rate = 0%, Output Validity = 100%). Malformed payloads return ``4xx`` JSON errors.

Inference is serialised on a single worker thread (the retrieval engine / GPU are not
re-entrant); HTTP handling itself stays concurrent so ``/health`` never blocks.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextvars import copy_context
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PureWindowsPath
from typing import Any

from src.adapters.btc_io import BTCIOAdapter, MultiAnswerFormat
from src.contracts.models import AgentState, FinalAnswer, QuestionInput

PipelineResult = tuple[FinalAnswer, AgentState]
PipelineFn = Callable[[QuestionInput], PipelineResult]
PredictionWait = Callable[[Future[PipelineResult], float], PipelineResult]

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_HARD_TIMEOUT_S = 60.0
MAX_BODY_BYTES = 1 << 20  # 1 MiB request cap
DEFAULT_MAX_TRACE_ENTRIES = 64

_SENSITIVE_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\[^\s\"'<>|]+|/(?:app|models|data|logs|content|home|root|etc|tmp|var)/[^\s\"'<>|]+)"
)
_WHITESPACE_RE = re.compile(r"\s+")


def _sanitize_display_text(text: Any, *, max_len: int = 280) -> str:
    """Compact whitespace, redact filesystem paths, and cap length for safe UI display."""
    if text is None:
        return ""
    cleaned = _WHITESPACE_RE.sub(" ", str(text)).strip()
    cleaned = _SENSITIVE_PATH_RE.sub("[local-path]", cleaned)
    if len(cleaned) > max_len:
        return cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def _summarize_tool_entry(
    tool_name: str,
    tool_id: str,
    arguments: dict[str, Any],
    status: str,
    data: dict[str, Any] | None,
    error_code: str | None,
    latency_ms: float,
) -> dict[str, Any]:
    """Extract safe, structured display fields from one real ToolCall/ToolResult pair."""
    entry: dict[str, Any] = {
        "tool_name": tool_name,
        "tool_id": tool_id,
        "status": status,
        "latency_ms": round(float(latency_ms), 2),
        "expression": None,
        "result": None,
        "unit": None,
        "summary": "",
        "error_code": error_code,
    }
    if status != "ok" or not isinstance(data, dict):
        entry["summary"] = (
            f"{tool_name}: {status}" + (f" ({error_code})" if error_code else "")
        )
        return entry

    if tool_name in {"bitwise_calculator", "error_control_calculator", "bus_phy_calculator"}:
        steps = data.get("steps")
        if isinstance(steps, list):
            entry["steps"] = [
                _sanitize_display_text(step, max_len=240)
                for step in steps[:6] if isinstance(step, str) and step.strip()
            ]
        page = data.get("source_page")
        if isinstance(page, (str, int)) and not isinstance(page, bool):
            entry["source_page"] = _sanitize_display_text(page, max_len=96)

    if tool_name == "safe_calculator":
        expr = _sanitize_display_text(
            data.get("expression_parsed") or arguments.get("expression"),
            max_len=160,
        )
        formatted = _sanitize_display_text(data.get("formatted") or data.get("result"), max_len=64)
        entry["expression"] = expr or None
        entry["result"] = formatted or None
        entry["summary"] = f"{expr} = {formatted}" if expr else f"Kết quả: {formatted}"
    elif tool_name == "unit_converter":
        src_val = arguments.get("value")
        from_u = _sanitize_display_text(
            data.get("from_unit") or arguments.get("from_unit"), max_len=24
        )
        to_u = _sanitize_display_text(data.get("to_unit") or arguments.get("to_unit"), max_len=24)
        conv = data.get("converted_value")
        entry["expression"] = (
            f"{src_val} {from_u} -> {to_u}" if src_val is not None else f"{from_u} -> {to_u}"
        )
        entry["result"] = _sanitize_display_text(conv, max_len=64)
        entry["unit"] = to_u or None
        entry["summary"] = f"{src_val} {from_u} = {conv} {to_u}"
    elif tool_name == "calculate_subnet":
        cidr = _sanitize_display_text(arguments.get("cidr") or arguments.get("ip"), max_len=64)
        net = _sanitize_display_text(data.get("network_address"), max_len=48)
        bcast = _sanitize_display_text(data.get("broadcast_address"), max_len=48)
        hosts = data.get("usable_hosts")
        prefix = data.get("prefix_length")
        entry["expression"] = cidr or None
        entry["result"] = f"network={net}, broadcast={bcast}, usable_hosts={hosts}"
        entry["unit"] = f"/{prefix}" if prefix is not None else None
        entry["summary"] = (
            f"{cidr}: network {net}, broadcast {bcast}, {hosts} usable hosts"
        )
    elif tool_name == "check_same_subnet":
        same = data.get("same_subnet_mutual")
        entry["expression"] = _sanitize_display_text(
            f"{arguments.get('ip_a', '')} vs {arguments.get('ip_b', '')}",
            max_len=100,
        )
        entry["result"] = "Cùng subnet" if same else "Khác subnet"
        entry["summary"] = (
            f"{entry['expression']}: {entry['result']} "
            f"(netA={data.get('network_a', '')}, netB={data.get('network_b', '')})"
        )
    elif tool_name == "convert_number_base":
        val = _sanitize_display_text(arguments.get("value"), max_len=64)
        from_b = arguments.get("from_base")
        entry["expression"] = f"{val} (base {from_b})"
        entry["result"] = (
            f"DEC={data.get('dec_unsigned')}, HEX={data.get('hex')}, BIN={data.get('bin')}"
        )
        entry["summary"] = f"{entry['expression']} -> {entry['result']}"
    elif tool_name == "bitwise_calculator":
        op = _sanitize_display_text(arguments.get("operation"), max_len=32)
        entry["expression"] = _sanitize_display_text(
            f"{op}({arguments.get('operand_a') or arguments.get('hex_bytes') or ''}"
            + (f", {arguments.get('operand_b')}" if arguments.get("operand_b") is not None else "")
            + ")",
            max_len=120,
        )
        entry["result"] = _sanitize_display_text(
            data.get("result_hex") or data.get("result_dec"), max_len=64
        )
        entry["summary"] = f"{entry['expression']} = {entry['result']}"
    elif tool_name == "modbus_decoder":
        mode = _sanitize_display_text(data.get("mode"), max_len=16)
        fn = _sanitize_display_text(data.get("function_name"), max_len=64)
        crc = data.get("crc_valid")
        entry["expression"] = _sanitize_display_text(arguments.get("frame_hex"), max_len=96)
        entry["result"] = f"{mode.upper()} FC={data.get('function_code')} ({fn}), crc_valid={crc}"
        entry["summary"] = entry["result"]
    elif tool_name == "lookup_protocol":
        proto = _sanitize_display_text(data.get("protocol"), max_len=48)
        ports = ", ".join(str(p) for p in (data.get("default_ports") or [])[:4])
        entry["expression"] = proto or _sanitize_display_text(
            arguments.get("protocol_name"), max_len=48
        )
        entry["result"] = (
            f"ports=[{ports}]"
            if ports
            else _sanitize_display_text(data.get("physical_medium"), max_len=80)
        )
        entry["summary"] = f"{proto}: {entry['result']}"
    elif tool_name in {"error_control_calculator", "bus_phy_calculator"}:
        op_name = _sanitize_display_text(data.get("operation") or arguments.get("operation"), max_len=48)
        entry["expression"] = op_name
        entry["result"] = _sanitize_display_text(data.get("result"), max_len=96)
        entry["unit"] = _sanitize_display_text(data.get("unit"), max_len=24) or None
        entry["summary"] = _sanitize_display_text(data.get("summary"), max_len=160) or f"{tool_name}: ok"
    else:
        chunks = data.get("chunks")
        if isinstance(chunks, list):
            entry["summary"] = f"{tool_name}: {len(chunks)} đoạn bằng chứng"
        else:
            keys = sorted(str(k) for k in data.keys())[:5]
            entry["summary"] = (
                f"{tool_name}: ok ({', '.join(keys)})" if keys else f"{tool_name}: ok"
            )
    return entry


def build_sanitized_trace(
    *,
    trace_id: str,
    run_id: str,
    answer: FinalAnswer,
    state: AgentState | None,
    adapter_response: dict[str, Any],
    elapsed_ms: float,
    multi_answer_format: MultiAnswerFormat,
    lowercase_label: bool,
) -> dict[str, Any]:
    """Build a strictly filtered, safe-for-UI trace summary from FinalAnswer/AgentState."""
    cited_set = set(answer.cited_evidence_ids or [])
    citations: list[dict[str, Any]] = []
    if state is not None and state.evidences:
        ordered = sorted(
            state.evidences,
            key=lambda ev: (
                0 if (ev.evidence_id in cited_set or ev.chunk_id in cited_set) else 1,
                -ev.rerank_score,
            ),
        )
        for ev in ordered[:6]:
            fig_path = getattr(ev, "figure_path", None)
            fig_url = None
            if isinstance(fig_path, str) and fig_path.strip():
                norm_fp = fig_path.replace("\\", "/").strip()
                fig_url = norm_fp if norm_fp.startswith("/assets/figures/") else f"/assets/figures/{norm_fp.rsplit('/', 1)[-1]}"
            citations.append(
                {
                    "evidence_id": _sanitize_display_text(ev.evidence_id, max_len=48),
                    "source_title": _sanitize_display_text(ev.source_title, max_len=120)
                    or "Chưa ghi nhận",
                    "section_path": _sanitize_display_text(ev.section_path, max_len=140)
                    or "Chưa ghi nhận",
                    "page_range": _sanitize_display_text(ev.page_range, max_len=32)
                    or "Chưa ghi nhận",
                    "book_page": getattr(ev, "book_page", None),
                    "figure_id": _sanitize_display_text(getattr(ev, "figure_id", None), max_len=40) or None,
                    "figure_path": fig_path,
                    "figure_url": fig_url,
                    "rerank_score": round(float(ev.rerank_score), 4),
                    "retrieval_channel": ev.retrieval_channel,
                    "linked_options": [lbl.value for lbl in ev.linked_options],
                    "cited": bool(ev.evidence_id in cited_set or ev.chunk_id in cited_set),
                    "excerpt": _sanitize_display_text(ev.content, max_len=360) or None,
                }
            )
    elif cited_set:
        for cid in sorted(cited_set)[:6]:
            citations.append(
                {
                    "evidence_id": _sanitize_display_text(cid, max_len=64),
                    "source_title": "Chưa ghi nhận",
                    "section_path": "Chưa ghi nhận",
                    "page_range": "Chưa ghi nhận",
                    "rerank_score": None,
                    "retrieval_channel": "mandatory_hybrid",
                    "linked_options": [],
                    "cited": True,
                    "excerpt": None,
                }
            )

    tools: list[dict[str, Any]] = []
    if state is not None and state.tool_history:
        for call, res in state.tool_history:
            if call.tool_name in {"submit_answer", "__malformed__"}:
                continue
            tools.append(
                _summarize_tool_entry(
                    tool_name=call.tool_name,
                    tool_id=call.tool_id,
                    arguments=dict(call.arguments or {}),
                    status=res.status,
                    data=res.data if isinstance(res.data, dict) else None,
                    error_code=res.error_code,
                    latency_ms=res.latency_ms,
                )
            )
    elif answer.used_tools:
        for tool_name in answer.used_tools:
            if tool_name == "submit_answer":
                continue
            tools.append(
                {
                    "tool_name": _sanitize_display_text(tool_name, max_len=64),
                    "tool_id": None,
                    "status": "ok",
                    "latency_ms": None,
                    "expression": None,
                    "result": None,
                    "unit": None,
                    "summary": f"{tool_name}: đã ghi nhận trong FinalAnswer",
                    "error_code": None,
                }
            )

    figures: list[dict[str, Any]] = []
    seen_fig_urls: set[str] = set()
    for c in citations:
        furl = c.get("figure_url")
        if furl and furl not in seen_fig_urls:
            seen_fig_urls.add(furl)
            figures.append(
                {
                    "figure_id": c.get("figure_id") or furl.rsplit("/", 1)[-1],
                    "figure_url": furl,
                    "book_page": c.get("book_page"),
                    "page_range": c.get("page_range"),
                    "section_path": c.get("section_path"),
                    "evidence_id": c.get("evidence_id"),
                }
            )
            if len(figures) >= 4:
                break

    metrics = answer.metrics
    return {
        "trace_id": trace_id,
        "run_id": run_id,
        "question_id": answer.question_id,
        "question_type": answer.question_type.value,
        "adapter_response": adapter_response,
        "normalized_answers": [lbl.value for lbl in (answer.answers or [answer.answer])],
        "multi_answer_format": multi_answer_format,
        "lowercase_label": lowercase_label,
        "mandatory_retrieval_executed": bool(answer.mandatory_retrieval_executed),
        "fallback_used": bool(answer.fallback_used),
        "rationale": _sanitize_display_text(answer.rationale, max_len=280) or "Chưa ghi nhận",
        "citations": citations,
        "figures": figures,
        "tools": tools,
        "used_tools": [t["tool_name"] for t in tools],
        "has_calculation_tool_ok": any(
            t["status"] == "ok"
            and t["tool_name"]
            in {
                "safe_calculator",
                "unit_converter",
                "calculate_subnet",
                "check_same_subnet",
                "convert_number_base",
                "bitwise_calculator",
                "error_control_calculator",
                "bus_phy_calculator",
                "modbus_decoder",
            }
            for t in tools
        ),
        "elapsed_ms": round(float(elapsed_ms), 2),
        "metrics": {
            "total_latency_ms": round(float(metrics.total_latency_ms), 2),
            "retrieval_latency_ms": round(float(metrics.retrieval_latency_ms), 2),
            "main_llm_latency_ms": round(float(metrics.main_llm_latency_ms), 2),
            "tool_latency_ms": round(float(metrics.tool_latency_ms), 2),
            "steps_executed": int(metrics.steps_executed),
            "tool_calls_executed": int(metrics.tool_calls_executed),
            "tool_calls_succeeded": int(metrics.tool_calls_succeeded),
            "fallback_triggered": bool(metrics.fallback_triggered),
        },
        "stop_reason": _sanitize_display_text(state.stop_reason, max_len=96)
        if (state is not None and state.stop_reason)
        else None,
    }


class PredictService:
    """Framework-agnostic ``/health`` and ``/predict`` logic (unit-testable without sockets)."""

    def __init__(
        self,
        pipeline_fn: PipelineFn,
        *,
        adapter: BTCIOAdapter | None = None,
        hard_timeout_s: float = DEFAULT_HARD_TIMEOUT_S,
        max_hard_timeout_s: float = 90.0,
        fallback_fn: Callable[[QuestionInput, Exception, float], FinalAnswer] | None = None,
        hw_profile: str | None = None,
        llm_backend: str | None = None,
        run_id: str | None = None,
        enable_trace_capture: bool = False,
        max_trace_entries: int = DEFAULT_MAX_TRACE_ENTRIES,
        runtime_metadata: Mapping[str, str] | None = None,
    ) -> None:
        if max_hard_timeout_s <= 0.0:
            raise ValueError("max_hard_timeout_s must be > 0 seconds.")
        if not 0.0 < hard_timeout_s <= max_hard_timeout_s:
            raise ValueError(
                f"hard_timeout_s must be in (0, {max_hard_timeout_s:g}] seconds (CON-DOC-03)."
            )
        self._pipeline_fn = pipeline_fn
        self._adapter = adapter if adapter is not None else BTCIOAdapter()
        self._hard_timeout_s = float(hard_timeout_s)
        self._max_hard_timeout_s = float(max_hard_timeout_s)
        self._fallback_fn = fallback_fn
        self._hw_profile = hw_profile
        self._llm_backend = llm_backend
        self._runtime_metadata = {
            key: _sanitize_display_text(value)
            for key, value in (runtime_metadata or {}).items()
            if key in {"pipeline_mode", "fast_path_mode", "mc_binary_mode", "llm_model_id"}
        }
        model_id = (runtime_metadata or {}).get("llm_model_id", "").strip()
        if Path(model_id).is_absolute() or PureWindowsPath(model_id).is_absolute():
            self._runtime_metadata["llm_model_id"] = "[local-path]"
        self._run_id = (run_id or "competition-http").strip() or "competition-http"
        self._enable_trace_capture = bool(enable_trace_capture)
        self._max_trace_entries = max(1, int(max_trace_entries))
        self._trace_lock = threading.Lock()
        self._traces_by_id: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._latest_trace_by_qid: dict[str, str] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pc-taarag-predict")
        self.requests_served = 0

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def max_hard_timeout_s(self) -> float:
        return self._max_hard_timeout_s

    def adapter_config(self) -> dict[str, Any]:
        return {
            "lowercase_label": self._adapter.lowercase_label,
            "multi_answer_format": self._adapter.multi_answer_format,
            "multi_answer_delimiter": self._adapter.multi_answer_delimiter,
        }

    def _record_trace(self, trace: dict[str, Any]) -> None:
        trace_id = str(trace["trace_id"])
        qid = str(trace["question_id"])
        with self._trace_lock:
            self._traces_by_id[trace_id] = trace
            self._traces_by_id.move_to_end(trace_id)
            self._latest_trace_by_qid[qid] = trace_id
            while len(self._traces_by_id) > self._max_trace_entries:
                evicted_id, evicted_val = self._traces_by_id.popitem(last=False)
                evicted_qid = str(evicted_val.get("question_id", ""))
                if self._latest_trace_by_qid.get(evicted_qid) == evicted_id:
                    self._latest_trace_by_qid.pop(evicted_qid, None)

    def get_trace(
        self,
        *,
        question_id: str | None = None,
        trace_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Read-only lookup for a recorded sanitized trace (never invokes the pipeline)."""
        if not self._enable_trace_capture:
            return None
        with self._trace_lock:
            entry: dict[str, Any] | None = None
            if trace_id:
                entry = self._traces_by_id.get(trace_id)
            elif question_id:
                latest_id = self._latest_trace_by_qid.get(question_id)
                if latest_id is not None:
                    entry = self._traces_by_id.get(latest_id)
            if entry is None:
                return None
            if run_id and entry.get("run_id") != run_id:
                return None
            if question_id and entry.get("question_id") != question_id:
                return None
            return dict(entry)

    # ------------------------------------------------------------------ helpers
    def _fallback(self, question: QuestionInput, error: Exception, elapsed_s: float) -> FinalAnswer:
        if self._fallback_fn is not None:
            return self._fallback_fn(question, error, elapsed_s)
        from scripts.run_batch import _emergency_fallback_answer  # lazy: avoids heavy imports

        return _emergency_fallback_answer(question, error=error, elapsed_ms=elapsed_s * 1000.0)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ endpoints
    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "pc-taarag-http",
            "env": os.environ.get("PC_TAARAG_ENV", "competition"),
            "hw_profile": self._hw_profile or os.environ.get("PC_TAARAG_HW_PROFILE", "TIER_MID"),
            "llm_backend": self._llm_backend or os.environ.get("PC_TAARAG_LLM_ENGINE", "vllm"),
            "hard_timeout_s": self._hard_timeout_s,
            **self._runtime_metadata,
        }

    def predict_with_trace_id(
        self, payload: Any, *, wait_for_result: PredictionWait | None = None
    ) -> tuple[int, dict[str, Any], str | None]:
        """Run single-question inference ONCE and return ``(http_status, json_body, trace_id)``."""
        if not isinstance(payload, dict):
            return HTTPStatus.BAD_REQUEST, {"error": "Request body must be a JSON object."}, None

        parse_payload: dict[str, Any] = payload
        extended_budget_s: float | None = None
        if self._max_hard_timeout_s > 90.0:
            raw_budget = payload.get("time_budget_seconds")
            if raw_budget not in (None, ""):
                qid = payload.get("question_id") or payload.get("id") or payload.get("qid")
                if isinstance(raw_budget, bool):
                    err_body: dict[str, Any] = {
                        "error": "Invalid question payload: time_budget_seconds must be a number."
                    }
                    if qid is not None:
                        err_body["question_id"] = str(qid)[:128]
                    return HTTPStatus.UNPROCESSABLE_ENTITY, err_body, None
                try:
                    parsed_budget = float(raw_budget)
                except (TypeError, ValueError):
                    err_body = {
                        "error": "Invalid question payload: time_budget_seconds must be a number."
                    }
                    if qid is not None:
                        err_body["question_id"] = str(qid)[:128]
                    return HTTPStatus.UNPROCESSABLE_ENTITY, err_body, None
                if not math.isfinite(parsed_budget) or not (
                    5.0 < parsed_budget <= self._max_hard_timeout_s
                ):
                    err_body = {
                        "error": (
                            "Invalid question payload: time_budget_seconds must be in "
                            f"(5, {self._max_hard_timeout_s:g}] seconds."
                        )
                    }
                    if qid is not None:
                        err_body["question_id"] = str(qid)[:128]
                    return HTTPStatus.UNPROCESSABLE_ENTITY, err_body, None
                if parsed_budget > 90.0:
                    extended_budget_s = parsed_budget
                    parse_payload = dict(payload)
                    parse_payload["time_budget_seconds"] = 90.0
            elif self._hard_timeout_s > 60.0:
                extended_budget_s = self._hard_timeout_s

        try:
            question = self._adapter.parse_single_question_request(parse_payload)
        except (ValueError, TypeError, KeyError) as exc:
            qid = payload.get("question_id") or payload.get("id") or payload.get("qid")
            body: dict[str, Any] = {"error": f"Invalid question payload: {exc}"[:500]}
            if qid is not None:
                body["question_id"] = str(qid)[:128]
            return HTTPStatus.UNPROCESSABLE_ENTITY, body, None

        requested_timeout = (
            extended_budget_s
            if extended_budget_s is not None
            else float(question.time_budget_seconds)
        )
        effective_timeout = min(self._hard_timeout_s, requested_timeout)
        if "_demo_time_budget_seconds" in question.metadata or (
            self._max_hard_timeout_s > 90.0 and effective_timeout > 5.0
        ):
            cleaned_meta = {
                k: v for k, v in question.metadata.items() if k != "_demo_time_budget_seconds"
            }
            if self._max_hard_timeout_s > 90.0 and effective_timeout > 5.0:
                cleaned_meta["_demo_time_budget_seconds"] = effective_timeout
            question = question.model_copy(update={"metadata": cleaned_meta})
        t0 = time.perf_counter()
        state: AgentState | None = None
        future = (
            self._executor.submit(copy_context().run, self._pipeline_fn, question)
            if wait_for_result is not None
            else self._executor.submit(self._pipeline_fn, question)
        )
        try:
            if wait_for_result is None:
                answer, state = future.result(timeout=effective_timeout)
            else:
                answer, state = wait_for_result(future, effective_timeout)
        except FutureTimeoutError:
            future.cancel()
            answer = self._fallback(
                question,
                TimeoutError(f"hard_timeout_s={effective_timeout:.1f}s exceeded"),
                time.perf_counter() - t0,
            )
        except Exception as exc:  # noqa: BLE001 - crash isolation: Crash Rate must stay 0%
            answer = self._fallback(question, exc, time.perf_counter() - t0)

        elapsed_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
        self.requests_served += 1
        formatted = self._adapter.format_single_question_response(answer)
        trace_id: str | None = None
        if self._enable_trace_capture:
            trace_id = uuid.uuid4().hex[:16]
            trace_entry = build_sanitized_trace(
                trace_id=trace_id,
                run_id=self._run_id,
                answer=answer,
                state=state if isinstance(state, AgentState) else None,
                adapter_response=formatted,
                elapsed_ms=elapsed_ms,
                multi_answer_format=self._adapter.multi_answer_format,
                lowercase_label=self._adapter.lowercase_label,
            )
            self._record_trace(trace_entry)
        return HTTPStatus.OK, formatted, trace_id

    def predict(self, payload: Any) -> tuple[int, dict[str, Any]]:
        """Return ``(http_status, json_body)`` for one single-question request."""
        status, body, _trace_id = self.predict_with_trace_id(payload)
        return status, body


def _make_handler(service: PredictService) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "PC-TAARAG"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # never log question text; audit trail lives in StructuredAuditLogger

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] == "/health":
                self._send_json(HTTPStatus.OK, service.health())
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] != "/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"Content-Length must be in 1..{MAX_BODY_BYTES} bytes."},
                )
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8-sig"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Malformed JSON: {exc}"[:500]})
                return
            status, body = service.predict(payload)
            self._send_json(status, body)

    return _Handler


def make_server(
    service: PredictService,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> ThreadingHTTPServer:
    """Create (not start) the HTTP server; ``port=0`` selects a free ephemeral port."""
    server = ThreadingHTTPServer((host, port), _make_handler(service))
    server.daemon_threads = True
    return server


def build_arg_parser() -> argparse.ArgumentParser:
    from src.evaluation.runner import add_runtime_pipeline_argument

    parser = argparse.ArgumentParser(description="PC-TAARAG local HTTP API (/health, /predict).")
    parser.add_argument("--host", default=os.environ.get("PC_TAARAG_HTTP_HOST", DEFAULT_HOST))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("PC_TAARAG_HTTP_PORT", DEFAULT_PORT))
    )
    parser.add_argument("--hard-timeout-s", type=float, default=DEFAULT_HARD_TIMEOUT_S)
    parser.add_argument("--config", type=Path, default=None)
    add_runtime_pipeline_argument(parser)
    parser.add_argument("--hw-profile", default=None)
    parser.add_argument("--llm-backend", choices=["vllm", "llama-server"], default=None)
    parser.add_argument("--llm-timeout", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--bge-model-path", type=Path, default=None)
    parser.add_argument("--reranker-model-path", type=Path, default=None)
    parser.add_argument(
        "--base-url", default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
    )
    parser.add_argument("--model-name", default="main-agent")
    parser.add_argument("--device", help="Override the hardware profile's RAG devices.")
    parser.add_argument(
        "--fp16", action=argparse.BooleanOptionalAction, default=None,
        help="Override the hardware profile's RAG FP16 setting.",
    )
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--run-id", default="competition-http")
    parser.add_argument("--lowercase-label", action="store_true")
    parser.add_argument(
        "--multi-answer-format", choices=["csv_string", "list"], default="csv_string"
    )
    return parser


def resolve_http_config(args: argparse.Namespace) -> Any:
    """Resolve effective HTTP runtime config (profile + PC_TAARAG_LLM_ENGINE + CLI overrides)."""
    from src.config.loader import load_app_config, resolve_effective_runtime_budget

    base_cfg = load_app_config(args.config, hw_profile=args.hw_profile)
    return resolve_effective_runtime_budget(
        base_cfg,
        llm_timeout_s=args.llm_timeout,
        max_tokens=args.max_tokens,
        hard_timeout_s=min(float(args.hard_timeout_s), 60.0),
        llm_backend=args.llm_backend,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Boot the real Stack B pipeline (14 P0 tools) behind the local HTTP API."""
    args = build_arg_parser().parse_args(argv)

    from scripts.run_batch import _resolve_default_path, enforce_real_tool_mode_guard

    try:
        enforce_real_tool_mode_guard()
    except RuntimeError as exc:
        print(f"[FATAL GUARDRAIL] {exc}", file=sys.stderr)
        return 2

    from src.agents.llm_client import LocalLLMClient
    from src.evaluation.runner import (
        build_runtime_pipeline,
        resolve_runtime_pipeline_mode,
        runtime_pipeline_metadata,
    )
    from src.observability.audit_logger import StructuredAuditLogger
    from src.observability.hw_monitor import HardwareMonitor
    from src.retrieval.hybrid_engine import HybridRetrievalEngine

    index_dir = args.index_dir or _resolve_default_path("/data/index", "data/index", "data/frozen_index")
    bge_path = args.bge_model_path or _resolve_default_path(
        "/models/Vietnamese_Embedding",
        "models/Vietnamese_Embedding",
        "/models/bge-m3",
        "frozen_models/bge-m3",
    )
    rr_path = args.reranker_model_path or _resolve_default_path(
        "/models/Vietnamese_Reranker",
        "models/Vietnamese_Reranker",
        "/models/bge-reranker-v2-m3",
        "frozen_models/bge-reranker-v2-m3",
    )
    log_dir = args.log_dir or (Path("/logs") if Path("/logs").exists() else Path("logs"))

    config = resolve_http_config(args)
    try:
        pipeline_mode = resolve_runtime_pipeline_mode(config, args.pipeline_mode)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    audit_logger = StructuredAuditLogger(log_dir, run_id=args.run_id)
    adapter_format: MultiAnswerFormat = args.multi_answer_format

    engine: HybridRetrievalEngine | None = None
    service: PredictService | None = None
    logging.basicConfig()
    logging.getLogger("src.retrieval").setLevel(logging.INFO)
    try:
        engine = HybridRetrievalEngine.from_frozen_index(
            index_dir,
            bge_model_path=bge_path,
            reranker_model_path=rr_path,
            hardware_profile=config.hardware_profile,
            device=args.device,
            use_fp16=args.fp16,
            lazy_load_models=False,
        )
        with LocalLLMClient(
            base_url=args.base_url,
            model_name=args.model_name,
            backend=config.hardware_profile.llm_engine,
            max_retries=config.llm.http_retries,
            retry_backoff_s=config.llm.retry_backoff_s,
            default_timeout_s=config.llm.request_timeout_s,
        ) as llm_client:
            orchestrator = build_runtime_pipeline(
                pipeline_mode=pipeline_mode,
                llm_client=llm_client,
                retrieval_engine=engine,
                config=config,
                audit_logger=audit_logger,
                hw_monitor=HardwareMonitor(),
            )
            service = PredictService(
                orchestrator.run,
                adapter=BTCIOAdapter(
                    lowercase_label=args.lowercase_label,
                    multi_answer_format=adapter_format,
                ),
                hard_timeout_s=args.hard_timeout_s,
                hw_profile=config.hardware_profile.profile_name,
                llm_backend=config.hardware_profile.llm_engine,
                run_id=args.run_id,
                runtime_metadata=runtime_pipeline_metadata(config, pipeline_mode),
            )
            server = make_server(service, host=args.host, port=args.port)
            print(
                f"[PC-TAARAG HTTP] listening on {args.host}:{server.server_address[1]} "
                "(internal network only; no published ports)",
                file=sys.stderr,
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
    except Exception as exc:  # noqa: BLE001
        print(f"[FATAL HTTP SERVER ERROR] {exc}", file=sys.stderr)
        return 1
    finally:
        if service is not None:
            service.close()
        if engine is not None:
            engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
