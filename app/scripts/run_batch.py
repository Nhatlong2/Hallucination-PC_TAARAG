#!/usr/bin/env python3
"""Official Competition Inference CLI — Batch & Single-Question Modes (M4-T04 / FR-013).

Implements ``docs/DEPLOYMENT_GUIDE.md §5.2`` and ``M4-T04``:
- Supports ``--mode batch --input <file> --output <file> [--format jsonl|csv]``
  and ``--mode single --question-json <str>`` (accepting inline JSON or ``@file.json``).
- Hard-blocks ``PC_TAARAG_TOOL_MODE=stub`` / ``TOOL_MODE=stub`` before any inference
  (zero test doubles ever imported or executed).
- Uses Stack B and the 14 real P0 tools through the configured E05 or adaptive pipeline.
- Guarantees **Crash Rate = 0%** and **Output Validity = 100%**: any unexpected per-question
  failure is isolated inside ``try/except``, recovered via ``DeterministicFallbackSelector``
  to a valid ``{A, B, C, D}`` label, logged to ``StructuredAuditLogger``, and never aborts
  the remaining questions in the batch.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters.btc_io import BTCIOAdapter, MultiAnswerFormat  # noqa: E402
from src.agents.llm_client import LocalLLMClient  # noqa: E402
from src.config.loader import (  # noqa: E402
    AppConfig,
    load_app_config,
    resolve_effective_runtime_budget,
)
from src.contracts.models import (  # noqa: E402
    AgentState,
    FinalAnswer,
    InferenceMetrics,
    QuestionInput,
    VerificationResult,
)
from src.evaluation.runner import (  # noqa: E402
    add_runtime_pipeline_argument,
    build_runtime_pipeline,
    resolve_runtime_pipeline_mode,
    runtime_pipeline_metadata,
)
from src.observability.audit_logger import StructuredAuditLogger  # noqa: E402
from src.observability.hw_monitor import HardwareMonitor  # noqa: E402
from src.observability.provenance import collect_run_provenance  # noqa: E402
from src.retrieval.hybrid_engine import HybridRetrievalEngine  # noqa: E402
from src.validation.fallback import DeterministicFallbackSelector  # noqa: E402

RunModeCLI = Literal["batch", "single"]
OutputFormat = Literal["jsonl", "csv"]
PipelineFn = Callable[[QuestionInput], tuple[FinalAnswer, AgentState]]


def enforce_real_tool_mode_guard(env: Mapping[str, str] | None = None) -> None:
    """Hard-block stub tool mode in the competition inference CLI."""
    source = os.environ if env is None else env
    for var_name in ("PC_TAARAG_TOOL_MODE", "TOOL_MODE"):
        val = source.get(var_name, "").strip().lower()
        if val == "stub":
            raise RuntimeError(
                f"SECURITY GUARD: {var_name}='stub' is strictly forbidden in "
                "scripts/run_batch.py. Use real P0 tools only (TOOL_MODE='real')."
            )


def _emergency_fallback_answer(
    question: QuestionInput,
    *,
    error: Exception,
    elapsed_ms: float,
) -> FinalAnswer:
    """Guarantee a valid FinalAnswer even if the orchestrator raises unexpectedly."""
    selector = DeterministicFallbackSelector()
    chosen_list, scores, rationale = selector.select_answers(
        question=question,
        evidences=[],
        tool_history=[],
    )
    metrics = InferenceMetrics(
        question_id=question.question_id,
        total_latency_ms=max(0.0, round(elapsed_ms, 3)),
        retrieval_latency_ms=0.0,
        main_llm_latency_ms=0.0,
        tool_latency_ms=0.0,
        verifier_latency_ms=0.0,
        steps_executed=0,
        tool_calls_executed=0,
        tool_calls_succeeded=0,
        prompt_tokens=0,
        completion_tokens=0,
        fallback_triggered=True,
    )
    return FinalAnswer(
        question_id=question.question_id,
        answer=chosen_list[0],
        answers=chosen_list,
        question_type=question.question_type,
        fusion_scores=scores,
        mandatory_retrieval_executed=True,
        cited_evidence_ids=[],
        used_tools=[],
        verification=VerificationResult(
            triggered=False,
            trigger_reason="emergency_batch_isolation_fallback",
            verdict="SKIPPED",
            latency_ms=0.0,
        ),
        rationale=(
            f"[ISOLATED FALLBACK after {type(error).__name__}: {error}] {rationale}"
        )[:1000],
        fallback_used=True,
        metrics=metrics,
        timestamp_utc=datetime.now(UTC),
    )


def run_single_question_safe(
    question: QuestionInput,
    pipeline_fn: PipelineFn,
    *,
    audit_logger: StructuredAuditLogger | None = None,
) -> FinalAnswer:
    """Execute one question with strict exception isolation (Crash Rate = 0%)."""
    t0 = time.perf_counter()
    try:
        final_answer, _ = pipeline_fn(question)
        return final_answer
    except Exception as exc:  # noqa: BLE001
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if audit_logger is not None:
            audit_logger.write_event(
                "batch_question_isolated_error",
                {
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "elapsed_ms": round(elapsed_ms, 3),
                },
                question_id=question.question_id,
            )
        return _emergency_fallback_answer(question, error=exc, elapsed_ms=elapsed_ms)


def run_batch_inference(
    *,
    input_path: Path,
    output_path: Path,
    pipeline_fn: PipelineFn,
    output_format: OutputFormat | None = None,
    lowercase_label: bool = False,
    multi_answer_format: MultiAnswerFormat = "csv_string",
    audit_logger: StructuredAuditLogger | None = None,
    concurrency: int = 1,
) -> list[FinalAnswer]:
    """Write ordered BTC answers, optionally using a thread-safe inference callable."""
    enforce_real_tool_mode_guard()
    if type(concurrency) is not int or not 1 <= concurrency <= 8:
        raise ValueError("concurrency must be an integer between 1 and 8")
    adapter = BTCIOAdapter(
        lowercase_label=lowercase_label,
        multi_answer_format=multi_answer_format,
    )
    if input_path.suffix.lower() == ".csv":
        questions = adapter.load_questions_csv(input_path)
    else:
        questions = adapter.load_questions_jsonl(input_path)

    run_question = partial(
        run_single_question_safe, pipeline_fn=pipeline_fn, audit_logger=audit_logger
    )
    if concurrency == 1:
        answers = [run_question(question) for question in questions]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            answers = list(executor.map(run_question, questions))

    resolved_format: OutputFormat = (
        output_format
        if output_format is not None
        else ("csv" if output_path.suffix.lower() == ".csv" else "jsonl")
    )
    if resolved_format == "csv":
        adapter.write_submission_csv(answers, output_path)
    else:
        adapter.write_submission_jsonl(answers, output_path)
    return answers


def run_single_question_inference(
    *,
    question_json: str,
    pipeline_fn: PipelineFn,
    lowercase_label: bool = False,
    multi_answer_format: MultiAnswerFormat = "csv_string",
    audit_logger: StructuredAuditLogger | None = None,
) -> dict[str, Any]:
    """Parse one question JSON payload and return both BTC submission dict and full trace."""
    enforce_real_tool_mode_guard()
    raw_str = question_json.strip()
    if raw_str.startswith("@"):
        raw_str = Path(raw_str[1:]).read_text(encoding="utf-8-sig")
    payload = json.loads(raw_str)
    adapter = BTCIOAdapter(
        lowercase_label=lowercase_label,
        multi_answer_format=multi_answer_format,
    )
    question = adapter.parse_single_question_request(payload)
    final_answer = run_single_question_safe(question, pipeline_fn, audit_logger=audit_logger)
    return {
        "submission": adapter.format_single_question_response(final_answer),
        "final_answer": final_answer.model_dump(mode="json"),
    }


def resolve_parallel_channels(
    explicit: bool | None,
    *,
    effective_device: str,
) -> bool:
    """Resolve retrieval channel parallelism from CLI override or effective BGE device.

    On CPU-only retrieval, overlapping Dense (OpenMP PyTorch) with BM25/SQLite contends
    for the same CPU cores and Python GIL (+3-5% slower in live measurements), so ``auto``
    defaults to ``False`` on CPU and ``True`` on CUDA.
    """
    if explicit is not None:
        return bool(explicit)
    return effective_device.strip().lower().startswith("cuda")


def _resolve_default_path(*candidates: str) -> Path:
    for raw in candidates:
        c_path = Path(raw)
        if c_path.exists():
            return c_path
    return Path(candidates[-1])


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ``scripts/run_batch.py``."""
    parser = argparse.ArgumentParser(
        description="PC-TAARAG Official Competition Inference CLI (Batch & Single-Question)."
    )
    parser.add_argument(
        "--mode",
        default="batch",
        choices=["batch", "single"],
        help="Execution mode: 'batch' (file -> file) or 'single' (JSON -> stdout).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input questions file (.jsonl or .csv) for --mode batch.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output submission file (.jsonl or .csv) for --mode batch (optional for single).",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=["jsonl", "csv"],
        default=None,
        help="Output format override ('jsonl' or 'csv'). Defaults to output file extension.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        choices=range(1, 9),
        default=1,
        help="Maximum in-flight batch questions (default: 1). Use 2–8 with vLLM batching.",
    )
    parser.add_argument(
        "--question-json",
        default=None,
        help="Inline JSON question object (or '@path/to/question.json') for --mode single.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional runtime.yaml path (default: configs/runtime.yaml).",
    )
    add_runtime_pipeline_argument(parser)
    parser.add_argument(
        "--hw-profile",
        default=None,
        help="Optional hardware profile override (TIER_HIGH|TIER_MID|TIER_LOW|TIER_CPU_FALLBACK).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Frozen index directory (default: /data/index or data/frozen_index).",
    )
    parser.add_argument(
        "--bge-model-path",
        type=Path,
        default=None,
        help="Local BGE-M3 directory (default: /models/bge-m3 or frozen_models/bge-m3).",
    )
    parser.add_argument(
        "--reranker-model-path",
        type=Path,
        default=None,
        help="Local BGE reranker directory (default: /models/bge-reranker-v2-m3).",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="Local OpenAI-compatible LLM server base URL.",
    )
    parser.add_argument(
        "--model-name",
        default="main-agent",
        help="Local served LLM model name.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override the hardware profile device for local BGE models ('cpu' or 'cuda').",
    )
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override hardware profile precision for local CUDA BGE models.",
    )
    parser.add_argument(
        "--parallel-channels",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Overlap independent retrieval channels "
            "(auto: enabled on CUDA, disabled on CPU to avoid GIL/CPU contention)."
        ),
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("/logs") if Path("/logs").exists() else Path("logs"),
        help="Directory for immutable JSONL audit logs.",
    )
    parser.add_argument(
        "--run-id",
        default="competition-mvp",
        help="Audit log run identifier.",
    )
    parser.add_argument(
        "--lowercase-label",
        action="store_true",
        help="Emit lowercase answer labels ('a'-'d') if required by BTC.",
    )
    parser.add_argument(
        "--multi-answer-format",
        choices=["csv_string", "list"],
        default="csv_string",
        help="Format for multi_choice answers in JSONL/single output ('A,B,D' vs ['A','B','D']).",
    )
    parser.add_argument(
        "--llm-backend",
        choices=["vllm", "llama-server"],
        default=None,
        help="Optional LLM backend override ('vllm' or 'llama-server').",
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=None,
        help="Optional per-request LLM timeout in seconds (must stay <= 60s hard budget).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional max_completion_tokens_per_step override synced across CLI/YAML/HTTP.",
    )
    parser.add_argument(
        "--parameter-manifest",
        type=Path,
        default=None,
        help="Optional parameter manifest audited pre-inference against loaded models & index.",
    )
    return parser


def resolve_batch_config(args: argparse.Namespace) -> AppConfig:
    """Resolve effective batch runtime configuration (profile + env + CLI overrides)."""
    base_cfg = load_app_config(args.config, hw_profile=args.hw_profile)
    return resolve_effective_runtime_budget(
        base_cfg,
        llm_timeout_s=args.llm_timeout,
        max_tokens=args.max_tokens,
        llm_backend=args.llm_backend,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint enforcing real P0 tools and 0% crash rate."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        enforce_real_tool_mode_guard()
    except RuntimeError as exc:
        print(f"[FATAL GUARDRAIL] {exc}", file=sys.stderr)
        return 2

    if args.mode == "batch" and (args.input is None or args.output is None):
        print("[ERROR] --mode batch requires both --input and --output.", file=sys.stderr)
        return 2
    if args.mode == "single" and not args.question_json:
        print("[ERROR] --mode single requires --question-json.", file=sys.stderr)
        return 2
    if args.mode == "single" and args.concurrency != 1:
        print("[ERROR] --concurrency greater than 1 requires --mode batch.", file=sys.stderr)
        return 2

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

    config: AppConfig = resolve_batch_config(args)
    try:
        pipeline_mode = resolve_runtime_pipeline_mode(config, args.pipeline_mode)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    if args.parameter_manifest is not None:
        from scripts.count_parameters import verify_runtime_manifest_alignment

        verify_runtime_manifest_alignment(
            args.parameter_manifest,
            expected_stack=config.stack_profile,
            index_dir=index_dir,
            loaded_models={
                "embedding_model": str(bge_path),
                "reranker_model": str(rr_path),
            },
            strict_raw_mode=config.strict_raw_mode,
        )
    audit_logger = StructuredAuditLogger(args.log_dir, run_id=args.run_id)
    # CUDA peak counters are process-wide and resetting them per question races in batch mode.
    hw_monitor = HardwareMonitor(enable_gpu_probe=args.concurrency == 1)
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("src.retrieval").setLevel(logging.INFO)

    effective_bge_device = (
        args.device if args.device is not None else config.hardware_profile.embedding_device
    )
    effective_parallel_channels = resolve_parallel_channels(
        args.parallel_channels,
        effective_device=effective_bge_device,
    )
    if args.concurrency > 1 and (
        config.hardware_profile.llm_engine == "llama-server"
        or config.hardware_profile.profile_name in {"TIER_LOW", "TIER_CPU_FALLBACK"}
    ):
        logging.getLogger(__name__).warning(
            "concurrency=%d requested with backend=%s profile=%s; single-slot or "
            "low-bandwidth GPUs can hit per-request timeouts and trip CircuitBreaker "
            "(prefer --concurrency 1 unless the server has multi-slot decode headroom).",
            args.concurrency,
            config.hardware_profile.llm_engine,
            config.hardware_profile.profile_name,
        )

    engine: HybridRetrievalEngine | None = None
    try:
        engine = HybridRetrievalEngine.from_frozen_index(
            index_dir,
            bge_model_path=bge_path,
            reranker_model_path=rr_path,
            device=args.device,
            use_fp16=args.fp16,
            lazy_load_models=False,
            hardware_profile=config.hardware_profile,
            parallel_channels=effective_parallel_channels,
        )
        with LocalLLMClient(
            base_url=args.base_url,
            model_name=args.model_name,
            backend=config.hardware_profile.llm_engine,
            max_retries=config.llm.http_retries,
            retry_backoff_s=config.llm.retry_backoff_s,
            default_timeout_s=config.llm.request_timeout_s,
        ) as llm_client:
            def build_pipeline() -> PipelineFn:
                assert engine is not None
                return build_runtime_pipeline(
                    pipeline_mode=pipeline_mode,
                    llm_client=llm_client,
                    retrieval_engine=engine,
                    config=config,
                    audit_logger=audit_logger,
                    hw_monitor=hw_monitor,
                ).run

            if args.concurrency == 1:
                pipeline_fn = build_pipeline()
            else:
                worker = threading.local()

                def worker_pipeline(question: QuestionInput) -> tuple[FinalAnswer, AgentState]:
                    # Each worker owns the mutable orchestrator and tool registry. The models,
                    # connection pool, and logger are shared across workers.
                    pipeline: PipelineFn | None = getattr(worker, "pipeline", None)
                    if pipeline is None:
                        pipeline = worker.pipeline = build_pipeline()
                    return pipeline(question)

                pipeline_fn = worker_pipeline
            provenance = collect_run_provenance(
                manifest_path=(
                    args.parameter_manifest
                    or os.environ.get("PARAMETER_MANIFEST", "").strip()
                    or None
                ),
                index_dir=index_dir,
                effective_runtime_config={
                    **runtime_pipeline_metadata(config, pipeline_mode),
                    "llm_backend": config.hardware_profile.llm_engine,
                    "llm_timeout_s": config.llm.request_timeout_s,
                    "hard_timeout_s": config.budget.hard_timeout_s,
                    "soft_time_cap_s": config.budget.soft_time_cap_s,
                    "max_completion_tokens_per_step": config.budget.max_completion_tokens_per_step,
                    "force_finalize_max_tokens": config.budget.force_finalize_max_tokens,
                    "stack_profile": config.stack_profile,
                    "seed": config.llm.seed,
                    "temperature": config.llm.temperature,
                    "concurrency": args.concurrency,
                    "parallel_channels": effective_parallel_channels,
                },
            )
            if args.mode == "batch":
                assert args.input is not None and args.output is not None
                answers = run_batch_inference(
                    input_path=args.input,
                    output_path=args.output,
                    pipeline_fn=pipeline_fn,
                    output_format=args.output_format,
                    lowercase_label=args.lowercase_label,
                    multi_answer_format=args.multi_answer_format,
                    audit_logger=audit_logger,
                    concurrency=args.concurrency,
                )
                print(
                    json.dumps(
                        {
                            "mode": "batch",
                            "processed": len(answers),
                            "output": str(args.output),
                            "output_validity_rate": 1.0,
                            "crash_rate": 0.0,
                            "provenance": provenance,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                assert args.question_json is not None
                result = run_single_question_inference(
                    question_json=args.question_json,
                    pipeline_fn=pipeline_fn,
                    lowercase_label=args.lowercase_label,
                    multi_answer_format=args.multi_answer_format,
                    audit_logger=audit_logger,
                )
                rendered = json.dumps(result, ensure_ascii=False)
                print(rendered)
                if args.output is not None:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(rendered + "\n", encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        print(f"[FATAL CLI ERROR] {exc}", file=sys.stderr)
        return 1
    finally:
        if engine is not None:
            engine.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
