"""Native Python Explicit Bounded ReAct State Machine (ADR-006, ADR-007, TDD §7.4).

Zero external agent frameworks (no LangGraph/LangChain/CrewAI/AutoGen). Enforces:
- Phase 1 (``MANDATORY_RETRIEVAL``): deterministic Step-0 Hybrid RAG (``CON-003``).
- Phase 2 (``PLAN_ACT`` <-> ``TOOL_EXECUTION``): bounded by ``BudgetController``
  (``max_steps=4``, ``max_tool_calls=3``, ``max_parse_errors=1``, ``soft_time_cap=20s``,
  ``hard_timeout=60s``), Dedup Cache, Allowlist Guard, Context Compression, and
  working-memory evidence merging.
- Phase 3 (``FORCE_FINALIZE``): guided-JSON fallback if loop ends without candidate.
- Phase 4 (``VERIFICATION``): conditional hook (``SKIPPED`` in MVP Stack B; wired in M5).
- Phase 5 (``DECISION_FUSION`` -> ``OUTPUT_VALIDATION`` -> ``COMPLETED``): asserts
  ``mandatory_retrieval_executed is True``, runs ``OutputValidator``, and writes
  structured audit logs with per-phase latency metrics (Crash Rate = 0%).
"""

from __future__ import annotations

import concurrent.futures
import inspect
import logging
import math
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

from pydantic import ValidationError

from src.agents.llm_client import LLMResponse, LocalLLMClient, build_final_decision_schema
from src.agents.mc_binary_decomposition import DecompositionResult, PerOptionBinaryDecomposer
from src.agents.prompt_builder import PromptBuilder
from src.agents.tool_parser import parse_agent_output, parse_terminal_output
from src.config.loader import MAX_HARD_TIMEOUT_SECONDS, AppConfig
from src.contracts.models import (
    AgentState,
    AnswerLabel,
    Evidence,
    FinalAnswer,
    InferenceMetrics,
    QuestionInput,
    QuestionType,
    ToolCall,
    ToolResult,
    VerificationResult,
    canonicalize_answer_labels,
    format_answer_labels,
)
from src.evaluation.baselines import build_rag_messages, extract_rationale_from_json
from src.fusion.answer_consistency import contradicted_labels, manchester_result
from src.fusion.calibration import LogprobCalibrator, should_trigger_verification
from src.fusion.decision_fusion import (
    DecisionFusionEngine,
    ToolOptionAlignmentResult,
    align_answer_with_tool_outputs,
    align_multi_choice_with_tool_outputs,
    build_verified_plan,
    compute_tool_consistency,
)
from src.observability.audit_logger import StructuredAuditLogger
from src.observability.hw_monitor import HardwareMonitor
from src.orchestrator.bitfield_calculation import build_bitfield_plan
from src.orchestrator.budget import BudgetController
from src.orchestrator.bus_utilization import build_bus_utilization_plan
from src.orchestrator.compound_calculation import CompoundPlan, build_compound_plan, compound_intent
from src.orchestrator.context_compressor import (
    MAX_WORKING_MEMORY_EVIDENCES,
    ContextCompressor,
)
from src.orchestrator.fast_path_router import (
    FastPathDecision,
    classify_fast_path,
    has_deterministic_calc_trigger,
    needs_textbook_reference_for_calc,
)
from src.orchestrator.formula_verification import build_formula_check
from src.orchestrator.frame_fragmentation import (
    asks_frame_fragmentation,
    build_frame_fragmentation_plan,
)
from src.orchestrator.optical_link_budget import build_optical_link_budget_plan
from src.orchestrator.option_evidence import review_choices, supplement
from src.orchestrator.parallel_power_calculation import build_parallel_power_plan
from src.orchestrator.propagation_calculation import build_propagation_ratio_plan
from src.orchestrator.serial_calculation import build_serial_time_plan
from src.orchestrator.verified_calculation import VerifiedPlan
from src.retrieval.hybrid_engine import HybridRetrievalEngine
from src.retrieval.reformulator import QueryReformulator
from src.retrieval.sanitizer import sanitize_retrieved_text
from src.tools.executor import ToolExecutor
from src.tools.registry import ToolRegistry
from src.validation.output_validator import (
    ComplianceViolationError,
    OutputValidator,
    _conservative_multi_scores,
    extract_valid_labels,
)

logger = logging.getLogger(__name__)

KNOWLEDGE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "search_knowledge",
        "search_by_option",
        "search_error_code",
        "get_document_context",
    }
)

_INDEPENDENT_P0_TOOLS = frozenset(
    {
        "calculate_subnet",
        "check_same_subnet",
        "validate_ip_address",
        "lookup_protocol",
        "convert_number_base",
        "bitwise_calculator",
        "modbus_decoder",
        "unit_converter",
        "safe_calculator",
    }
)

_LLM_UNAVAILABLE_CODES: frozenset[str] = frozenset(
    {
        "ERR_CIRCUIT_OPEN",
        "ERR_LLM_CONNECTION",
    }
)

# FR-016 / M5-T01: maximum elapsed time allowing a single adaptive reformulation round
DEFAULT_REFORMULATION_MAX_ELAPSED_S = 8.0
# FT-V2 competition uses B30 with the Manchester check, selected separately below.
PHASE_TWO_FEATURES = frozenset({30})
B30Experiment = Literal["off", "manchester", "submit_schema"]


def extract_option_probs_from_llm(
    response: LLMResponse,
    *,
    fallback_choice: AnswerLabel | None,
    valid_labels: Sequence[AnswerLabel],
    temperature: float = 1.0,
) -> dict[AnswerLabel, float]:
    """Extract calibrated option probabilities from token logprobs or conservative fallback."""
    labels_sorted = sorted(valid_labels, key=lambda lbl: lbl.value)
    if not labels_sorted:
        return {}

    calibrator = LogprobCalibrator(temperature=temperature)
    if fallback_choice is not None and fallback_choice in labels_sorted:
        probs, _ = calibrator.calibrate_response(
            response,
            fallback_choice=fallback_choice,
            valid_labels=labels_sorted,
        )
        return {lbl: round(probs[lbl], 6) for lbl in labels_sorted}

    # No fallback choice available: attempt direct token_logprobs extraction, else uniform
    probs, used_lp = calibrator.calibrate_response(
        response,
        fallback_choice=labels_sorted[0],
        valid_labels=labels_sorted,
    )
    if used_lp:
        return {lbl: round(probs[lbl], 6) for lbl in labels_sorted}

    uniform = round(1.0 / len(labels_sorted), 6)
    return {lbl: uniform for lbl in labels_sorted}


def merge_tool_evidences(
    existing: Sequence[Evidence],
    tool_call: ToolCall,
    tool_result: ToolResult,
    *,
    max_evidences: int = MAX_WORKING_MEMORY_EVIDENCES,
) -> list[Evidence]:
    """Merge new sanitized chunks returned by ``TL-001``..``TL-004`` into working memory."""
    if tool_result.status != "ok" or not isinstance(tool_result.data, dict):
        return list(existing)

    merged: dict[str, Evidence] = {ev.chunk_id: ev for ev in existing}
    data = tool_result.data
    next_idx = len(merged) + 1

    def _ingest_chunk(
        *,
        chunk_id: str,
        parent_id: str,
        section_path: str,
        page_range: str,
        score: float,
        text: str,
        channel: str,
        linked_label: AnswerLabel | None = None,
    ) -> None:
        nonlocal next_idx
        clean_text = sanitize_retrieved_text(text, max_chars=5500)
        if not clean_text or not chunk_id:
            return
        clamped = min(1.0, max(0.0, float(score)))
        prev = merged.get(chunk_id)
        if (
            prev is not None
            and prev.rerank_score >= clamped
            and len(prev.content) >= len(clean_text)
        ):
            return
        ev_id = prev.evidence_id if prev is not None else f"EV-T{next_idx:02d}"
        if prev is None:
            next_idx += 1
        linked = list(prev.linked_options) if prev is not None else []
        if linked_label is not None and linked_label not in linked:
            linked.append(linked_label)
        merged[chunk_id] = Evidence(
            evidence_id=ev_id,
            chunk_id=chunk_id,
            parent_id=parent_id or chunk_id.rsplit("::", 1)[0],
            source_title="Knowledge Base",
            section_path=section_path,
            page_range=page_range,
            rerank_score=clamped,
            retrieval_channel=channel,  # type: ignore[arg-type]
            content=clean_text,
            linked_options=linked,
        )

    if tool_call.tool_name in {"search_knowledge", "search_by_option"}:
        channel = "option_search" if tool_call.tool_name == "search_by_option" else "tool_search"
        linked_lbl: AnswerLabel | None = None
        if tool_call.tool_name == "search_by_option":
            raw_lbl = str(data.get("option_label", "")).strip().upper()
            if raw_lbl in {"A", "B", "C", "D"}:
                linked_lbl = AnswerLabel(raw_lbl)
        for item in data.get("chunks", []):
            if not isinstance(item, dict):
                continue
            page = item.get("page_start")
            _ingest_chunk(
                chunk_id=str(item.get("chunk_id", "")),
                parent_id=str(item.get("parent_id", "")),
                section_path=str(item.get("section_path", "")),
                page_range=f"p.{page}" if page is not None else "unknown",
                score=float(item.get("rerank_score", 0.75)),
                text=str(item.get("text", "")),
                channel=channel,
                linked_label=linked_lbl,
            )

    elif tool_call.tool_name == "search_error_code":
        for match_list, base_score in (
            (data.get("exact_matches", []), 0.92),
            (data.get("fuzzy_matches", []), 0.70),
        ):
            for item in match_list:
                if not isinstance(item, dict):
                    continue
                page = item.get("page_start")
                _ingest_chunk(
                    chunk_id=str(item.get("chunk_id", "")),
                    parent_id=str(item.get("parent_id", "")),
                    section_path=str(item.get("section_path", "")),
                    page_range=f"p.{page}" if page is not None else "unknown",
                    score=base_score,
                    text=str(item.get("text", "")),
                    channel="error_code_exact",
                )

    elif tool_call.tool_name == "get_document_context":
        cid = str(tool_call.arguments.get("chunk_id", ""))
        _ingest_chunk(
            chunk_id=cid or str(data.get("parent_id", "ctx")),
            parent_id=str(data.get("parent_id", "")),
            section_path=str(data.get("section_path", "")),
            page_range=str(data.get("pages", "unknown")),
            score=0.90,
            text=str(data.get("expanded_text", "")),
            channel="tool_search",
        )

    ordered = sorted(
        merged.values(),
        key=lambda ev: (-float(ev.rerank_score), ev.evidence_id),
    )
    return ordered[:max_evidences]


def _extract_rationale_from_json(raw_text: str) -> str:
    return extract_rationale_from_json(raw_text)


class AgentOrchestrator:
    """Explicit Native Python Bounded ReAct State Machine (ADR-006 / ADR-007)."""

    def __init__(
        self,
        *,
        config: AppConfig,
        retrieval_engine: HybridRetrievalEngine,
        main_llm: LocalLLMClient,
        tool_registry: ToolRegistry,
        tool_executor: ToolExecutor,
        prompt_builder: PromptBuilder | None = None,
        context_compressor: ContextCompressor | None = None,
        output_validator: OutputValidator | None = None,
        audit_logger: StructuredAuditLogger | None = None,
        hw_monitor: HardwareMonitor | None = None,
        query_reformulator: Any | None = None,
        verifier_agent: Any | None = None,
        decision_fusion: Any | None = None,
        calibrator: LogprobCalibrator | None = None,
        mc_binary_decomposer: PerOptionBinaryDecomposer | None = None,
        always_verify: bool = False,
        clock: Callable[[], float] = time.perf_counter,
        hard_timeout_override_s: float | None = None,
        soft_time_cap_override_s: float | None = None,
        llm_request_timeout_override_s: float | None = None,
    ) -> None:
        self.always_verify = bool(always_verify)
        self.config = config
        self.retrieval_engine = retrieval_engine
        self.main_llm = main_llm
        self.tool_registry = tool_registry
        self.tool_executor = tool_executor
        self.prompt_builder = prompt_builder or PromptBuilder(config.budget)
        self.context_compressor = context_compressor or ContextCompressor(
            max_prompt_tokens=config.budget.max_prompt_tokens,
            prompt_builder=self.prompt_builder,
        )
        self.output_validator = output_validator or OutputValidator()
        self.audit_logger = audit_logger
        self.hw_monitor = hw_monitor
        if query_reformulator is not None:
            self.query_reformulator = query_reformulator
        elif config.retrieval.adaptive_retrieval.enabled:
            self.query_reformulator = QueryReformulator(
                main_llm,
                timeout_s=config.retrieval.adaptive_retrieval.reformulate_timeout_s,
                max_queries=config.retrieval.adaptive_retrieval.max_extra_queries,
                temperature=config.llm.temperature,
                seed=config.llm.seed,
            )
        else:
            self.query_reformulator = None
        self.verifier_agent = verifier_agent
        if decision_fusion is not None:
            self.decision_fusion = decision_fusion
        elif config.verifier.enabled:
            self.decision_fusion = DecisionFusionEngine.from_verifier_config(config.verifier)
        else:
            self.decision_fusion = None
        self.calibrator = calibrator or LogprobCalibrator()
        self.mc_binary_decomposer = mc_binary_decomposer
        self.last_mc_decomposition_result: DecompositionResult | None = None
        self.last_fast_path_decision: FastPathDecision | None = None
        self.last_tool_alignment_result: ToolOptionAlignmentResult | None = None
        self.last_phase2: dict[str, Any] = {}
        self.phase2_features = (
            PHASE_TWO_FEATURES if config.llm.model_id.endswith("-ft-v2")
            and config.fast_path.mode == "auto" and config.tools_policy.adaptive_selection_enabled
            and config.tool_mode == "real" and self.decision_fusion is None else frozenset()
        )
        self.b30_experiment: B30Experiment = (
            "manchester"
            if self.phase2_features
            and config.environment == "competition"
            and config.mc_binary_decomposition.mode == "off"
            else "off"
        )
        self._clock = clock
        self._hard_timeout_override_s = (
            float(hard_timeout_override_s) if hard_timeout_override_s is not None else None
        )
        self._soft_time_cap_override_s = (
            float(soft_time_cap_override_s) if soft_time_cap_override_s is not None else None
        )
        self._llm_request_timeout_override_s = (
            float(llm_request_timeout_override_s)
            if llm_request_timeout_override_s is not None
            else None
        )

    def run_agent_pipeline(self, question: QuestionInput) -> FinalAnswer:
        """Convenience entrypoint returning ``FinalAnswer`` directly (matching TDD §7.4)."""
        final_answer, _ = self.run(question)
        return final_answer

    def _native_tool_group(
        self,
        response: LLMResponse,
        first: ToolCall,
        active_names: Sequence[str],
        state: AgentState,
        budget: BudgetController,
    ) -> list[ToolCall]:
        """Admit a complete independent group or keep the legacy first action."""
        count = len(response.tool_calls)
        if (
            not self.config.tools_policy.execute_native_tool_groups
            or count < 2
            or count > state.max_tool_calls - state.tool_call_count
        ):
            return [first]
        calls = [first]
        for index, raw in enumerate(response.tool_calls[1:], start=1):
            single = {**raw, "id": raw.get("id") or f"call_{state.step_count}_{index}"}
            action = parse_agent_output(
                response.model_copy(update={"tool_calls": [single]}),
                allowlist=self.tool_registry.allowlist,
                step_index=state.step_count,
            )
            if action.kind != "TOOL_CALL" or action.tool_call is None:
                return [first]
            calls.append(action.tool_call)

        hashes = {call.args_hash for call in calls}
        if (
            len(hashes) != count
            or len({call.call_id for call in calls}) != count
            or (self.config.budget.dedup_cache_enabled and hashes & state.seen_call_hashes)
        ):
            return [first]
        total_timeout = 0.0
        for call in calls:
            if call.tool_name not in _INDEPENDENT_P0_TOOLS or call.tool_name not in active_names:
                return [first]
            tool = self.tool_registry.get(call.tool_name)
            if tool is None:
                return [first]
            try:
                tool.input_model.model_validate(call.arguments)
            except ValidationError:
                return [first]
            total_timeout += float(tool.timeout_s)
        # Admission is identical for serial and parallel execution. Leave the
        # legacy path in charge when the group might consume either time cap.
        if budget.elapsed_s() + total_timeout >= budget.soft_time_cap_s:
            return [first]
        if budget.remaining_hard_s() <= total_timeout:
            return [first]
        return calls

    def _execute_independent_tools(
        self, calls: Sequence[ToolCall], budget: BudgetController
    ) -> list[ToolResult]:
        def execute(call: ToolCall) -> ToolResult:
            return self.tool_executor.execute_validated(
                call, remaining_time_s=budget.remaining_hard_s()
            )

        results: list[ToolResult] = []
        if not self.config.tools_policy.parallel_tool_calls:
            for call in calls:
                if budget.is_soft_cap_reached() or budget.is_hard_timeout_reached():
                    break
                results.append(execute(call))
            return results

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(calls))
        try:
            futures = [pool.submit(execute, call) for call in calls]
            for call, future in zip(calls, futures, strict=True):
                try:
                    results.append(future.result(timeout=budget.remaining_hard_s()))
                except TimeoutError:
                    results.append(ToolResult(
                        call_id=call.call_id,
                        tool_name=call.tool_name,
                        status="timeout",
                        error_code="ERR_TOOL_TIMEOUT",
                        error_message="Question time budget exhausted during tool group execution.",
                        latency_ms=0.0,
                    ))
            return results
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _record_tool_observation(
        self, state: AgentState, call: ToolCall, result: ToolResult
    ) -> None:
        state.tool_history.append((call, result))
        if result.status == "blocked" and self.audit_logger is not None:
            self.audit_logger.write_security_event(
                state.question_id,
                result.error_code or "ERR_SECURITY_BLOCKED",
                {
                    "tool_name": call.tool_name,
                    "step": state.step_count,
                    "source": "tool_executor",
                },
            )

    @staticmethod
    def _apply_calculation(
        question: QuestionInput, state: AgentState, labels: Sequence[AnswerLabel], rationale: str,
    ) -> None:
        state.main_candidates = list(labels)
        state.main_candidate = labels[0]
        state.main_option_probs = {
            option.label: 1.0 / len(labels) if option.label in labels else 0.0
            for option in question.options
        }
        state.main_rationale = rationale

    def _verify_react_formula(
        self, question: QuestionInput, state: AgentState, plan: VerifiedPlan,
    ) -> bool:
        """Accept only the complete calculation, including the requested output scale."""
        verified_id = next((
            call.call_id for call, result in reversed(state.tool_history)
            if plan.verifies(call, result)
        ), None)
        if self.audit_logger is not None:
            self.audit_logger.write_event(
                "react_formula_check",
                {
                    "kind": plan.kind, "verified_call_id": verified_id,
                    "status": "verified" if verified_id else "unconfirmed",
                    "answers": [label.value for label in plan.labels] if verified_id else [],
                    "option_checks": {
                        label.value: value for label, value in (plan.checks or {}).items()
                    } if verified_id else {},
                },
                question_id=question.question_id,
            )
        if not verified_id:
            return False
        self._apply_calculation(question, state, plan.labels, plan.rationale)
        state.stop_reason = "VERIFIED_REACT_FORMULA"
        return True

    def _execute_compound(
        self, question: QuestionInput, state: AgentState, budget: BudgetController,
        active: Sequence[str], plan: CompoundPlan,
    ) -> float:
        """Admit the whole plan before using any of the remaining P0 budget."""
        event: dict[str, Any] = {"kind": plan.kind, "status": "not_admitted"}
        self.last_phase2["compound"] = event
        if (
            not state.mandatory_retrieval_executed or not budget.can_call_tool(state)[0]
            or len(plan.proofs) > state.max_tool_calls - state.tool_call_count
            or not plan.proofs or not all(proof.covers(question) for proof in plan.proofs)
        ):
            return 0.0
        calls = []
        hashes = set(state.seen_call_hashes)
        for proof in plan.proofs:
            tool = self.tool_registry.get(proof.tool_name)
            if tool is None or tool.is_stub or tool.name not in active:
                return 0.0
            try:
                tool.input_model.model_validate(proof.arguments)
            except ValidationError:
                return 0.0
            call = self.tool_executor.make_tool_call(tool.name, proof.arguments)
            if call.args_hash in hashes:
                return 0.0
            hashes.add(call.args_hash)
            calls.append(call)
        started = self._clock()
        event["status"] = "incomplete"
        for call, proof in zip(calls, plan.proofs, strict=True):
            if not budget.can_call_tool(state)[0]:
                break
            state.current_phase = "TOOL_EXECUTION"
            state.seen_call_hashes.add(call.args_hash)
            state.tool_call_count += 1
            result = self.tool_executor.execute_validated(
                call, remaining_time_s=budget.remaining_budget(cap=5.0),
            )
            self._record_tool_observation(state, call, result)
            if not proof.verifies(call, result):
                break
        ids = plan.verify(state.tool_history)
        if ids and not budget.is_hard_timeout_reached():
            self._apply_calculation(question, state, plan.labels, plan.rationale)
            state.stop_reason = f"deterministic_{plan.kind}"
            event.update(status="verified", call_ids=ids, option_checks=plan.checks)
        if self.audit_logger is not None:
            self.audit_logger.write_event("compound_proof", event, question_id=question.question_id)
        return (self._clock() - started) * 1000.0

    def _try_deterministic_calculation(
        self, question: QuestionInput, state: AgentState, budget: BudgetController,
        active_tool_names: Sequence[str],
    ) -> float:
        """Resolve an unambiguous calculation via one validated, budgeted P0 call."""
        if (
            self.decision_fusion is not None
            or not self.config.tools_policy.adaptive_selection_enabled
            or not budget.can_call_tool(state)[0]
        ):
            return 0.0

        bitfield = build_bitfield_plan(question)
        optical = build_optical_link_budget_plan(question)
        scalar = None
        propagation = None
        fragmentation = None
        power = None
        structured = None
        selected_labels = optical.eligible_labels if optical is not None else ()
        arguments: dict[str, Any]
        if optical is not None:
            if not selected_labels:
                return 0.0
            tool_name, kind = "safe_calculator", "optical_link_budget"
            arguments = {"expression": optical.expression, "precision": optical.precision}
        elif bitfield is not None:
            if not bitfield.has_unique_match():
                return 0.0
            tool_name, kind = "bitwise_calculator", "bitfield"
            arguments = bitfield.arguments
        elif (structured := build_verified_plan(question)) is not None:
            if structured.tool_name not in active_tool_names:
                return 0.0
            tool_name, kind = structured.tool_name, structured.kind
            arguments = structured.arguments
            selected_labels = structured.labels
        else:
            propagation = build_propagation_ratio_plan(question, state.evidences)
            scalar = propagation or build_serial_time_plan(question)
            kind = "propagation_ratio" if propagation else "serial_time"
            if scalar is None:
                scalar = build_bus_utilization_plan(question)
                kind = "bus_utilization"
            if scalar is None:
                fragmentation = build_frame_fragmentation_plan(question)
                scalar = fragmentation
                kind = "frame_fragmentation"
                if (
                    self.audit_logger is not None
                    and question.question_type == QuestionType.SINGLE_CHOICE
                    and (fragmentation is None or not fragmentation.has_unique_match())
                    and asks_frame_fragmentation(question)
                ):
                    self.audit_logger.write_event(
                        "frame_fragmentation_calculation",
                        {
                            "status": "skipped",
                            "reason": (
                                "unsupported_frame_specification"
                                if fragmentation is None
                                else "no_unique_matching_option"
                            ),
                        },
                        question_id=question.question_id,
                    )
            if scalar is None:
                power = build_parallel_power_plan(question)
                kind = "parallel_power"
            plan = scalar or power
            if plan is None or not plan.has_unique_match():
                return 0.0
            tool_name = "safe_calculator"
            arguments = {"expression": plan.expression, "precision": plan.precision}

        calculator = self.tool_registry.get(tool_name)
        if calculator is None or calculator.is_stub:
            return 0.0
        call = self.tool_executor.make_tool_call(tool_name, arguments)
        if call.args_hash in state.seen_call_hashes or not budget.can_call_tool(state)[0]:
            return 0.0
        state.current_phase = "TOOL_EXECUTION"
        state.tool_call_count += 1
        state.seen_call_hashes.add(call.args_hash)
        started = self._clock()
        result = self.tool_executor.execute_validated(
            call, remaining_time_s=budget.remaining_budget(cap=calculator.timeout_s)
        )
        elapsed = max(result.latency_ms, (self._clock() - started) * 1000.0)
        resolved = None
        if (
            result.status == "ok"
            and result.call_id == call.call_id
            and result.tool_name == call.tool_name
            and not result.truncated
            and isinstance(result.data, dict)
            and not budget.is_hard_timeout_reached()
        ):
            if optical is not None:
                if optical.verify_limit([(call, result)]) is not None:
                    resolved = selected_labels[0], optical.rationale(selected_labels)
            elif bitfield is not None:
                resolved = bitfield.resolve(result.data)
            elif structured is not None:
                if structured.verifies(call, result):
                    resolved = selected_labels[0], structured.rationale
            elif fragmentation is not None:
                resolved = fragmentation.resolve_observation(arguments["expression"], result.data)
            elif power is not None:
                quantity = power.verified_calculation(call, result, power.output_unit)
                if quantity is not None:
                    resolved = power.resolve(quantity)
            elif scalar is not None and type(value := result.data.get("result")) in (int, float):
                resolved = scalar.resolve(value)
        if resolved is not None:
            label, rationale = resolved
            self._apply_calculation(question, state, selected_labels or [label], rationale)
            state.stop_reason = f"deterministic_{kind}"
        elif result.status == "ok":
            # Never let an unverified observation vote again during Phase 5.
            result = ToolResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                status="error",
                error_code="ERR_COMPUTATION_ERROR",
                error_message="Could not validate the calculation against the stated quantities.",
                latency_ms=result.latency_ms,
                truncated=result.truncated,
            )
        self._record_tool_observation(state, call, result)
        if self.audit_logger is not None:
            self.audit_logger.write_event(
                f"{kind}_calculation",
                {
                    "status": "resolved" if resolved is not None else "unconfirmed",
                    "answer": resolved[0].value if resolved is not None else None,
                    "evidence_id": propagation.evidence_id if propagation else None,
                    **(
                        {"arguments": arguments}
                        if "expression" not in arguments
                        else {"expression": arguments["expression"]}
                    ),
                    **(
                        {
                            "answers": (
                                [label.value for label in selected_labels]
                                if resolved is not None else None
                            ),
                            "option_checks": {
                                option.label.value: option.label in selected_labels
                                for option in question.options
                            } if resolved is not None else None,
                            "tool_call_id": call.call_id,
                            "tool_name": tool_name,
                        }
                        if structured is not None
                        else {}
                    ),
                    **(
                        {
                            "frame_count": fragmentation.frame_count,
                            "last_frame_payload_bytes": fragmentation.last_payload,
                            "overhead_bytes_per_frame": fragmentation.overhead,
                            "expected_total_bytes": fragmentation.total_bytes,
                        }
                        if fragmentation is not None
                        else {}
                    ),
                    **(
                        {
                            "resistor_count": power.count,
                            "equivalent_resistance_ohm": str(power.equivalent_resistance),
                            "power_w": str(power.watts),
                            "output_unit": power.output_unit,
                            "tool_call_id": call.call_id,
                        }
                        if power is not None
                        else {}
                    ),
                    **(
                        {
                            "answers": (
                                [label.value for label in selected_labels]
                                if resolved is not None else None
                            ),
                            "budget_db": str(optical.budget_db),
                            "minimum_margin_db": str(optical.minimum_margin_db),
                            "fixed_loss_db": str(optical.fixed_loss_db),
                            "fiber_loss_budget_db": str(optical.fiber_loss_budget_db),
                            "attenuation_db_per_km": str(optical.attenuation_db_per_km),
                            "limit_km": str(optical.max_length_km),
                            "tool_call_id": call.call_id,
                        }
                        if optical is not None
                        else {}
                    ),
                    "tool_status": result.status,
                },
                question_id=question.question_id,
            )
        return elapsed

    def run(self, question: QuestionInput) -> tuple[FinalAnswer, AgentState]:
        """Execute all 5 bounded FSM phases and guarantee a valid ``{A,B,C,D}`` ``FinalAnswer``."""
        self.last_mc_decomposition_result = None
        self.last_fast_path_decision = None
        self.last_tool_alignment_result = None
        features = self.phase2_features
        experiment = self.b30_experiment if features == PHASE_TWO_FEATURES else "off"
        self.last_phase2 = {"features": sorted(features)}
        if experiment != "off":
            self.last_phase2["b30_experiment"] = experiment
        q_time_budget_s = float(question.time_budget_seconds)
        if self._hard_timeout_override_s is not None:
            meta_budget = question.metadata.get("_demo_time_budget_seconds")
            if (
                isinstance(meta_budget, (int, float))
                and not isinstance(meta_budget, bool)
                and math.isfinite(meta_budget)
                and meta_budget > 5.0
            ):
                q_time_budget_s = float(meta_budget)
        max_hard_cap = (
            max(MAX_HARD_TIMEOUT_SECONDS, self._hard_timeout_override_s)
            if self._hard_timeout_override_s is not None
            else MAX_HARD_TIMEOUT_SECONDS
        )
        budget = BudgetController(
            self.config.budget,
            question_time_budget_s=q_time_budget_s,
            clock=self._clock,
            hard_timeout_override_s=self._hard_timeout_override_s,
            soft_time_cap_override_s=self._soft_time_cap_override_s,
            max_hard_timeout_s=max_hard_cap,
        )
        effective_llm_timeout_s = (
            self._llm_request_timeout_override_s
            if self._llm_request_timeout_override_s is not None
            else float(self.config.llm.request_timeout_s)
        )
        force_finalize_timeout_cap_s = (
            min(45.0, effective_llm_timeout_s)
            if self._llm_request_timeout_override_s is not None
            else min(15.0, effective_llm_timeout_s)
        )
        valid_labels = sorted((opt.label for opt in question.options), key=lambda lbl: lbl.value)
        valid_label_set = set(valid_labels)

        state = AgentState(
            question_id=question.question_id,
            current_phase="INIT",
            mandatory_retrieval_executed=False,
            max_steps=self.config.budget.max_steps,
            max_tool_calls=self.config.budget.max_tool_calls,
            time_budget_seconds=min(budget.hard_timeout_s, MAX_HARD_TIMEOUT_SECONDS),
        )

        retrieval_latency_ms = 0.0
        main_llm_latency_ms = 0.0
        tool_latency_ms = 0.0
        verifier_latency_ms = 0.0
        llm_connection_broken = False

        peak_ram_mb: float | None = None
        peak_vram_mb: float | None = None
        tracker_ctx = (
            self.hw_monitor.track_peak_resources()
            if self.hw_monitor is not None
            else None
        )
        tracker = tracker_ctx.__enter__() if tracker_ctx is not None else None

        try:
            verify_tool_init = self.tool_registry.get("verify_answer")
            if verify_tool_init is not None and hasattr(verify_tool_init, "reset_question_context"):
                verify_tool_init.reset_question_context(question.question_id)

            # =================================================================
            # PHASE 1: MANDATORY RETRIEVAL GATE (Step 0 — CON-003 / FR-003)
            # Bounded strictly by hard_timeout_s (ADR-007)
            # =================================================================
            state.current_phase = "MANDATORY_RETRIEVAL"
            t_ret = self._clock()
            step0_timed_out = False
            ret_resp = None
            remaining_step0_s = budget.remaining_hard_s()

            if remaining_step0_s <= 0.0:
                step0_timed_out = True
            else:
                step0_deadline = self._clock() + remaining_step0_s
                retrieve_fn = self.retrieval_engine.mandatory_retrieve
                retrieve_kwargs: dict[str, Any] = {
                    "enable_option_aware": self.config.retrieval.option_aware_enabled,
                }
                try:
                    sig_params = inspect.signature(retrieve_fn).parameters
                    accepts_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                    )
                    if accepts_var_kw or "enable_dense" in sig_params:
                        retrieve_kwargs["enable_dense"] = self.config.retrieval.enable_dense
                    if accepts_var_kw or "enable_sparse" in sig_params:
                        retrieve_kwargs["enable_sparse"] = self.config.retrieval.enable_sparse
                    if accepts_var_kw or "enable_rerank" in sig_params:
                        retrieve_kwargs["enable_rerank"] = self.config.retrieval.enable_rerank
                    if accepts_var_kw or "deadline_monotonic" in sig_params:
                        retrieve_kwargs["deadline_monotonic"] = step0_deadline
                    if accepts_var_kw or "clock" in sig_params:
                        retrieve_kwargs["clock"] = self._clock
                except (TypeError, ValueError):
                    pass

                if self._clock is time.perf_counter:
                    executor = concurrent.futures.ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix="pc-taarag-step0",
                    )
                    future = executor.submit(retrieve_fn, question, **retrieve_kwargs)
                    try:
                        ret_resp = future.result(timeout=max(0.001, remaining_step0_s))
                    except concurrent.futures.TimeoutError:
                        step0_timed_out = True
                        future.cancel()
                        logger.warning(
                            "Step 0 mandatory retrieval exceeded hard timeout (%.2fs) for %s",
                            budget.hard_timeout_s,
                            question.question_id,
                        )
                    finally:
                        executor.shutdown(wait=False, cancel_futures=True)
                else:
                    ret_resp = retrieve_fn(question, **retrieve_kwargs)

            elapsed_step0_ms = max(0.0, (self._clock() - t_ret) * 1000.0)
            if ret_resp is not None:
                retrieval_latency_ms += max(ret_resp.latency_ms, elapsed_step0_ms)
                state.evidences = list(ret_resp.evidences)[:MAX_WORKING_MEMORY_EVIDENCES]
                state.mandatory_retrieval_executed = bool(ret_resp.mandatory_gate_passed)
            else:
                retrieval_latency_ms += elapsed_step0_ms
                state.evidences = []
                # Mandatory gate was actively executed and safely aborted at hard deadline
                state.mandatory_retrieval_executed = True

            if step0_timed_out or budget.is_hard_timeout_reached():
                step0_timed_out = True
                state.stop_reason = "HARD_TIMEOUT_REACHED"
                if self.audit_logger is not None:
                    self.audit_logger.write_event(
                        "step0_retrieval_timeout",
                        {
                            "elapsed_s": round(budget.elapsed_s(), 4),
                            "hard_timeout_s": budget.hard_timeout_s,
                            "partial_evidences": len(state.evidences),
                        },
                        question_id=question.question_id,
                    )

            if not step0_timed_out and (
                not state.evidences or (ret_resp is not None and ret_resp.max_rerank_score < 0.20)
            ):
                if self.audit_logger is not None:
                    self.audit_logger.write_event(
                        "retrieval_low_match",
                        {
                            "evidence_status": (
                                "NO_HIGH_CONFIDENCE_MATCH"
                                if not state.evidences
                                else "LOW_MATCH"
                            ),
                            "max_rerank_score": (
                                ret_resp.max_rerank_score if ret_resp is not None else 0.0
                            ),
                            "evidence_count": len(state.evidences),
                        },
                        question_id=question.question_id,
                    )

            # Select once so that structured calculations and ReAct share the same cap.
            binary = (
                30 in features and question.question_type != QuestionType.TRUE_FALSE
                and compound_intent(question.question_text) == "binary_modbus_decode"
            )
            active_tool_names = self.tool_registry.select_allowed_tool_names(
                question,
                adaptive=self.config.tools_policy.adaptive_selection_enabled,
                max_tools=self.config.tools_policy.max_active_tools,
                prioritize_binary=binary,
            )
            self.last_phase2["active_tools"] = list(active_tool_names)
            composite = None
            if not step0_timed_out and state.mandatory_retrieval_executed:
                if 30 in features:
                    composite = build_compound_plan(question)
                if composite:
                    tool_latency_ms += self._execute_compound(
                        question, state, budget, active_tool_names, composite,
                    )
                else:
                    tool_latency_ms += self._try_deterministic_calculation(
                        question, state, budget, active_tool_names,
                    )
            calculation_completed = state.main_candidate is not None

            # Conditional Adaptive Query Reformulation (FR-016 / M5-T01; off in MVP E05)
            # Keep original Step-0 evidence for strongly signalled calculations.
            adaptive_cfg = self.config.retrieval.adaptive_retrieval
            ref_queries: list[str] = []
            if (
                not step0_timed_out
                and not calculation_completed
                and adaptive_cfg.enabled
                and adaptive_cfg.max_reformulations >= 1
                and self.query_reformulator is not None
                and ret_resp is not None
                and ret_resp.max_rerank_score < self.config.retrieval.weak_evidence_threshold
            ):
                calc_triggers = has_deterministic_calc_trigger(question, compound=30 in features)
                skip_for_calc = bool(calc_triggers) and not needs_textbook_reference_for_calc(
                    question
                )
                elapsed_before_ref = budget.elapsed_s()
                max_elapsed_s = float(
                    getattr(adaptive_cfg, "max_elapsed_s", DEFAULT_REFORMULATION_MAX_ELAPSED_S)
                )
                remaining_before_ref = budget.remaining_hard_s()
                if (
                    skip_for_calc
                    or elapsed_before_ref >= max_elapsed_s
                    or remaining_before_ref < adaptive_cfg.min_remaining_time_s
                ):
                    if self.audit_logger is not None:
                        if skip_for_calc:
                            skip_reason = "skipped_for_deterministic_calc"
                        elif elapsed_before_ref >= max_elapsed_s:
                            skip_reason = "elapsed_exceeded"
                        else:
                            skip_reason = "insufficient_remaining_time"
                        skip_details: dict[str, Any] = {
                            "reason": skip_reason,
                            "elapsed_s": round(elapsed_before_ref, 4),
                            "max_elapsed_s": max_elapsed_s,
                            "remaining_hard_s": round(remaining_before_ref, 4),
                            "max_rerank_score": ret_resp.max_rerank_score,
                        }
                        if skip_for_calc:
                            skip_details["deterministic_calc_triggers"] = calc_triggers
                        self.audit_logger.write_event(
                            "adaptive_query_reformulation_skipped",
                            skip_details,
                            question_id=question.question_id,
                        )
                else:
                    t_ref = self._clock()
                    ref_entities: list[str] = []
                    ref_status = "error"
                    try:
                        ref_timeout = budget.remaining_budget(
                            cap=adaptive_cfg.reformulate_timeout_s
                        )
                        reformulated = self.query_reformulator.reformulate_safe(
                            question,
                            timeout=ref_timeout,
                        )
                        ref_status = str(getattr(reformulated, "status", "ok"))
                        ref_queries = list(getattr(reformulated, "queries", None) or [])[
                            : adaptive_cfg.max_extra_queries
                        ]
                        ref_entities = list(getattr(reformulated, "target_entities", None) or [])
                        state.tokens_used_prompt += int(
                            getattr(reformulated, "prompt_tokens", 0) or 0
                        )
                        state.tokens_used_completion += int(
                            getattr(reformulated, "completion_tokens", 0) or 0
                        )
                        for extra_q in ref_queries:
                            if budget.is_hard_timeout_reached():
                                break
                            extra_resp = self.retrieval_engine.search_knowledge(extra_q, top_k=3)
                            merged_map = {ev.chunk_id: ev for ev in state.evidences}
                            for ev in extra_resp.evidences:
                                prev = merged_map.get(ev.chunk_id)
                                if prev is None or ev.rerank_score > prev.rerank_score:
                                    merged_map[ev.chunk_id] = ev
                            deduped_sorted = sorted(
                                merged_map.values(),
                                key=lambda e: (-float(e.rerank_score), e.chunk_id),
                            )[:MAX_WORKING_MEMORY_EVIDENCES]
                            state.evidences = [
                                ev.model_copy(update={"evidence_id": f"EV-{idx:02d}"})
                                for idx, ev in enumerate(deduped_sorted, start=1)
                            ]
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Adaptive query reformulation failed cleanly: %s", exc)
                    ref_elapsed_ms = max(0.0, (self._clock() - t_ref) * 1000.0)
                    retrieval_latency_ms += ref_elapsed_ms
                    if self.audit_logger is not None:
                        new_max_score = max(
                            (ev.rerank_score for ev in state.evidences), default=0.0
                        )
                        self.audit_logger.write_event(
                            "adaptive_query_reformulation",
                            {
                                "status": ref_status,
                                "initial_max_rerank_score": ret_resp.max_rerank_score,
                                "new_max_rerank_score": round(new_max_score, 4),
                                "elapsed_before_s": round(elapsed_before_ref, 4),
                                "reformulation_latency_ms": round(ref_elapsed_ms, 3),
                                "queries": ref_queries,
                                "target_entities": ref_entities,
                                "evidence_count": len(state.evidences),
                            },
                            question_id=question.question_id,
                        )

            # Optional zero-param Adaptive Fast-Path (E04 clean One-Shot RAG for strong-evidence
            # theory questions vs E06 ReAct+Tools for tool/diagnostic/weak-evidence questions).
            fast_path_completed = calculation_completed
            fp_cfg = self.config.fast_path
            if fp_cfg.mode == "auto" and not step0_timed_out and ret_resp is not None:
                effective_ret_resp = ret_resp
                if state.evidences and hasattr(ret_resp, "model_copy"):
                    upgraded_max = max(float(ev.rerank_score) for ev in state.evidences)
                    prev_max = float(getattr(ret_resp, "max_rerank_score", 0.0) or 0.0)
                    if upgraded_max > prev_max:
                        effective_ret_resp = ret_resp.model_copy(
                            update={
                                "evidences": list(state.evidences),
                                "max_rerank_score": upgraded_max,
                            }
                        )
                fp_dec = classify_fast_path(
                    question,
                    effective_ret_resp,
                    mode="auto",
                    weak_evidence_threshold=fp_cfg.weak_evidence_threshold,
                    enable_tool_triggers=fp_cfg.enable_tool_triggers,
                    compound=30 in features,
                )
                if calculation_completed:
                    fp_dec = fp_dec.model_copy(
                        update={
                            "route": "agentic_e06",
                            "reasons": [state.stop_reason],
                        }
                    )
                self.last_fast_path_decision = fp_dec
                if self.audit_logger is not None:
                    self.audit_logger.write_event(
                        "fast_path_routing",
                        fp_dec.model_dump(mode="json"),
                        question_id=question.question_id,
                    )
                use_e04 = not fast_path_completed and fp_dec.route == "fast_path_e04"
                if use_e04 and 28 in features and state.mandatory_retrieval_executed:
                    started = self._clock()
                    supplement(
                        question, state, self.retrieval_engine, budget, self.config,
                        len(ref_queries), self.last_phase2,
                    )
                    retrieval_latency_ms += (self._clock() - started) * 1000.0
                    if budget.is_hard_timeout_reached():
                        state.stop_reason = "HARD_TIMEOUT_REACHED"
                        step0_timed_out = True
                if use_e04 and not step0_timed_out:
                    state.current_phase = "PLAN_ACT"
                    fp_messages = build_rag_messages(question, state.evidences)
                    t_fp = self._clock()
                    fp_resp = self.main_llm.force_finalize(
                        fp_messages,
                        json_schema=build_final_decision_schema(question),
                        max_tokens=self.config.budget.force_finalize_max_tokens,
                        temperature=self.config.llm.temperature,
                        seed=self.config.llm.seed,
                        logprobs=(
                            self.config.llm.enable_logprobs
                            and (
                                question.question_type != QuestionType.MULTI_CHOICE
                                or self.config.verifier.enabled
                                or "enable_logprobs" in self.config.llm.model_fields_set
                            )
                        ),
                        timeout=budget.remaining_budget(cap=effective_llm_timeout_s),
                    )
                    main_llm_latency_ms += max(
                        fp_resp.latency_ms, (self._clock() - t_fp) * 1000.0
                    )
                    state.step_count += 1
                    state.tokens_used_prompt += fp_resp.prompt_tokens
                    state.tokens_used_completion += fp_resp.completion_tokens
                    if fp_resp.status == "ok" and fp_resp.content:
                        fp_labels = extract_valid_labels(
                            fp_resp.content,
                            question_type=question.question_type,
                            valid_labels=valid_label_set,
                        )
                        if fp_labels:
                            state.main_candidates = canonicalize_answer_labels(fp_labels)
                            state.main_candidate = state.main_candidates[0]
                            state.main_rationale = _extract_rationale_from_json(fp_resp.content)
                            if question.question_type == QuestionType.MULTI_CHOICE:
                                state.main_option_probs = _conservative_multi_scores(
                                    state.main_candidates, valid_labels
                                )
                            else:
                                state.main_option_probs = extract_option_probs_from_llm(
                                    fp_resp,
                                    fallback_choice=state.main_candidate,
                                    valid_labels=valid_labels,
                                    temperature=self.calibrator.temperature,
                                )
                            state.stop_reason = "fast_path_e04_rag_answer"
                            fast_path_completed = True
                    elif fp_resp.error_code in _LLM_UNAVAILABLE_CODES:
                        llm_connection_broken = True
                        state.stop_reason = fp_resp.error_code or "ERR_LLM_CONNECTION"
                        fast_path_completed = True

            # =================================================================
            # PHASE 2: BOUNDED REACT AGENT LOOP (PLAN_ACT <-> TOOL_EXECUTION)
            # =================================================================
            if not fast_path_completed:
                state.current_phase = "PLAN_ACT"
            active_schemas = self.tool_registry.export_openai_schemas(active_tool_names)

            formula = None
            if (
                not fast_path_completed and not step0_timed_out
                and self.decision_fusion is None
                and self.config.tools_policy.adaptive_selection_enabled
                and state.mandatory_retrieval_executed and not budget.is_hard_timeout_reached()
            ):
                formula = build_verified_plan(question) or build_formula_check(question)
                if formula:
                    tool = self.tool_registry.get(formula.tool_name)
                    if tool is None or tool.is_stub or formula.tool_name not in active_tool_names:
                        formula = None
            checked_calls = state.tool_call_count
            while not step0_timed_out and not fast_path_completed:
                if (
                    formula and state.tool_call_count > checked_calls
                    and not budget.is_hard_timeout_reached()
                ):
                    checked_calls = state.tool_call_count
                    if self._verify_react_formula(question, state, formula):
                        calculation_completed = True
                        break
                can_step, stop_reason = budget.can_take_step(state)
                if not can_step:
                    state.stop_reason = stop_reason
                    break
                if (
                    31 in features and state.tool_history and budget.can_force_finalize()
                    and (
                        state.tool_call_count >= state.max_tool_calls
                        or (state.step_count + 1 == state.max_steps and
                            state.tool_history[-1][1].status == "duplicate_skipped")
                    )
                ):
                    # All remaining work is answer selection. Use the existing constrained
                    # finalizer once instead of asking for another free-form tool action.
                    state.stop_reason = "CONSTRAINED_LAST_STEP"
                    break

                state.step_count += 1
                terminal_turn = (
                    state.step_count == state.max_steps
                    or state.tool_call_count >= state.max_tool_calls
                )
                terminal_schema = None
                runtime_notice: str | None = None
                if terminal_turn and experiment == "submit_schema":
                    terminal_schema = build_final_decision_schema(question)
                    terminal_schema["properties"]["rationale"]["minLength"] = 3
                    label_key = terminal_schema["required"][1]
                    runtime_notice = (
                        "[RUNTIME NOTICE] Đây là lượt kết luận. Đối chiếu từng đại lượng "
                        "và đơn vị với bằng chứng, kể cả khi công cụ chỉ cho kết quả trung gian. "
                        f'Chỉ xuất JSON gồm "rationale" và "{label_key}".'
                    )
                    turns = self.last_phase2.setdefault("terminal_schema_turns", [])
                    turns.append(state.step_count)
                elif terminal_turn:
                    runtime_notice = (
                        "[RUNTIME NOTICE] Đây là bước cuối hoặc đã hết hạn mức gọi công cụ. "
                        "KHÔNG gọi thêm công cụ nghiệp vụ; hãy gọi ngay `submit_answer`."
                    )
                elif formula and formula.tool_name == "safe_calculator":
                    runtime_notice = (
                        "Kiểm tra đại lượng cuối và đơn vị. Xác minh bằng safe_calculator "
                        f"với precision={formula.arguments['precision']}, "
                        f"expression={formula.arguments['expression']}."
                    )

                messages, _, _ = self.context_compressor.compress_for_main_messages(
                    question=question,
                    evidences=state.evidences,
                    tool_history=state.tool_history,
                    active_tool_names=active_tool_names,
                    runtime_notice=runtime_notice,
                    max_prompt_tokens=self.config.budget.max_prompt_tokens,
                    tools_schemas=active_schemas,
                )

                t_llm = self._clock()
                llm_resp = self.main_llm.generate_safe(
                    messages=messages,
                    tools=None if terminal_schema is not None else active_schemas,
                    guided_json=terminal_schema,
                    max_tokens=self.config.budget.max_completion_tokens_per_step,
                    temperature=self.config.llm.temperature,
                    seed=self.config.llm.seed,
                    logprobs=self.config.llm.enable_logprobs,
                    timeout=budget.remaining_budget(cap=effective_llm_timeout_s),
                )
                main_llm_latency_ms += max(
                    llm_resp.latency_ms,
                    (self._clock() - t_llm) * 1000.0,
                )
                state.tokens_used_prompt += llm_resp.prompt_tokens
                state.tokens_used_completion += llm_resp.completion_tokens

                if llm_resp.status != "ok":
                    state.stop_reason = f"MAIN_LLM_ERROR:{llm_resp.error_code or llm_resp.status}"
                    if (
                        llm_resp.status == "circuit_open"
                        or llm_resp.error_code in _LLM_UNAVAILABLE_CODES
                    ):
                        llm_connection_broken = True
                    break

                if terminal_schema is not None:
                    if budget.is_hard_timeout_reached():
                        state.stop_reason = "HARD_TIMEOUT_REACHED"
                        break
                    action = parse_terminal_output(
                        llm_resp,
                        question_type=question.question_type,
                        valid_labels=valid_label_set,
                        max_rationale_chars=terminal_schema["properties"]["rationale"]["maxLength"],
                    )
                else:
                    action = parse_agent_output(
                        llm_resp,
                        allowlist=(
                            frozenset(active_tool_names) if 30 in features
                            else self.tool_registry.allowlist
                        ),
                        step_index=state.step_count,
                        question_type=question.question_type,
                    )

                # Branch A: Valid Final Submission (TL-021 submit_answer or Tier-3 direct JSON)
                if action.kind == "FINAL_SUBMISSION":
                    accepted_answers: list[AnswerLabel] | None = None
                    reject_reason = "Submitted option is not valid for this question."
                    is_multi = question.question_type == QuestionType.MULTI_CHOICE
                    if action.tool_name == "submit_answer" and action.tool_call is not None:
                        submit_res = self.tool_executor.execute_validated(
                            action.tool_call,
                            remaining_time_s=budget.remaining_budget(cap=1.0),
                        )
                        if (
                            submit_res.status == "ok"
                            and isinstance(submit_res.data, dict)
                            and submit_res.data.get("accepted") is True
                        ):
                            raw_list = submit_res.data.get("normalized_answers")
                            if not raw_list and submit_res.data.get("normalized_answer"):
                                raw_list = [submit_res.data["normalized_answer"]]
                            cand_labels: list[AnswerLabel] = []
                            valid_all = bool(raw_list)
                            for item in raw_list or []:
                                up = str(item).strip().upper()
                                if up in {lbl.value for lbl in valid_label_set}:
                                    cand_labels.append(AnswerLabel(up))
                                else:
                                    valid_all = False
                                    break
                            cand_labels = canonicalize_answer_labels(cand_labels)
                            if valid_all and cand_labels:
                                if not is_multi and len(cand_labels) > 1:
                                    reject_reason = (
                                        "Câu hỏi này chỉ chọn DUY NHẤT 01 đáp án; "
                                        "không được nộp nhiều đáp án."
                                    )
                                else:
                                    accepted_answers = cand_labels
                        if accepted_answers is None:
                            state.parse_error_count += 1
                            err_obs = (
                                submit_res
                                if submit_res.status != "ok"
                                else ToolResult(
                                    call_id=action.tool_call.call_id,
                                    tool_name="submit_answer",
                                    status="error",
                                    error_code="ERR_INVALID_ARGS",
                                    error_message=reject_reason,
                                    latency_ms=submit_res.latency_ms,
                                )
                            )
                            state.tool_history.append((action.tool_call, err_obs))
                            if not budget.can_retry_parse_error(state):
                                state.stop_reason = "MAX_PARSE_ERRORS_EXCEEDED"
                                break
                            continue
                    else:
                        cand_list = (
                            list(action.answers)
                            if action.answers
                            else ([action.answer] if action.answer is not None else [])
                        )
                        cand_list = canonicalize_answer_labels(cand_list)
                        if (
                            cand_list
                            and all(lbl in valid_label_set for lbl in cand_list)
                            and (is_multi or len(cand_list) == 1)
                        ):
                            accepted_answers = cand_list

                    if accepted_answers:
                        state.main_candidates = accepted_answers
                        state.main_candidate = accepted_answers[0]
                        state.main_rationale = action.rationale
                        if is_multi and len(accepted_answers) > 1:
                            state.main_option_probs = _conservative_multi_scores(
                                accepted_answers,
                                valid_labels,
                            )
                        else:
                            state.main_option_probs = extract_option_probs_from_llm(
                                llm_resp,
                                fallback_choice=accepted_answers[0],
                                valid_labels=valid_labels,
                                temperature=self.calibrator.temperature,
                            )
                        state.stop_reason = "SUBMITTED_BY_AGENT"
                        break

                # Branch B: Malformed Output, Out-of-Domain Submission, or Blocked Tool Call
                if (
                    action.kind in ("MALFORMED_OUTPUT", "BLOCKED_TOOL")
                    or action.tool_call is None
                ):
                    state.parse_error_count += 1
                    placeholder_call = action.to_placeholder_call(state.step_count)
                    is_blocked = action.kind == "BLOCKED_TOOL"
                    obs = ToolResult(
                        call_id=placeholder_call.call_id,
                        tool_name=action.tool_name or placeholder_call.tool_name,
                        status="blocked" if is_blocked else "error",
                        error_code=action.error_code or "ERR_MALFORMED_OUTPUT",
                        error_message=(
                            action.error_message
                            or "Submitted option is not valid for this question."
                        ),
                        latency_ms=0.0,
                    )
                    state.tool_history.append((placeholder_call, obs))
                    if is_blocked and self.audit_logger is not None:
                        self.audit_logger.write_security_event(
                            question.question_id,
                            "ERR_SECURITY_BLOCKED",
                            {
                                "tool_name": action.tool_name,
                                "step": state.step_count,
                                "tier_used": action.tier_used,
                            },
                        )
                    if not budget.can_retry_parse_error(state):
                        state.stop_reason = "MAX_PARSE_ERRORS_EXCEEDED"
                        break
                    continue

                # Branch C: Valid Allowlisted Tool Call
                can_tool, tool_stop_reason = budget.can_call_tool(state)
                if not can_tool:
                    state.stop_reason = tool_stop_reason
                    break

                assert action.tool_call is not None
                tool_call = action.tool_call

                # Deterministic Dedup Cache (TC-INT-005)
                if (
                    self.config.budget.dedup_cache_enabled
                    and tool_call.args_hash in state.seen_call_hashes
                ):
                    dup_res = ToolResult(
                        call_id=tool_call.call_id,
                        tool_name=tool_call.tool_name,
                        status="duplicate_skipped",
                        error_code="ERR_DUPLICATE_CALL",
                        error_message=(
                            "Công cụ với đối số này đã được gọi trước đó. "
                            "Hãy dùng kết quả đã có hoặc gọi submit_answer để kết luận."
                        ),
                        latency_ms=0.0,
                    )
                    state.tool_history.append((tool_call, dup_res))
                    continue

                state.current_phase = "TOOL_EXECUTION"
                calls = self._native_tool_group(
                    llm_resp, tool_call, active_tool_names, state, budget
                )
                if len(calls) > 1:
                    t_group = self._clock()
                    results = self._execute_independent_tools(calls, budget)
                    tool_latency_ms += max(0.0, (self._clock() - t_group) * 1000.0)
                    for call, result in zip(calls, results, strict=False):
                        state.seen_call_hashes.add(call.args_hash)
                        state.tool_call_count += 1
                        self._record_tool_observation(state, call, result)
                    state.current_phase = "PLAN_ACT"
                    continue
                state.seen_call_hashes.add(tool_call.args_hash)
                state.tool_call_count += 1

                tool_obj = self.tool_registry.get(tool_call.tool_name)
                if (
                    tool_call.tool_name == "verify_answer"
                    and tool_obj is not None
                    and hasattr(tool_obj, "bind_question_context")
                ):
                    tool_obj.bind_question_context(
                        question=question,
                        evidences=state.evidences,
                        tool_history=state.tool_history,
                        remaining_time_s=budget.remaining_hard_s(),
                    )
                tool_timeout_cap = (
                    max(5.0, float(tool_obj.timeout_s)) if tool_obj is not None else 5.0
                )

                t_tool = self._clock()
                tool_result = self.tool_executor.execute_validated(
                    tool_call,
                    remaining_time_s=budget.remaining_budget(cap=tool_timeout_cap),
                )
                tool_latency_ms += max(
                    tool_result.latency_ms,
                    (self._clock() - t_tool) * 1000.0,
                )
                self._record_tool_observation(state, tool_call, tool_result)

                if tool_call.tool_name in KNOWLEDGE_TOOL_NAMES:
                    state.evidences = merge_tool_evidences(
                        state.evidences,
                        tool_call,
                        tool_result,
                    )
                state.current_phase = "PLAN_ACT"

            # =================================================================
            # PHASE 3: FORCE FINALIZE (if loop ended without main_candidate)
            # =================================================================
            if (
                not step0_timed_out
                and state.main_candidate is None
                and not llm_connection_broken
                and budget.can_force_finalize(min_margin_s=4.0)
            ):
                ff_messages, _, _ = self.context_compressor.compress_for_force_finalize(
                    question=question,
                    evidences=state.evidences,
                    tool_history=state.tool_history,
                    max_prompt_tokens=self.config.budget.max_prompt_tokens,
                )
                t_ff = self._clock()
                ff_resp = self.main_llm.force_finalize(
                    ff_messages,
                    json_schema=build_final_decision_schema(question),
                    max_tokens=self.config.budget.force_finalize_max_tokens,
                    temperature=self.config.llm.temperature,
                    seed=self.config.llm.seed,
                    logprobs=self.config.llm.enable_logprobs,
                    timeout=budget.remaining_budget(cap=force_finalize_timeout_cap_s),
                )
                main_llm_latency_ms += max(
                    ff_resp.latency_ms,
                    (self._clock() - t_ff) * 1000.0,
                )
                state.tokens_used_prompt += ff_resp.prompt_tokens
                state.tokens_used_completion += ff_resp.completion_tokens

                if ff_resp.status == "ok":
                    ff_labels = extract_valid_labels(
                        ff_resp.content,
                        question_type=question.question_type,
                        valid_labels=valid_label_set,
                    )
                    if ff_labels:
                        state.main_candidates = ff_labels
                        state.main_candidate = ff_labels[0]
                        state.main_rationale = (
                            _extract_rationale_from_json(ff_resp.content)
                            or f"Force-finalized answer {format_answer_labels(ff_labels)}."
                        )
                        if (
                            question.question_type == QuestionType.MULTI_CHOICE
                            and len(ff_labels) > 1
                        ):
                            state.main_option_probs = _conservative_multi_scores(
                                ff_labels,
                                valid_labels,
                            )
                        else:
                            state.main_option_probs = extract_option_probs_from_llm(
                                ff_resp,
                                fallback_choice=ff_labels[0],
                                valid_labels=valid_labels,
                                temperature=self.calibrator.temperature,
                            )

            # =================================================================
            # PHASE 4: OPTIONAL VERIFICATION (Disabled in MVP Stack B; M5-T03)
            # =================================================================
            state.current_phase = "VERIFICATION"
            ver_result = VerificationResult(
                triggered=False,
                trigger_reason="verifier_disabled_in_config",
                verdict="SKIPPED",
                latency_ms=0.0,
            )

            # Reuse TL-020 verify_answer result if already executed inside Phase 2 (max 1/question)
            reused_tl020: VerificationResult | None = None
            for call, res in reversed(state.tool_history):
                if (
                    call.tool_name == "verify_answer"
                    and res.status == "ok"
                    and isinstance(res.data, dict)
                ):
                    try:
                        reused_tl020 = VerificationResult.model_validate(res.data)
                        break
                    except Exception:  # noqa: BLE001
                        reused_tl020 = None

            if reused_tl020 is not None:
                ver_result = reused_tl020
                verifier_latency_ms = reused_tl020.latency_ms
            elif (
                self.config.verifier.enabled
                and self.verifier_agent is not None
                and state.main_candidate is not None
            ):
                tool_scores_hint = compute_tool_consistency(question, state.tool_history)
                tool_contradiction = False
                if tool_scores_hint:
                    best_tool_lbl = max(
                        tool_scores_hint.keys(),
                        key=lambda lbl: (tool_scores_hint[lbl], -ord(lbl.value)),
                    )
                    if (
                        tool_scores_hint[best_tool_lbl] >= 0.99
                        and best_tool_lbl != state.main_candidate
                    ):
                        tool_contradiction = True

                if self.always_verify:
                    # E07 (Always Verify): bypass selective rules but keep the hard time guard.
                    enough_time = (
                        budget.remaining_hard_s() >= self.config.verifier.min_remaining_time_s
                    )
                    should_trig = enough_time
                    trig_reason = "always_verify" if enough_time else "insufficient_time_budget"
                else:
                    should_trig, trig_reason = should_trigger_verification(
                        question,
                        state,
                        self.config.verifier,
                        remaining_time_s=budget.remaining_hard_s(),
                        tool_contradiction=tool_contradiction,
                    )
                if not should_trig:
                    ver_result = VerificationResult(
                        triggered=False,
                        trigger_reason=trig_reason,
                        verdict="SKIPPED",
                        latency_ms=0.0,
                    )
                else:
                    t_ver = self._clock()
                    ver_timeout = min(
                        self.config.verifier.timeout_s,
                        budget.remaining_budget(cap=self.config.verifier.timeout_s),
                    )
                    verify_fn = self.verifier_agent.verify_safe
                    verify_kwargs: dict[str, Any] = {
                        "question": question,
                        "evidences": state.evidences,
                        "tool_history": state.tool_history,
                        "main_candidate": state.main_candidate,
                        "timeout": ver_timeout,
                    }
                    try:
                        ver_sig = inspect.signature(verify_fn).parameters
                        ver_accepts_kw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in ver_sig.values()
                        )
                        if ver_accepts_kw or "main_candidates" in ver_sig:
                            verify_kwargs["main_candidates"] = state.main_candidates
                        if ver_accepts_kw or "trigger_reason" in ver_sig:
                            verify_kwargs["trigger_reason"] = trig_reason
                    except (TypeError, ValueError):
                        pass

                    try:
                        ver_result = verify_fn(**verify_kwargs)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Optional verifier failed safely: %s", exc)
                        ver_result = VerificationResult(
                            triggered=True,
                            trigger_reason=trig_reason,
                            verdict="ERROR",
                            audit_note=f"{type(exc).__name__}: {exc}",
                            latency_ms=round((self._clock() - t_ver) * 1000.0, 3),
                        )
                    verifier_latency_ms = max(
                        ver_result.latency_ms,
                        (self._clock() - t_ver) * 1000.0,
                    )

            # =================================================================
            # PHASE 5: DECISION FUSION & STRICT OUTPUT VALIDATION (100% A/B/C/D)
            # =================================================================
            state.current_phase = "DECISION_FUSION"
            fusion_scores: dict[AnswerLabel, float] | None = None
            fused_answers: list[AnswerLabel] | None = None
            is_multi_choice = question.question_type == QuestionType.MULTI_CHOICE
            self.last_phase2["before_alignment"] = list(state.main_candidates)
            authoritative_mc_alignment = calculation_completed and is_multi_choice
            if self.decision_fusion is not None and state.main_candidate is not None:
                try:
                    if is_multi_choice and hasattr(self.decision_fusion, "fuse_answer_set"):
                        fused_answers, fusion_scores = self.decision_fusion.fuse_answer_set(
                            question=question,
                            main_candidates=state.main_candidates or [state.main_candidate],
                            main_probs=state.main_option_probs,
                            ver_result=ver_result,
                            evidences=state.evidences,
                            tool_history=state.tool_history,
                        )
                    else:
                        fusion_scores = self.decision_fusion.compute_scores(
                            question=question,
                            main_probs=state.main_option_probs,
                            ver_result=ver_result,
                            evidences=state.evidences,
                            tool_history=state.tool_history,
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Decision fusion failed safely; falling back: %s", exc)
                    fusion_scores = None
                    fused_answers = None
            elif (
                not calculation_completed
                and state.main_candidate is not None
                and state.tool_history
                and (is_multi_choice or question.question_type == QuestionType.SINGLE_CHOICE)
            ):
                if is_multi_choice:
                    align_res = align_multi_choice_with_tool_outputs(
                        question=question,
                        candidate_labels=state.main_candidates or [state.main_candidate],
                        tool_history=state.tool_history,
                        verify_components=31 in features or composite is not None,
                    )
                    authoritative_mc_alignment = (
                        align_res.matched_tool in {
                            "unit_converter", "calculate_subnet", "check_same_subnet",
                        }
                        or (
                            align_res.matched_tool in {
                                "safe_calculator", "bitwise_calculator", "convert_number_base",
                            }
                            and align_res.verified_call_id is not None
                        )
                    ) and (align_res.applied or align_res.reason == "already_aligned")
                else:
                    align_res = align_answer_with_tool_outputs(
                        question=question,
                        candidate_label=state.main_candidate,
                        tool_history=state.tool_history,
                        rationale=state.main_rationale,
                        verify_components=31 in features or composite is not None,
                    )
                if formula and align_res.applied and align_res.verified_call_id is None:
                    # A literal can agree with an intermediate value even when its
                    # units or operation are wrong. Keep the agent's candidate.
                    prior = tuple(state.main_candidates or [state.main_candidate])
                    align_res = ToolOptionAlignmentResult(
                        False, prior[0], prior[0], original_labels=prior, aligned_labels=prior,
                        reason="unverified_react_formula",
                    )
                    authoritative_mc_alignment = False
                self.last_tool_alignment_result = align_res
                if (
                    align_res.applied
                    and align_res.aligned_label is not None
                    and (not is_multi_choice or align_res.aligned_labels)
                ):
                    if is_multi_choice:
                        state.main_candidates = list(align_res.aligned_labels)
                        state.main_candidate = state.main_candidates[0]
                        aligned_prob = 1.0 / len(state.main_candidates)
                        state.main_option_probs = {
                            lbl: aligned_prob if lbl in state.main_candidates else 0.0
                            for lbl in valid_labels
                        }
                        note = (
                            f"[Đối chiếu công cụ {align_res.matched_tool}: "
                            f"{align_res.matched_target}.]"
                        )
                    else:
                        state.main_candidate = align_res.aligned_label
                        state.main_candidates = [align_res.aligned_label]
                        if len(valid_labels) > 1:
                            other_prob = round(0.10 / (len(valid_labels) - 1), 6)
                            state.main_option_probs = {
                                lbl: (0.90 if lbl == align_res.aligned_label else other_prob)
                                for lbl in valid_labels
                            }
                        else:
                            state.main_option_probs = {lbl: 1.0 for lbl in valid_labels}
                        note = (
                            f"[Đối chiếu công cụ {align_res.matched_tool}: "
                            f"kết quả {align_res.matched_target} khớp phương án "
                            f"{align_res.aligned_label.value}.]"
                        )
                        if align_res.reason == "authoritative_bus_utilization_alignment":
                            # Do not retain a rejected partial share as the explanation.
                            bus = build_bus_utilization_plan(question)
                            if bus is not None:
                                state.main_rationale = bus.rationale(align_res.aligned_label)
                                note = ""
                    state.main_rationale = (
                        f"{state.main_rationale.strip()} {note}".strip()
                        if state.main_rationale
                        else note
                    )
                if align_res.verified_rationale is not None:
                    state.main_rationale = align_res.verified_rationale
                if self.audit_logger is not None:
                    alignment_payload: dict[str, Any] = {
                        "applied": align_res.applied,
                        "original_label": (
                            align_res.original_label.value
                            if align_res.original_label is not None
                            else None
                        ),
                        "aligned_label": (
                            align_res.aligned_label.value
                            if align_res.aligned_label is not None
                            else None
                        ),
                        "matched_tool": align_res.matched_tool,
                        "matched_target": align_res.matched_target,
                        "corroborated_by_rationale": align_res.corroborated_by_rationale,
                        "reason": align_res.reason,
                    }
                    if align_res.verified_rationale is not None:
                        alignment_payload["rationale_verified"] = True
                    if align_res.verified_call_id is not None:
                        alignment_payload["verified_call_id"] = align_res.verified_call_id
                    if align_res.source_call_id is not None:
                        alignment_payload["source_call_id"] = align_res.source_call_id
                    if is_multi_choice:
                        alignment_payload.update(
                            original_labels=[lbl.value for lbl in align_res.original_labels],
                            aligned_labels=[lbl.value for lbl in align_res.aligned_labels],
                        )
                    self.audit_logger.write_event(
                        event_type="tool_option_alignment",
                        question_id=question.question_id,
                        payload=alignment_payload,
                    )

            # Optional toggleable Per-Option Binary Decomposition for multi_choice.
            # Runs strictly after valid baseline candidates exist and BEFORE OUTPUT_VALIDATION;
            # bypasses fuse_answer_set() and validates the final set through OutputValidator.
            mc_cfg = self.config.mc_binary_decomposition
            if (
                features and state.main_candidate is not None and not calculation_completed
                and not authoritative_mc_alignment and state.mandatory_retrieval_executed
                and not budget.is_hard_timeout_reached() and self.decision_fusion is None
            ):
                current = state.main_candidates or [state.main_candidate]
                self.last_phase2["after_alignment"] = list(current)
                if 31 in features:
                    conflicts = contradicted_labels(current, state.main_rationale)
                    if conflicts:
                        self.last_phase2["rationale_conflicts"] = conflicts
                if 31 in features or experiment == "manchester":
                    bits = manchester_result(question)
                    if bits is not None:
                        label, rationale = bits
                        self._apply_calculation(question, state, [label], rationale)
                        self.last_phase2["edge_mapping"] = label
                if is_multi_choice and 27 in features and mc_cfg.mode == "off":
                    review: dict[str, Any] = {}
                    started = self._clock()
                    refined = review_choices(
                        question, state, self.main_llm, budget, self.config, review,
                    )
                    main_llm_latency_ms += (self._clock() - started) * 1000.0
                    self.last_phase2["review"] = review
                    if refined and refined != current:
                        changes = [
                            f"{k} ({vote['evidence_id']}) {vote['quote']}"
                            for k, vote in review["verdicts"].items()
                            if k in set(current) ^ set(refined)
                        ]
                        state.main_candidate = refined[0]
                        state.main_candidates = refined
                        state.main_option_probs = _conservative_multi_scores(refined, valid_labels)
                        state.main_rationale = (
                            f"Chọn {format_answer_labels(refined)}. " + ". ".join(changes)
                        )
                if self.audit_logger is not None:
                    self.audit_logger.write_event(
                        "phase2_checks", self.last_phase2, question_id=question.question_id,
                    )
            if mc_cfg.mode != "off" and is_multi_choice:
                baseline_mc_raw = (
                    fused_answers
                    if fused_answers
                    else (
                        state.main_candidates
                        if state.main_candidates
                        else ([state.main_candidate] if state.main_candidate is not None else [])
                    )
                )
                baseline_mc = canonicalize_answer_labels(
                    [lbl for lbl in baseline_mc_raw if lbl in valid_label_set]
                )
                if authoritative_mc_alignment:
                    skip_reason = "authoritative_mc_tool_alignment"
                    decomp_res = DecompositionResult(
                        question_id=question.question_id,
                        mode=mc_cfg.mode,
                        evaluated=False,
                        applied=False,
                        skip_reason=skip_reason,
                        decision_reason=f"skipped:{skip_reason}",
                        baseline_labels=baseline_mc,
                        proposed_labels=baseline_mc,
                        final_labels=baseline_mc,
                    )
                else:
                    decomposer = self.mc_binary_decomposer or PerOptionBinaryDecomposer(
                        self.main_llm,
                        config=mc_cfg,
                        llm_config=self.config.llm,
                        clock=self._clock,
                    )
                    try:
                        decomp_res = decomposer.refine(
                            question=question,
                            baseline_candidates=baseline_mc,
                            evidences=state.evidences,
                            tool_history=state.tool_history,
                            budget=budget,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "MC binary decomposition failed safely; preserving baseline: %s", exc
                        )
                        decomp_res = DecompositionResult(
                            question_id=question.question_id,
                            mode=mc_cfg.mode,
                            evaluated=False,
                            applied=False,
                            changed=False,
                            decision_reason=f"exception_preserved_baseline:{type(exc).__name__}",
                            baseline_labels=baseline_mc,
                            proposed_labels=baseline_mc,
                            final_labels=baseline_mc,
                            backend_error=True,
                        )
                self.last_mc_decomposition_result = decomp_res
                state.tokens_used_prompt += decomp_res.prompt_tokens_added
                state.tokens_used_completion += decomp_res.completion_tokens_added
                main_llm_latency_ms += decomp_res.latency_ms
                if decomp_res.applied and decomp_res.final_labels:
                    refined_mc = canonicalize_answer_labels(
                        [lbl for lbl in decomp_res.final_labels if lbl in valid_label_set]
                    )
                    if refined_mc:
                        fused_answers = refined_mc
                        fusion_scores = None
                if self.audit_logger is not None:
                    self.audit_logger.write_event(
                        event_type="mc_binary_decomposition",
                        question_id=question.question_id,
                        payload=decomp_res.model_dump(mode="json"),
                    )

            state.current_phase = "OUTPUT_VALIDATION"
            if not state.mandatory_retrieval_executed:
                raise ComplianceViolationError(
                    f"FATAL: Mandatory RAG gate violated for question {question.question_id!r}"
                )

            if tracker is not None:
                peak_ram_mb, peak_vram_mb = tracker.as_tuple()

            total_latency_ms = budget.elapsed_ms()
            state.elapsed_seconds = round(total_latency_ms / 1000.0, 4)

            tool_succeeded = sum(
                1
                for call, res in state.tool_history
                if call.tool_name != "submit_answer" and res.status == "ok"
            )
            metrics = InferenceMetrics(
                question_id=question.question_id,
                total_latency_ms=round(total_latency_ms, 3),
                retrieval_latency_ms=round(retrieval_latency_ms, 3),
                main_llm_latency_ms=round(main_llm_latency_ms, 3),
                tool_latency_ms=round(tool_latency_ms, 3),
                verifier_latency_ms=round(verifier_latency_ms, 3),
                steps_executed=state.step_count,
                tool_calls_executed=state.tool_call_count,
                tool_calls_succeeded=tool_succeeded,
                prompt_tokens=state.tokens_used_prompt,
                completion_tokens=state.tokens_used_completion,
                peak_ram_mb=peak_ram_mb,
                peak_vram_mb=peak_vram_mb,
                fallback_triggered=(state.main_candidate is None),
            )

            final_answer = self.output_validator.validate_or_fallback(
                question=question,
                state=state,
                fusion_scores=fusion_scores,
                fused_answers=fused_answers,
                ver_result=ver_result,
                total_latency_ms=total_latency_ms,
                require_mandatory_retrieval=True,
                raw_response_text=None,
                metrics=metrics,
            )
            state.current_phase = "FAILED_FALLBACK" if final_answer.fallback_used else "COMPLETED"

            if self.audit_logger is not None:
                if ver_result.triggered:
                    serialized_fusion = {
                        lbl.value: sc for lbl, sc in final_answer.fusion_scores.items()
                    }
                    self.audit_logger.write_event(
                        event_type="verification_fusion",
                        question_id=question.question_id,
                        payload={
                            "verdict": ver_result.verdict,
                            "trigger_reason": ver_result.trigger_reason,
                            "main_candidate": (
                                state.main_candidate.value
                                if state.main_candidate is not None
                                else None
                            ),
                            "independent_answer": (
                                ver_result.independent_answer.value
                                if ver_result.independent_answer is not None
                                else None
                            ),
                            "selected_answer": final_answer.formatted_answer(),
                            "contradiction_found": ver_result.contradiction_found,
                            "fusion_scores": serialized_fusion,
                            "audit_note": ver_result.audit_note,
                        },
                        extra_fields={
                            "verdict": ver_result.verdict,
                            "fusion_scores": serialized_fusion,
                        },
                    )
                self.audit_logger.write_question_record(final_answer, state)

            return final_answer, state
        finally:
            if tracker_ctx is not None:
                tracker_ctx.__exit__(None, None, None)
