"""Pydantic v2 configuration models and multi-VRAM hardware profile loader.

Implements centralized, immutable configuration loading for PC-TAARAG:
- ``configs/runtime.yaml`` (default Stack B, ADR-007 runtime budgets)
- ``configs/tools_policy.yaml`` (14 P0 + 6 P1 + 1 P2 allowlist & timeouts)
- ``configs/hw_profiles/*.yaml`` (TIER_HIGH, TIER_MID, TIER_LOW, TIER_CPU_FALLBACK)
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNTIME_CONFIG_PATH = REPO_ROOT / "configs" / "runtime.yaml"
MAX_HARD_TIMEOUT_SECONDS = 90.0
MAX_NEURAL_PARAMETERS = 7_000_000_000

EnvironmentName = Literal["development", "testing", "competition"]
ToolModeName = Literal["real", "stub"]
StackProfileName = Literal["stack_a", "stack_b", "stack_c", "stack_d", "stack_e"]
HardwareProfileName = Literal["TIER_HIGH", "TIER_MID", "TIER_LOW", "TIER_CPU_FALLBACK"]
ToolGroupName = Literal[
    "knowledge_retrieval",
    "network",
    "industrial",
    "diagnostic",
    "reasoning_control",
]
ToolPriorityName = Literal["P0", "P1", "P2"]
LLMEngineName = Literal["vllm", "llama-server"]
WeightPrecisionName = Literal["bf16", "fp8", "awq_int4", "gguf_q4_k_m", "gguf_q5_k_m"]
ComputeDeviceName = Literal["cuda", "cpu"]
ComputeDtypeName = Literal["fp16", "fp32"]
MultiChoiceBinaryMode = Literal["off", "full_independent", "additive_only"]
FastPathMode = Literal["off", "auto"]

HW_PROFILE_FILE_MAP: dict[HardwareProfileName, str] = {
    "TIER_HIGH": "tier_high.yaml",
    "TIER_MID": "tier_mid.yaml",
    "TIER_LOW": "tier_low.yaml",
    "TIER_CPU_FALLBACK": "tier_cpu.yaml",
}

HW_PROFILE_ALIASES: dict[str, HardwareProfileName] = {
    "TIER_HIGH": "TIER_HIGH",
    "TIER_MID": "TIER_MID",
    "TIER_LOW": "TIER_LOW",
    "TIER_CPU": "TIER_CPU_FALLBACK",
    "TIER_CPU_FALLBACK": "TIER_CPU_FALLBACK",
}


class PathsConfig(BaseModel):
    """Relative or container-mounted runtime artifact paths (no host-specific paths)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    models_dir: str = Field(default="/models", min_length=1)
    index_dir: str = Field(default="/data/index", min_length=1)
    logs_dir: str = Field(default="/logs", min_length=1)
    parameter_manifest: str = Field(default="/models/parameter_manifest.json", min_length=1)


class LLMConfig(BaseModel):
    """Local LLM inference client configuration (deterministic greedy defaults)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str = Field(default="http://127.0.0.1:8000/v1", min_length=1)
    model_name: str = Field(default="main-agent", min_length=1)
    model_id: str = Field(default="Qwen/Qwen3-4B-Instruct-2507", min_length=1)
    seed: int = Field(default=42, ge=0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    http_retries: int = Field(default=1, ge=0, le=5)
    retry_backoff_s: float = Field(default=0.5, ge=0.0, le=10.0)
    request_timeout_s: float = Field(default=25.0, gt=0.0, le=MAX_HARD_TIMEOUT_SECONDS)
    enable_logprobs: bool = True
    tool_call_parser: Literal["hermes", "jinja"] = "hermes"


class BudgetConfig(BaseModel):
    """Hard runtime budget guardrails enforcing ADR-007 and CON-008."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_steps: int = Field(default=4, ge=1, le=10)
    max_tool_calls: int = Field(default=3, ge=0, le=10)
    max_parse_errors: int = Field(default=1, ge=0, le=5)
    soft_time_cap_s: float = Field(default=20.0, gt=0.0)
    hard_timeout_s: float = Field(default=60.0, gt=0.0, le=MAX_HARD_TIMEOUT_SECONDS)
    max_prompt_tokens: int = Field(default=6144, ge=512)
    max_completion_tokens_per_step: int = Field(default=512, ge=32)
    force_finalize_max_tokens: int = Field(default=128, ge=16)
    max_tool_output_tokens: int = Field(default=600, ge=64)
    dedup_cache_enabled: bool = True

    @model_validator(mode="after")
    def validate_budget_invariants(self) -> BudgetConfig:
        if self.soft_time_cap_s >= self.hard_timeout_s:
            raise ValueError(
                f"soft_time_cap_s ({self.soft_time_cap_s}) must be strictly less than "
                f"hard_timeout_s ({self.hard_timeout_s})"
            )
        if self.hard_timeout_s > MAX_HARD_TIMEOUT_SECONDS:
            raise ValueError(
                f"hard_timeout_s ({self.hard_timeout_s}) must not exceed "
                f"{MAX_HARD_TIMEOUT_SECONDS}s competition cap"
            )
        if self.max_completion_tokens_per_step >= self.max_prompt_tokens:
            raise ValueError(
                "max_completion_tokens_per_step must be strictly less than max_prompt_tokens"
            )
        return self


class AdaptiveRetrievalConfig(BaseModel):
    """Optional adaptive query reformulation settings (FR-016, off in MVP)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    max_reformulations: int = Field(default=1, ge=0, le=3)
    max_extra_queries: int = Field(default=2, ge=1, le=5)
    reformulate_timeout_s: float = Field(default=4.0, gt=0.0, le=15.0)
    min_remaining_time_s: float = Field(default=12.0, gt=0.0)


class RetrievalConfig(BaseModel):
    """Hybrid dense + sparse retrieval, RRF, reranking, and context budget settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mandatory_gate_enabled: bool = True
    enable_dense: bool = True
    enable_sparse: bool = True
    enable_rerank: bool = True
    dense_model_id: str = Field(default="AITeamVN/Vietnamese_Embedding", min_length=1)
    reranker_model_id: str = Field(default="AITeamVN/Vietnamese_Reranker", min_length=1)
    dense_max_length: int = Field(default=512, ge=128, le=8192)
    reranker_max_length: int = Field(default=768, ge=128, le=8192)
    dense_top_k: int = Field(default=30, ge=1, le=200)
    sparse_top_k: int = Field(default=30, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1, le=200)
    rrf_top_n: int = Field(default=20, ge=1, le=100)
    rerank_top_k: int = Field(default=5, ge=1, le=50)
    max_context_tokens: int = Field(default=2500, ge=256)
    option_aware_enabled: bool = True
    weak_evidence_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    adaptive_retrieval: AdaptiveRetrievalConfig = Field(default_factory=AdaptiveRetrievalConfig)

    @model_validator(mode="after")
    def validate_retrieval_bounds(self) -> RetrievalConfig:
        if self.rerank_top_k > self.rrf_top_n:
            raise ValueError(
                f"rerank_top_k ({self.rerank_top_k}) cannot exceed rrf_top_n ({self.rrf_top_n})"
            )
        return self


class FusionWeightsConfig(BaseModel):
    """Decision fusion weights S(a) = alpha*P_main + beta*P_ver + gamma*E + delta*T."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alpha: float = Field(default=0.50, ge=0.0, le=1.0)
    beta: float = Field(default=0.20, ge=0.0, le=1.0)
    gamma: float = Field(default=0.15, ge=0.0, le=1.0)
    delta: float = Field(default=0.15, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_weights(self) -> FusionWeightsConfig:
        total = self.alpha + self.beta + self.gamma + self.delta
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"fusion_weights must sum to 1.0, got {total:.6f}")
        if self.alpha <= self.beta:
            raise ValueError(
                f"fusion_weights.alpha ({self.alpha}) must be strictly greater than "
                f"fusion_weights.beta ({self.beta})"
            )
        return self


class VerifierConfig(BaseModel):
    """Conditional verification agent configuration (disabled in MVP Stack B)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    model_id: str | None = None
    margin_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    weak_rerank_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    min_remaining_time_s: float = Field(default=20.0, gt=0.0)
    max_calls_per_question: int = Field(default=1, ge=1, le=2)
    timeout_s: float = Field(default=15.0, gt=0.0, le=30.0)
    fusion_weights: FusionWeightsConfig = Field(default_factory=FusionWeightsConfig)


class MultiChoiceBinaryDecompositionConfig(BaseModel):
    """Toggleable per-option binary decomposition for ``multi_choice`` (default ``off``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: MultiChoiceBinaryMode = "off"
    parallel_options: bool = False
    max_additive_checks: int = Field(default=2, ge=1, le=4)
    max_tokens_per_option: int = Field(default=64, ge=16, le=128)
    request_timeout_s: float = Field(default=8.0, gt=0.5, le=20.0)
    reserve_validation_margin_s: float = Field(default=2.0, ge=0.5, le=10.0)
    min_budget_per_option_s: float = Field(default=2.0, gt=0.2, le=15.0)
    require_valid_evidence_id: bool = True

    @field_validator("mode", mode="before")
    @classmethod
    def _normalize_yaml_off(cls, value: Any) -> Any:
        # PyYAML (YAML 1.1) parses unquoted `off` as boolean False.
        if value is False:
            return "off"
        if isinstance(value, str):
            return value.strip().lower()
        return value


class FastPathConfig(BaseModel):
    """Toggleable zero-param Adaptive Fast-Path router (E04 theory + E06 tool/weak-RAG)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: FastPathMode = "off"
    weak_evidence_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    enable_tool_triggers: bool = True

    @field_validator("mode", mode="before")
    @classmethod
    def _normalize_yaml_off(cls, value: Any) -> Any:
        if value is False:
            return "off"
        if isinstance(value, str):
            return value.strip().lower()
        return value


class ToolPolicyEntry(BaseModel):
    """Policy metadata for a single allowlisted tool (TL-001..TL-021)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_id: str = Field(pattern=r"^TL-\d{3}$")
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    group: ToolGroupName
    priority: ToolPriorityName
    enabled_in_mvp: bool
    timeout_s: float = Field(gt=0.0, le=30.0)
    neural_params: int = Field(default=0, ge=0)
    is_core: bool = False
    is_terminal: bool = False
    m3_implemented: bool = False


class DomainRoutingRule(BaseModel):
    """Deterministic zero-parameter routing rule for E06 adaptive tool selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    domain: str = Field(min_length=1)
    keywords: tuple[str, ...] = Field(min_length=1)
    regex_patterns: tuple[str, ...] = ()
    tools: tuple[str, ...] = Field(min_length=1)

    @field_validator("regex_patterns")
    @classmethod
    def validate_regex_patterns(cls, patterns: tuple[str, ...]) -> tuple[str, ...]:
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"Invalid regex pattern {pattern!r}: {exc}") from exc
        return patterns


class ToolsPolicyConfig(BaseModel):
    """Centralized allowlist policy for all 21 tools and E06 dynamic selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_active_tools: int = Field(default=10, ge=5, le=16)
    adaptive_selection_enabled: bool = False
    execute_native_tool_groups: bool = False
    parallel_tool_calls: bool = True
    core_tools: tuple[str, ...] = Field(min_length=1)
    tools: tuple[ToolPolicyEntry, ...] = Field(min_length=1)
    domain_routing_rules: tuple[DomainRoutingRule, ...] = ()

    @model_validator(mode="after")
    def validate_catalog_integrity(self) -> ToolsPolicyConfig:
        seen_ids: set[str] = set()
        seen_names: set[str] = set()
        for entry in self.tools:
            if entry.tool_id in seen_ids:
                raise ValueError(f"Duplicate tool_id in tools_policy: {entry.tool_id}")
            if entry.name in seen_names:
                raise ValueError(f"Duplicate tool name in tools_policy: {entry.name}")
            seen_ids.add(entry.tool_id)
            seen_names.add(entry.name)

        if len(self.core_tools) > self.max_active_tools:
            raise ValueError(
                f"Number of core_tools ({len(self.core_tools)}) exceeds "
                f"max_active_tools ({self.max_active_tools})"
            )

        missing_core = [name for name in self.core_tools if name not in seen_names]
        if missing_core:
            raise ValueError(f"core_tools references unknown tools: {missing_core}")

        for rule in self.domain_routing_rules:
            missing_rule_tools = [name for name in rule.tools if name not in seen_names]
            if missing_rule_tools:
                raise ValueError(
                    f"Domain routing rule {rule.domain!r} references unknown tools: "
                    f"{missing_rule_tools}"
                )
        return self

    def tools_by_priority(self, priority: ToolPriorityName) -> tuple[ToolPolicyEntry, ...]:
        """Return all tool entries matching a priority tier (P0, P1, or P2)."""
        return tuple(entry for entry in self.tools if entry.priority == priority)

    def enabled_mvp_tools(self) -> tuple[ToolPolicyEntry, ...]:
        """Return all tools enabled for the MVP allowlist."""
        return tuple(entry for entry in self.tools if entry.enabled_in_mvp)

    def get_tool(self, name: str) -> ToolPolicyEntry | None:
        """Look up a tool entry by canonical function name."""
        for entry in self.tools:
            if entry.name == name:
                return entry
        return None


class HardwareProfileOverrides(BaseModel):
    """Optional section-scoped overrides applied when a hardware profile activates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    budget: dict[str, Any] = Field(default_factory=dict)
    retrieval: dict[str, Any] = Field(default_factory=dict)
    verifier: dict[str, Any] = Field(default_factory=dict)
    llm: dict[str, Any] = Field(default_factory=dict)


class HardwareProfileConfig(BaseModel):
    """VRAM/RAM-adaptive deployment profile (CON-010, DEPLOYMENT_GUIDE.md §1)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_name: HardwareProfileName
    description: str = Field(min_length=1)
    min_vram_gb: float = Field(ge=0.0)
    min_ram_gb: float = Field(ge=0.0)
    llm_engine: LLMEngineName
    fallback_llm_engine: LLMEngineName | None = None
    weight_precision: WeightPrecisionName
    fallback_weight_precision: WeightPrecisionName | None = None
    max_model_len: int = Field(ge=2048)
    gpu_memory_utilization: float = Field(ge=0.0, le=0.95)
    embedding_device: ComputeDeviceName
    embedding_dtype: ComputeDtypeName
    reranker_device: ComputeDeviceName
    reranker_dtype: ComputeDtypeName
    allowed_stacks: tuple[StackProfileName, ...] = Field(min_length=1)
    default_stack: StackProfileName
    overrides: HardwareProfileOverrides = Field(default_factory=HardwareProfileOverrides)

    @model_validator(mode="after")
    def validate_profile_consistency(self) -> HardwareProfileConfig:
        if self.default_stack not in self.allowed_stacks:
            raise ValueError(
                f"default_stack {self.default_stack!r} must be in "
                f"allowed_stacks {self.allowed_stacks!r}"
            )
        return self


class AppConfig(BaseModel):
    """Top-level immutable application configuration for PC-TAARAG."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    environment: EnvironmentName = "development"
    tool_mode: ToolModeName = "real"
    stack_profile: StackProfileName = "stack_b"
    strict_raw_mode: bool = True
    max_parameters: int = Field(default=MAX_NEURAL_PARAMETERS, gt=0, le=MAX_NEURAL_PARAMETERS)
    default_hw_profile: HardwareProfileName = "TIER_MID"
    tools_policy_path: str = Field(default="configs/tools_policy.yaml", min_length=1)
    hw_profiles_dir: str = Field(default="configs/hw_profiles", min_length=1)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)
    mc_binary_decomposition: MultiChoiceBinaryDecompositionConfig = Field(
        default_factory=MultiChoiceBinaryDecompositionConfig
    )
    fast_path: FastPathConfig = Field(default_factory=FastPathConfig)
    tools_policy: ToolsPolicyConfig
    hardware_profile: HardwareProfileConfig

    @property
    def seed(self) -> int:
        """Deterministic random seed (convenience accessor for llm.seed)."""
        return self.llm.seed

    @property
    def temperature(self) -> float:
        """Deterministic decoding temperature (convenience accessor for llm.temperature)."""
        return self.llm.temperature

    @property
    def adaptive_retrieval(self) -> AdaptiveRetrievalConfig:
        """Convenience accessor for retrieval.adaptive_retrieval."""
        return self.retrieval.adaptive_retrieval

    @model_validator(mode="after")
    def validate_system_guardrails(self) -> AppConfig:
        if self.strict_raw_mode:
            if self.stack_profile == "stack_a":
                raise ValueError(
                    "stack_profile='stack_a' is ineligible when strict_raw_mode=True "
                    "(raw stored tensors ~7.190B exceed the 7B hard limit)"
                )
            if "stack_a" in self.hardware_profile.allowed_stacks:
                raise ValueError(
                    f"Hardware profile {self.hardware_profile.profile_name!r} must not allow "
                    "'stack_a' when strict_raw_mode=True"
                )

        if self.stack_profile not in self.hardware_profile.allowed_stacks:
            raise ValueError(
                f"stack_profile={self.stack_profile!r} is not supported by hardware profile "
                f"{self.hardware_profile.profile_name!r} "
                f"(allowed: {list(self.hardware_profile.allowed_stacks)})"
            )

        if self.environment == "competition":
            if self.tool_mode == "stub":
                raise ValueError(
                    "TOOL_MODE='stub' is strictly forbidden when PC_TAARAG_ENV='competition'"
                )
            if not self.retrieval.mandatory_gate_enabled:
                raise ValueError(
                    "retrieval.mandatory_gate_enabled must be True in competition environment"
                )

        if self.budget.max_prompt_tokens > self.hardware_profile.max_model_len:
            raise ValueError(
                f"budget.max_prompt_tokens ({self.budget.max_prompt_tokens}) exceeds "
                f"hardware_profile.max_model_len ({self.hardware_profile.max_model_len})"
            )

        return self


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    """Load a YAML file safely and verify the top-level document is a mapping."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    return raw


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of ``base`` updated recursively with ``override``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _resolve_relative_path(raw_path: str, config_path: Path) -> Path:
    """Resolve a configured relative path against config parent, repo root, or CWD."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate

    search_roots: list[Path] = []
    if config_path.parent.name == "configs":
        search_roots.append(config_path.parent.parent)
    search_roots.extend([config_path.parent, REPO_ROOT, Path.cwd()])

    for root in search_roots:
        resolved = root / candidate
        if resolved.exists():
            return resolved
    return search_roots[0] / candidate


def resolve_hw_profile_name(
    hw_profile: str | None = None,
    default_profile: HardwareProfileName = "TIER_MID",
) -> HardwareProfileName:
    """Resolve and normalize the target hardware profile from argument, env, or default."""
    raw_name = hw_profile
    if raw_name is None:
        env_profile = os.environ.get("PC_TAARAG_HW_PROFILE", "").strip()
        raw_name = env_profile if env_profile else default_profile

    normalized = raw_name.strip().upper()
    if normalized not in HW_PROFILE_ALIASES:
        valid_names = ", ".join(HW_PROFILE_FILE_MAP.keys())
        raise ValueError(
            f"Unknown hardware profile {raw_name!r}. Valid profiles: {valid_names}"
        )
    return HW_PROFILE_ALIASES[normalized]


def load_tools_policy(policy_path: str | Path) -> ToolsPolicyConfig:
    """Load and validate ``configs/tools_policy.yaml``."""
    data = _load_yaml_mapping(Path(policy_path))
    return ToolsPolicyConfig.model_validate(data)


def load_hardware_profile(
    profile_name: str,
    profiles_dir: str | Path,
) -> HardwareProfileConfig:
    """Load and validate a single hardware profile YAML file."""
    canonical_name = resolve_hw_profile_name(profile_name)
    profile_file = Path(profiles_dir) / HW_PROFILE_FILE_MAP[canonical_name]
    data = _load_yaml_mapping(profile_file)
    profile = HardwareProfileConfig.model_validate(data)
    if profile.profile_name != canonical_name:
        raise ValueError(
            f"Hardware profile file {profile_file} declares profile_name="
            f"{profile.profile_name!r}, expected {canonical_name!r}"
        )
    return profile


def _apply_env_overrides(raw_config: dict[str, Any]) -> dict[str, Any]:
    """Apply allowed runtime environment variable overrides deterministically."""
    updated = copy.deepcopy(raw_config)

    env_mode = os.environ.get("PC_TAARAG_ENV", "").strip().lower()
    if env_mode:
        updated["environment"] = env_mode

    tool_mode_prefixed = os.environ.get("PC_TAARAG_TOOL_MODE", "").strip().lower()
    tool_mode_legacy = os.environ.get("TOOL_MODE", "").strip().lower()
    if tool_mode_prefixed and tool_mode_legacy and tool_mode_prefixed != tool_mode_legacy:
        raise ValueError(
            f"Conflicting tool mode env vars: PC_TAARAG_TOOL_MODE={tool_mode_prefixed!r} "
            f"vs TOOL_MODE={tool_mode_legacy!r}"
        )
    effective_tool_mode = tool_mode_prefixed or tool_mode_legacy
    if effective_tool_mode:
        updated["tool_mode"] = effective_tool_mode

    llm_base_url = os.environ.get("LLM_BASE_URL", "").strip()
    if llm_base_url:
        llm_section = updated.setdefault("llm", {})
        if not isinstance(llm_section, dict):
            raise ValueError("Expected 'llm' section in runtime config to be a mapping")
        llm_section["base_url"] = llm_base_url

    param_manifest = os.environ.get("PARAMETER_MANIFEST", "").strip()
    if param_manifest:
        paths_section = updated.setdefault("paths", {})
        if not isinstance(paths_section, dict):
            raise ValueError("Expected 'paths' section in runtime config to be a mapping")
        paths_section["parameter_manifest"] = param_manifest

    mc_binary_mode = os.environ.get("PC_TAARAG_MC_BINARY_MODE", "").strip().lower()
    if mc_binary_mode:
        mc_section = updated.setdefault("mc_binary_decomposition", {})
        if not isinstance(mc_section, dict):
            raise ValueError(
                "Expected 'mc_binary_decomposition' section in runtime config to be a mapping"
            )
        mc_section["mode"] = mc_binary_mode

    fast_path_mode = os.environ.get("PC_TAARAG_FAST_PATH_MODE", "").strip().lower()
    if fast_path_mode:
        fp_section = updated.setdefault("fast_path", {})
        if not isinstance(fp_section, dict):
            raise ValueError("Expected 'fast_path' section in runtime config to be a mapping")
        fp_section["mode"] = fast_path_mode

    return updated


def _apply_hw_llm_engine_override(
    hardware_profile: HardwareProfileConfig,
    engine_override: str | None,
) -> HardwareProfileConfig:
    """Resolve optional ``PC_TAARAG_LLM_ENGINE`` / explicit backend override against profile."""
    if engine_override is None or not engine_override.strip():
        return hardware_profile
    normalized = engine_override.strip().lower()
    if normalized not in {"vllm", "llama-server"}:
        raise ValueError(
            f"Unsupported llm_engine override {engine_override!r}. "
            "Expected 'vllm' or 'llama-server'."
        )
    if normalized == hardware_profile.llm_engine:
        return hardware_profile
    if hardware_profile.fallback_llm_engine == normalized:
        updated_precision = (
            hardware_profile.fallback_weight_precision or hardware_profile.weight_precision
        )
        return hardware_profile.model_copy(
            update={
                "llm_engine": normalized,
                "weight_precision": updated_precision,
            }
        )
    supported = [hardware_profile.llm_engine]
    if hardware_profile.fallback_llm_engine:
        supported.append(hardware_profile.fallback_llm_engine)
    raise ValueError(
        f"llm_engine={normalized!r} is not supported by hardware profile "
        f"{hardware_profile.profile_name!r} (supported: {supported})."
    )


def load_app_config(
    config_path: str | Path | None = None,
    hw_profile: str | None = None,
    llm_engine: LLMEngineName | None = None,
) -> AppConfig:
    """Load, merge, and validate the complete immutable ``AppConfig``.

    Precedence:
      1. ``runtime.yaml`` defaults
      2. Hardware profile overrides (selected by ``hw_profile`` arg, else
         ``PC_TAARAG_HW_PROFILE`` env var, else ``default_hw_profile`` in YAML)
      3. Environment variable guards/overrides (``PC_TAARAG_ENV``, ``TOOL_MODE`` /
         ``PC_TAARAG_TOOL_MODE``, ``LLM_BASE_URL``, ``PARAMETER_MANIFEST``,
         ``PC_TAARAG_LLM_ENGINE``) and explicit ``llm_engine`` argument
    """
    if config_path is not None:
        resolved_config_path = Path(config_path)
    else:
        env_config_path = os.environ.get("PC_TAARAG_CONFIG", "").strip()
        resolved_config_path = (
            Path(env_config_path) if env_config_path else DEFAULT_RUNTIME_CONFIG_PATH
        )

    runtime_raw = _load_yaml_mapping(resolved_config_path)

    tools_policy_rel = runtime_raw.get("tools_policy_path", "configs/tools_policy.yaml")
    hw_profiles_rel = runtime_raw.get("hw_profiles_dir", "configs/hw_profiles")
    if not isinstance(tools_policy_rel, str) or not isinstance(hw_profiles_rel, str):
        raise ValueError("tools_policy_path and hw_profiles_dir must be strings")

    tools_policy = load_tools_policy(_resolve_relative_path(tools_policy_rel, resolved_config_path))

    default_hw_raw = runtime_raw.get("default_hw_profile", "TIER_MID")
    if not isinstance(default_hw_raw, str):
        raise ValueError("default_hw_profile must be a string")
    canonical_default = resolve_hw_profile_name(default_hw_raw)
    selected_profile_name = resolve_hw_profile_name(hw_profile, default_profile=canonical_default)

    hardware_profile = load_hardware_profile(
        selected_profile_name,
        _resolve_relative_path(hw_profiles_rel, resolved_config_path),
    )
    env_llm_engine = os.environ.get("PC_TAARAG_LLM_ENGINE", "").strip() or None
    effective_engine_override = llm_engine if llm_engine is not None else env_llm_engine
    hardware_profile = _apply_hw_llm_engine_override(hardware_profile, effective_engine_override)

    merged_runtime = copy.deepcopy(runtime_raw)
    profile_overrides = hardware_profile.overrides.model_dump(exclude_defaults=False)
    for section_name, section_values in profile_overrides.items():
        if section_values:
            existing_section = merged_runtime.get(section_name, {})
            if not isinstance(existing_section, dict):
                raise ValueError(
                    f"Expected {section_name!r} in runtime config to be a mapping"
                )
            merged_runtime[section_name] = _deep_merge_dicts(existing_section, section_values)

    # Keep tool_call_parser aligned with the effective serving engine when engine was overridden
    if effective_engine_override is not None:
        llm_section = merged_runtime.setdefault("llm", {})
        if isinstance(llm_section, dict):
            llm_section["tool_call_parser"] = (
                "jinja" if hardware_profile.llm_engine == "llama-server" else "hermes"
            )

    merged_runtime = _apply_env_overrides(merged_runtime)
    merged_runtime["tools_policy"] = tools_policy
    merged_runtime["hardware_profile"] = hardware_profile

    return AppConfig.model_validate(merged_runtime)


def resolve_effective_runtime_budget(
    config: AppConfig,
    *,
    llm_timeout_s: float | None = None,
    max_tokens: int | None = None,
    hard_timeout_s: float | None = None,
    llm_backend: LLMEngineName | None = None,
) -> AppConfig:
    """Synchronize CLI/YAML/HTTP timeout & token overrides strictly within the 60s hard budget."""
    effective_hard = (
        float(hard_timeout_s) if hard_timeout_s is not None else float(config.budget.hard_timeout_s)
    )
    if effective_hard <= 0.0 or effective_hard > 60.0:
        raise ValueError(
            f"S2-06 budget violation: hard_timeout_s ({effective_hard}s) must be in (0, 60.0]."
        )

    effective_llm_timeout = (
        float(llm_timeout_s)
        if llm_timeout_s is not None
        else min(float(config.llm.request_timeout_s), effective_hard)
    )
    if effective_llm_timeout <= 0.0 or effective_llm_timeout > effective_hard:
        raise ValueError(
            f"S2-06 timeout violation: llm_timeout_s ({effective_llm_timeout}s) exceeds "
            f"effective hard_timeout_s ({effective_hard}s <= 60.0s)."
        )

    effective_max_tokens = (
        int(max_tokens)
        if max_tokens is not None
        else int(config.budget.max_completion_tokens_per_step)
    )
    if effective_max_tokens < 32 or effective_max_tokens >= config.budget.max_prompt_tokens:
        raise ValueError(
            f"S2-06 token budget violation: max_tokens ({effective_max_tokens}) must be in "
            f"[32, {config.budget.max_prompt_tokens})."
        )

    effective_soft = min(float(config.budget.soft_time_cap_s), max(1.0, effective_hard - 1.0))
    llm_updates: dict[str, Any] = {"request_timeout_s": effective_llm_timeout}
    if llm_backend is not None:
        llm_updates["tool_call_parser"] = "jinja" if llm_backend == "llama-server" else "hermes"
    new_llm = config.llm.model_copy(update=llm_updates)
    new_budget = config.budget.model_copy(
        update={
            "hard_timeout_s": effective_hard,
            "soft_time_cap_s": effective_soft,
            "max_completion_tokens_per_step": effective_max_tokens,
        }
    )
    new_hw = (
        config.hardware_profile.model_copy(update={"llm_engine": llm_backend})
        if llm_backend is not None
        else config.hardware_profile
    )
    return config.model_copy(
        update={
            "llm": new_llm,
            "budget": new_budget,
            "hardware_profile": new_hw,
        }
    )
