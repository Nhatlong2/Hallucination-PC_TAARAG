"""Single Source of Truth (SSOT) Pydantic v2 Input/Output Schemas for all 14 P0 Tools.

Frozen at ``M3a`` (``M3-T01``) strictly matching ``docs/TOOL_CALLING_SPEC.md §2–§6``:
- ``TL-001`` ``search_knowledge``
- ``TL-002`` ``search_by_option``
- ``TL-003`` ``search_error_code``
- ``TL-004`` ``get_document_context``
- ``TL-005`` ``calculate_subnet``
- ``TL-006`` ``check_same_subnet``
- ``TL-007`` ``validate_ip_address``
- ``TL-009`` ``lookup_protocol``
- ``TL-010`` ``convert_number_base``
- ``TL-011`` ``bitwise_calculator``
- ``TL-012`` ``modbus_decoder``
- ``TL-015`` ``unit_converter``
- ``TL-019`` ``safe_calculator``
- ``TL-021`` ``submit_answer``

Both M3 contract test doubles (``tests/fixtures/tool_doubles.py``) and M4 real domain
tools import their schemas directly from this module to guarantee zero schema drift.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

_MULTI_ANSWER_SPLIT_RE = re.compile(
    r"(?:\s*(?:,|;|\||/|&|\+|\bvà\b|\bva\b|\band\b)\s*|\s+)",
    flags=re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Group 1 — Knowledge Retrieval Tools (TL-001..TL-004)
# ---------------------------------------------------------------------------


class RetrievedChunkSummary(BaseModel):
    """Normalized chunk entry returned by retrieval tools ``TL-001`` and ``TL-002``."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(..., min_length=1)
    parent_id: str = ""
    section_path: str = ""
    page_start: int | None = None
    rerank_score: float = Field(..., ge=0.0, le=1.0)
    text: str = Field(..., min_length=1)


class SearchKnowledgeInput(BaseModel):
    """Input schema for ``TL-001 search_knowledge``."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=2, max_length=400)
    domain_filter: Literal[
        "all",
        "networking",
        "industrial_bus",
        "plc_scada",
        "hardware_os",
        "security",
    ] = "all"
    top_k: int = Field(default=4, ge=1, le=8)

    @field_validator("query")
    @classmethod
    def validate_non_blank_query(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 2:
            raise ValueError("query must contain at least 2 non-whitespace characters")
        return stripped


class SearchKnowledgeOutput(BaseModel):
    """Output schema for ``TL-001 search_knowledge``."""

    model_config = ConfigDict(extra="forbid")

    chunks: list[RetrievedChunkSummary]
    total_returned: int = Field(..., ge=0)


class SearchByOptionInput(BaseModel):
    """Input schema for ``TL-002 search_by_option``."""

    model_config = ConfigDict(extra="forbid")

    option_label: Literal["A", "B", "C", "D"]
    option_text: str = Field(..., min_length=1, max_length=250)
    question_focus: str = Field(..., min_length=2, max_length=250)
    top_k: int = Field(default=3, ge=1, le=5)

    @field_validator("option_label", mode="before")
    @classmethod
    def normalize_option_label(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip().upper()
            if stripped in {"A", "B", "C", "D"}:
                return stripped
        return value

    @field_validator("option_text", "question_focus")
    @classmethod
    def strip_text_fields(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank")
        return stripped


class SearchByOptionOutput(BaseModel):
    """Output schema for ``TL-002 search_by_option``."""

    model_config = ConfigDict(extra="forbid")

    option_label: Literal["A", "B", "C", "D"]
    chunks: list[RetrievedChunkSummary]
    total_returned: int = Field(..., ge=0)


class SearchErrorCodeInput(BaseModel):
    """Input schema for ``TL-003 search_error_code``."""

    model_config = ConfigDict(extra="forbid")

    error_code: str = Field(..., min_length=1, max_length=64)
    protocol_or_vendor: str = Field(default="", max_length=64)

    @field_validator("error_code")
    @classmethod
    def strip_error_code(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("error_code must not be blank")
        return stripped


class SearchErrorCodeOutput(BaseModel):
    """Output schema for ``TL-003 search_error_code``."""

    model_config = ConfigDict(extra="forbid")

    normalized_code: str
    exact_matches: list[dict[str, Any]]
    fuzzy_matches: list[dict[str, Any]]


class GetDocumentContextInput(BaseModel):
    """Input schema for ``TL-004 get_document_context``."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(
        ...,
        min_length=3,
        max_length=128,
        pattern=r"^[A-Za-z0-9_.:-]+$",
    )
    window: int = Field(default=1, ge=0, le=2)


class GetDocumentContextOutput(BaseModel):
    """Output schema for ``TL-004 get_document_context``."""

    model_config = ConfigDict(extra="forbid")

    parent_id: str = Field(..., min_length=1)
    section_path: str = ""
    pages: str = "unknown"
    expanded_text: str = Field(..., min_length=1)


# ---------------------------------------------------------------------------
# Group 2 — Network Tools (TL-005..TL-007, TL-009)
# ---------------------------------------------------------------------------


class CalculateSubnetInput(BaseModel):
    """Input schema for ``TL-005 calculate_subnet``."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "anyOf": [{"required": ["cidr"]}, {"required": ["ip", "netmask"]}],
        },
    )

    cidr: str | None = Field(default=None, description="Ví dụ: '192.168.10.62/26'")
    ip: str | None = None
    netmask: str | None = None

    @model_validator(mode="after")
    def validate_cidr_or_ip_mask(self) -> CalculateSubnetInput:
        has_cidr = bool(self.cidr and self.cidr.strip())
        has_pair = bool(self.ip and self.ip.strip() and self.netmask and self.netmask.strip())
        if not (has_cidr or has_pair):
            raise ValueError("Provide either 'cidr' or both 'ip' and 'netmask'")
        return self


class CalculateSubnetOutput(BaseModel):
    """Output schema for ``TL-005 calculate_subnet``."""

    model_config = ConfigDict(extra="forbid")

    network_address: str
    broadcast_address: str
    netmask: str
    wildcard_mask: str = ""
    prefix_length: int = Field(..., ge=0, le=32)
    total_addresses: int = Field(default=0, ge=0)
    usable_hosts: int = Field(..., ge=0)
    first_usable_ip: str = ""
    last_usable_ip: str = ""
    is_private: bool = False
    input_ip: str = ""
    input_is_network_address: bool | None = None


class CheckSameSubnetInput(BaseModel):
    """Input schema for ``TL-006 check_same_subnet``."""

    model_config = ConfigDict(extra="forbid")

    ip_a: str = Field(..., min_length=1, max_length=64)
    mask_a: str = Field(..., min_length=1, max_length=64)
    ip_b: str = Field(..., min_length=1, max_length=64)
    mask_b: str | None = Field(default=None, min_length=1, max_length=64)


class CheckSameSubnetOutput(BaseModel):
    """Output schema for ``TL-006 check_same_subnet``."""

    model_config = ConfigDict(extra="forbid")

    same_subnet_mutual: bool
    a_sees_b_local: bool
    b_sees_a_local: bool
    network_a: str = ""
    network_b: str = ""


class ValidateIPAddressInput(BaseModel):
    """Input schema for ``TL-007 validate_ip_address``."""

    model_config = ConfigDict(extra="forbid")

    address: str = Field(..., min_length=1, max_length=64)
    prefix_length: int | None = Field(default=None, ge=0, le=128)


class ValidateIPAddressOutput(BaseModel):
    """Output schema for ``TL-007 validate_ip_address``."""

    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    version: int | None = None
    category: str
    is_usable_host_in_prefix: bool | None = None
    notes: str = ""


class LookupProtocolInput(BaseModel):
    """Input schema for ``TL-009 lookup_protocol``."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "anyOf": [{"required": ["protocol_name"]}, {"required": ["port_number"]}],
        },
    )

    protocol_name: str | None = Field(default=None, min_length=1, max_length=64)
    port_number: int | None = Field(default=None, ge=1, le=65535)

    @model_validator(mode="after")
    def validate_protocol_or_port(self) -> LookupProtocolInput:
        has_name = bool(self.protocol_name and self.protocol_name.strip())
        if not (has_name or self.port_number is not None):
            raise ValueError("Provide either 'protocol_name' or 'port_number'")
        return self


class LookupProtocolOutput(BaseModel):
    """Output schema for ``TL-009 lookup_protocol``."""

    model_config = ConfigDict(extra="forbid")

    protocol: str
    osi_layers: list[str] = Field(default_factory=list)
    default_ports: list[str] = Field(default_factory=list)
    physical_medium: str = ""
    access_method: str = ""
    source_provenance: str


# ---------------------------------------------------------------------------
# Group 3 — Industrial Tools (TL-010, TL-011, TL-012, TL-015)
# ---------------------------------------------------------------------------


class ConvertNumberBaseInput(BaseModel):
    """Input schema for ``TL-010 convert_number_base``."""

    model_config = ConfigDict(extra="forbid")

    value: str = Field(..., min_length=1, max_length=128)
    from_base: Literal[2, 8, 10, 16]
    bit_width: Literal[8, 16, 32, 64] | None = None
    signed: bool = False


class ConvertNumberBaseOutput(BaseModel):
    """Output schema for ``TL-010 convert_number_base``."""

    model_config = ConfigDict(extra="forbid")

    bin: str
    oct: str
    dec_unsigned: int
    dec_signed: int | None = None
    hex: str


def _is_none(value: object) -> bool:
    """Omit unused polynomial CRC fields from existing TL-011 payloads."""
    return value is None


class BitwiseCalculatorInput(BaseModel):
    """Input schema for ``TL-011 bitwise_calculator``."""

    model_config = ConfigDict(extra="forbid")

    operation: Literal[
        "AND",
        "OR",
        "XOR",
        "NOT",
        "SHL",
        "SHR",
        "GET_BIT",
        "EXTRACT_FIELD",
        "PARITY_EVEN",
        "PARITY_ODD",
        "CRC16_MODBUS",
        "LRC_MODBUS",
        "CRC_POLYNOMIAL",
    ]
    operand_a: str | None = None
    operand_b: str | None = None
    bit_width: Literal[8, 16, 32] = 16
    high_bit: int | None = Field(
        default=None,
        strict=True,
        exclude_if=_is_none,
        description="Bit cao của trường EXTRACT_FIELD, tính cả hai đầu với b0 là LSB.",
    )
    low_bit: int | None = Field(
        default=None,
        strict=True,
        exclude_if=_is_none,
        description="Bit thấp của trường liên tiếp cho EXTRACT_FIELD, b0 là LSB.",
    )
    hex_bytes: str | None = Field(
        default=None,
        description="Byte hex đầu vào cho CRC16_MODBUS hoặc LRC_MODBUS, ví dụ '01 03 00 00 00 02'.",
    )
    data_bits: str | None = Field(default=None, exclude_if=_is_none)
    generator_bits: str | None = Field(default=None, exclude_if=_is_none)
    generator_polynomial: str | None = Field(default=None, exclude_if=_is_none)

    @model_validator(mode="after")
    def validate_bit_selection(self) -> BitwiseCalculatorInput:
        if self.operation == "GET_BIT" and (self.operand_b is None or not self.operand_b.strip()):
            raise ValueError("GET_BIT requires operand_b as the bit index.")
        if self.operation != "EXTRACT_FIELD":
            if self.high_bit is not None or self.low_bit is not None:
                raise ValueError("high_bit and low_bit are only used by EXTRACT_FIELD.")
            return self

        if self.operand_a is None or not self.operand_a.strip():
            raise ValueError("EXTRACT_FIELD requires the original register value in operand_a.")
        if self.low_bit is None or self.high_bit is None:
            raise ValueError("EXTRACT_FIELD requires both high_bit and low_bit.")
        if not 0 <= self.low_bit <= self.high_bit < self.bit_width:
            raise ValueError("EXTRACT_FIELD requires 0 <= low_bit <= high_bit < bit_width.")
        unrelated = (
            self.operand_b, self.hex_bytes, self.data_bits,
            self.generator_bits, self.generator_polynomial,
        )
        if any(field is not None for field in unrelated):
            raise ValueError("EXTRACT_FIELD takes operand_a, bit_width, high_bit and low_bit.")
        return self


class BitwiseCalculatorOutput(BaseModel):
    """Output schema for ``TL-011 bitwise_calculator``."""

    model_config = ConfigDict(extra="forbid")

    result_dec: int | None = None
    result_hex: str
    result_bin: str = ""
    details: str = ""
    remainder_bits: str | None = Field(default=None, exclude_if=_is_none)
    codeword: str | None = Field(default=None, exclude_if=_is_none)
    generator_bits: str | None = Field(default=None, exclude_if=_is_none)
    polynomial_degree: int | None = Field(default=None, exclude_if=_is_none)
    verification_remainder: str | None = Field(default=None, exclude_if=_is_none)
    verification_passed: bool | None = Field(default=None, exclude_if=_is_none)


class ModbusDecoderInput(BaseModel):
    """Input schema for ``TL-012 modbus_decoder``."""

    model_config = ConfigDict(extra="forbid")

    frame_hex: str = Field(..., min_length=4, max_length=512)
    mode: Literal["rtu", "tcp"] = "rtu"
    direction: Literal["request", "response", "auto"] = "auto"


class ModbusDecoderOutput(BaseModel):
    """Output schema for ``TL-012 modbus_decoder``."""

    model_config = ConfigDict(extra="forbid")

    mode: str
    slave_id: int
    function_code: int
    function_name: str
    is_exception: bool
    exception_code: int | None = None
    exception_meaning: str | None = None
    crc_valid: bool | None = None
    parsed_fields: dict[str, Any] = Field(default_factory=dict)


class UnitConverterInput(BaseModel):
    """Input schema for ``TL-015 unit_converter``."""

    model_config = ConfigDict(extra="forbid")

    value: float
    from_unit: str = Field(..., min_length=1, max_length=24)
    to_unit: str = Field(..., min_length=1, max_length=24)
    additional_to_units: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Đơn vị đích bổ sung cần quy đổi cùng lượt, ví dụ ['kB/s', 'MB/s', 'bit/s'].",
    )
    prefix_standard: Literal["si_iec", "binary_legacy"] = Field(
        default="si_iec",
        description=(
            "si_iec: k=10^3, M=10^6, G=10^9; Ki=2^10, Mi=2^20, Gi=2^30; 1 B=8 bit. "
            "binary_legacy: chỉ dùng khi đề nêu 1 KB=1024 B hoặc 1 MB=1024^2 B."
        ),
    )


class UnitConverterOutput(BaseModel):
    """Output schema for ``TL-015 unit_converter``."""

    model_config = ConfigDict(extra="forbid")

    converted_value: float
    from_unit: str
    to_unit: str
    factor: float | None = None
    conversions: dict[str, float] = Field(default_factory=dict)
    prefix_standard: Literal["si_iec", "binary_legacy"] = "si_iec"
    formula_note: str = ""


# ---------------------------------------------------------------------------
# Group 5 — Reasoning & Control Tools (TL-019, TL-021)
# ---------------------------------------------------------------------------


class SafeCalculatorInput(BaseModel):
    """Input schema for ``TL-019 safe_calculator``."""

    model_config = ConfigDict(extra="forbid")

    expression: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description=(
            "Biểu thức số học Python an toàn; dùng '**' cho lũy thừa (KHÔNG dùng '^')."
        ),
    )
    precision: int = Field(default=6, ge=0, le=10)


class SafeCalculatorOutput(BaseModel):
    """Output schema for ``TL-019 safe_calculator``."""

    model_config = ConfigDict(extra="forbid")

    result: float
    formatted: str
    expression_parsed: str = ""


class SubmitAnswerInput(BaseModel):
    """Input schema for ``TL-021 submit_answer`` (Terminal Tool).

    The schema presents the rationale before the answer labels. Both rationale
    and the primary answer are required. Multi-choice calls may omit the
    primary answer when it can be derived from ``answers``.
    """

    model_config = ConfigDict(extra="forbid")

    rationale: str = Field(
        ...,
        min_length=3,
        max_length=800,
        description="Nêu ngắn gọn phép tính hoặc đối chiếu bằng chứng trước khi chốt nhãn.",
    )
    option_analysis: dict[str, str] | None = None
    answer: Literal["A", "B", "C", "D"]
    answers: list[Literal["A", "B", "C", "D"]] | None = None
    cited_chunk_ids: list[str] = Field(default_factory=list)
    used_tools: list[str] = Field(default_factory=list)
    evidence_supported: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def populate_primary_answer_from_multi_answers(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if data.get("answer") is None and data.get("answers") is not None:
            raw_answers = data["answers"]
            parsed_tokens: list[str] = []
            if isinstance(raw_answers, str):
                cleaned = raw_answers.strip().strip("[]() ")
                if cleaned:
                    parsed_tokens = [
                        tok.strip().upper()
                        for tok in _MULTI_ANSWER_SPLIT_RE.split(cleaned)
                        if tok and tok.strip()
                    ]
            elif isinstance(raw_answers, list | tuple | set):
                parsed_tokens = [
                    item.strip().upper() if isinstance(item, str) else str(item)
                    for item in raw_answers
                ]
            valid_tokens = sorted(set(t for t in parsed_tokens if t in {"A", "B", "C", "D"}))
            if valid_tokens and len(parsed_tokens) == len(
                [t for t in parsed_tokens if t in {"A", "B", "C", "D"}]
            ):
                updated = dict(data)
                updated["answer"] = valid_tokens[0]
                return updated
        return data

    @field_validator("answer", mode="before")
    @classmethod
    def normalize_answer(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip().upper()
            if stripped in {"A", "B", "C", "D"}:
                return stripped
        return value

    @field_validator("answers", mode="before")
    @classmethod
    def normalize_answers(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip().strip("[]() ")
            if not cleaned:
                return []
            return [
                tok.strip().upper()
                for tok in _MULTI_ANSWER_SPLIT_RE.split(cleaned)
                if tok and tok.strip()
            ]
        if isinstance(value, list | tuple | set):
            return [
                item.strip().upper() if isinstance(item, str) else item
                for item in value
            ]
        return value

    @model_validator(mode="after")
    def validate_and_sync_answers(self) -> SubmitAnswerInput:
        if self.answers is not None:
            if not self.answers:
                raise ValueError("'answers' must contain at least one valid label in {A, B, C, D}.")
            canonical = sorted(set(self.answers))
            self.answers = canonical  # type: ignore[assignment]
            if self.answer not in canonical:
                raise ValueError(
                    f"Primary 'answer' ({self.answer!r}) must be in 'answers' ({canonical!r})."
                )
        else:
            self.answers = [self.answer]
        return self

    @field_validator("option_analysis")
    @classmethod
    def validate_option_analysis_keys(
        cls,
        value: dict[str, str] | None,
    ) -> dict[str, str] | None:
        if value is None:
            return None
        normalized: dict[str, str] = {}
        for k, v in value.items():
            key_up = k.strip().upper()
            if key_up not in {"A", "B", "C", "D"}:
                raise ValueError(f"Invalid option_analysis key {k!r}; expected A, B, C, or D")
            normalized[key_up] = v
        return normalized

    @field_validator("rationale")
    @classmethod
    def strip_rationale(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 3:
            raise ValueError("rationale must contain at least 3 non-whitespace characters")
        return stripped


class SubmitAnswerOutput(BaseModel):
    """Output schema for ``TL-021 submit_answer``."""

    model_config = ConfigDict(extra="forbid")

    accepted: bool
    normalized_answer: Literal["A", "B", "C", "D"]
    normalized_answers: list[Literal["A", "B", "C", "D"]] | None = None

    @model_serializer(mode="wrap")
    def _serialize_compact(self, handler: Any) -> dict[str, Any]:
        payload = dict(handler(self))
        if payload.get("normalized_answers") is None:
            payload.pop("normalized_answers", None)
        return payload


# ---------------------------------------------------------------------------
# Conditional P1 / P2 Tool Schemas (M6-T01 — disabled by default in MVP YAML)
# ---------------------------------------------------------------------------


class RouteEntry(BaseModel):
    """Single IPv4 routing table entry for ``TL-008 analyze_routing_table``."""

    model_config = ConfigDict(extra="forbid")

    prefix: str = Field(..., min_length=1, max_length=64)
    next_hop: str | None = None
    interface: str | None = None
    metric: int = Field(default=0, ge=0)
    admin_distance: int = Field(default=1, ge=0, le=255)


class AnalyzeRoutingTableInput(BaseModel):
    """Input schema for ``TL-008 analyze_routing_table`` (P1)."""

    model_config = ConfigDict(extra="forbid")

    destination_ip: str = Field(..., min_length=1, max_length=64)
    routes: list[RouteEntry] = Field(..., min_length=1, max_length=64)


class AnalyzeRoutingTableOutput(BaseModel):
    """Output schema for ``TL-008 analyze_routing_table`` (P1)."""

    model_config = ConfigDict(extra="forbid")

    matched_route: dict[str, Any] | None
    all_matching_routes: list[dict[str, Any]] = Field(default_factory=list)
    reason: str


class PLCLogicEvaluatorInput(BaseModel):
    """Input schema for ``TL-013 plc_logic_evaluator`` (P1)."""

    model_config = ConfigDict(extra="forbid")

    expression: str = Field(..., min_length=1, max_length=256)
    inputs: dict[str, bool]


class PLCLogicEvaluatorOutput(BaseModel):
    """Output schema for ``TL-013 plc_logic_evaluator`` (P1)."""

    model_config = ConfigDict(extra="forbid")

    output: bool
    normalized_expression: str = ""
    truth_trace: dict[str, bool] = Field(default_factory=dict)


class ElectricalCalculatorInput(BaseModel):
    """Input schema for ``TL-014 electrical_calculator`` (P1)."""

    model_config = ConfigDict(extra="forbid")

    formula: Literal[
        "ohm",
        "power_dc",
        "power_ac_3ph",
        "loop_4_20ma",
        "parallel_resistance",
        "db_ratio",
    ]
    params: dict[str, float]


class ElectricalCalculatorOutput(BaseModel):
    """Output schema for ``TL-014 electrical_calculator`` (P1)."""

    model_config = ConfigDict(extra="forbid")

    result: float
    unit: str
    formula_used: str = ""


class AnalyzeErrorLogInput(BaseModel):
    """Input schema for ``TL-016 analyze_error_log`` (P1)."""

    model_config = ConfigDict(extra="forbid")

    log_text: str = Field(..., min_length=5, max_length=4000)


class AnalyzeErrorLogOutput(BaseModel):
    """Output schema for ``TL-016 analyze_error_log`` (P1)."""

    model_config = ConfigDict(extra="forbid")

    severity_counts: dict[str, int]
    detected_codes: list[str]
    first_error_line: str | None = None
    suspected_subsystems: list[str] = Field(default_factory=list)


class ExtractErrorCodesInput(BaseModel):
    """Input schema for ``TL-017 extract_error_codes`` (P1)."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=4000)


class ExtractErrorCodesOutput(BaseModel):
    """Output schema for ``TL-017 extract_error_codes`` (P1)."""

    model_config = ConfigDict(extra="forbid")

    codes: list[str]
    count: int = Field(..., ge=0)


class AnalyzeNetworkLogInput(BaseModel):
    """Input schema for ``TL-018 analyze_network_log`` (P2)."""

    model_config = ConfigDict(extra="forbid")

    log_text: str = Field(..., min_length=5, max_length=4000)


class AnalyzeNetworkLogOutput(BaseModel):
    """Output schema for ``TL-018 analyze_network_log`` (P2)."""

    model_config = ConfigDict(extra="forbid")

    ips_found: list[str] = Field(default_factory=list)
    macs_found: list[str] = Field(default_factory=list)
    anomalies: list[str]
    suspected_osi_layer: str


# ---------------------------------------------------------------------------
# SSOT P0 Schema Registry Map (14 P0 Tools — UNCHANGED) & Conditional P1/P2 Map
# ---------------------------------------------------------------------------

P0_TOOL_SCHEMAS: dict[str, tuple[str, type[BaseModel], type[BaseModel]]] = {
    "search_knowledge": ("TL-001", SearchKnowledgeInput, SearchKnowledgeOutput),
    "search_by_option": ("TL-002", SearchByOptionInput, SearchByOptionOutput),
    "search_error_code": ("TL-003", SearchErrorCodeInput, SearchErrorCodeOutput),
    "get_document_context": ("TL-004", GetDocumentContextInput, GetDocumentContextOutput),
    "calculate_subnet": ("TL-005", CalculateSubnetInput, CalculateSubnetOutput),
    "check_same_subnet": ("TL-006", CheckSameSubnetInput, CheckSameSubnetOutput),
    "validate_ip_address": ("TL-007", ValidateIPAddressInput, ValidateIPAddressOutput),
    "lookup_protocol": ("TL-009", LookupProtocolInput, LookupProtocolOutput),
    "convert_number_base": ("TL-010", ConvertNumberBaseInput, ConvertNumberBaseOutput),
    "bitwise_calculator": ("TL-011", BitwiseCalculatorInput, BitwiseCalculatorOutput),
    "modbus_decoder": ("TL-012", ModbusDecoderInput, ModbusDecoderOutput),
    "unit_converter": ("TL-015", UnitConverterInput, UnitConverterOutput),
    "safe_calculator": ("TL-019", SafeCalculatorInput, SafeCalculatorOutput),
    "submit_answer": ("TL-021", SubmitAnswerInput, SubmitAnswerOutput),
}

P1_P2_TOOL_SCHEMAS: dict[str, tuple[str, type[BaseModel], type[BaseModel]]] = {
    "analyze_routing_table": ("TL-008", AnalyzeRoutingTableInput, AnalyzeRoutingTableOutput),
    "plc_logic_evaluator": ("TL-013", PLCLogicEvaluatorInput, PLCLogicEvaluatorOutput),
    "electrical_calculator": ("TL-014", ElectricalCalculatorInput, ElectricalCalculatorOutput),
    "analyze_error_log": ("TL-016", AnalyzeErrorLogInput, AnalyzeErrorLogOutput),
    "extract_error_codes": ("TL-017", ExtractErrorCodesInput, ExtractErrorCodesOutput),
    "analyze_network_log": ("TL-018", AnalyzeNetworkLogInput, AnalyzeNetworkLogOutput),
}
