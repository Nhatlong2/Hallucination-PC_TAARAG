"""Zero-parameter deterministic Adaptive Fast-Path router (E04 theory vs E06 tool/weak-RAG).

Strictly toggleable (default ``mode = "off"``) and 0 neural parameters:
- Executes right AFTER Phase 1 ``MANDATORY_RETRIEVAL`` (``CON-003`` always preserved).
- Routes to ``agentic_e06`` (full bounded ReAct + adaptive tools + FR-016 reformulation)
  whenever:
    1. Step-0 evidence is empty or weak (``max_rerank_score < weak_evidence_threshold``), OR
    2. Question text / options contain explicit deterministic calculation, decoding,
       IPv4/CIDR subnet, hex/binary/bitwise, error-code, or log-diagnostic signals.
- Otherwise routes to ``fast_path_e04`` (clean One-Shot RAG with 0 tool schemas on the
  already-retrieved Step-0 evidences, optionally followed by MC binary decomposition).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Literal
from unicodedata import normalize

from pydantic import BaseModel, ConfigDict, Field

from src.contracts.models import QuestionInput, QuestionType, RetrievalResponse
from src.orchestrator.compound_calculation import compound_intent

FastPathRoute = Literal["fast_path_e04", "agentic_e06"]


class FastPathDecision(BaseModel):
    """Auditable routing decision emitted after Step-0 Mandatory Retrieval."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    mode: Literal["off", "auto"]
    route: FastPathRoute
    reasons: list[str] = Field(default_factory=list)
    max_rerank_score: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_count: int = Field(default=0, ge=0)
    weak_evidence_threshold: float = Field(default=0.45, ge=0.0, le=1.0)


_IPV4_LITERAL_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_CIDR_PREFIX_RE = re.compile(r"(?<![^\W\d])/(?:3[0-2]|[12]?\d)\b")
_NETWORK_CALC_INTENT_RE = re.compile(
    r"\b(?:subnet|netmask|cidr|broadcast\s+address|địa\s+chỉ\s+mạng|"
    r"địa\s+chỉ\s+quảng\s+bá|mạng\s+con|cùng\s+mạng|mặt\s+nạ|hợp\s+lệ|"
    r"phân\s+loại|thuộc\s+loại|routing\s+table|longest\s+prefix\s+match)\b",
    re.IGNORECASE,
)

_BINARY_LITERAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b0x[0-9a-f]+\b", re.IGNORECASE),
    re.compile(r"\b0b[01]+\b", re.IGNORECASE),
)
_BYTE_SEQUENCE_RE = re.compile(
    r"\b(?:[0-9a-f]{2}(?:\s+|[:\-]\s*)){3,}[0-9a-f]{2}\b", re.IGNORECASE
)
_BINARY_CALC_INTENT_RE = re.compile(
    r"\b(?:bù\s+hai|two'?s\s+complement|giải\s+mã|giai\s+ma|decode|crc(?:-16)?|lrc|"
    r"bit\s+(?:cao|thấp|dấu|thứ)|(?:high|low|sign)\s+bit|phép\s+toán\s+bit|"
    r"bitwise|xor|dịch\s+bit|nhị\s+phân|thập\s+phân|thập\s+lục\s+phân|hexadecimal|"
    r"(?:dạng|hệ)\s+hex|mã\s+căn\s+cước|chuỗi\s+bit|"
    r"tính\s+(?:giá\s+trị|tổng|hiệu|tích|thương))\b|<<|>>",
    re.IGNORECASE,
)
_MODBUS_RE = re.compile(r"\bmodbus\b", re.IGNORECASE)

# A CRC mention alone is often a theory question. Require a concrete operand
# in the stem, not just binary-looking answer choices or a Modbus byte frame.
_CRC_TOPIC_RE = re.compile(
    r"\b(?:crc(?![-\s]*(?:16|32)\b|\s+modbus\b)|kiểm\s+tra\s+(?:dư\s+vòng|vòng\s+dư)|"
    r"chuỗi\s+bit\s+kiểm\s+tra|"
    r"đa\s+thức\s+(?:sinh|tạo|nhị\s+phân)|modulo\s+2|generator\s+polynomial|"
    r"cyclic\s+redundancy\s+check|codeword)\b"
    r"|\b(?:g\s*\(\s*x\s*\)|gf\s*\(\s*2\s*\))"
    r"|\bi\s*=\s*(?:0b)?[01]+\b.{0,80}\bg\s*=\s*(?:0b)?1[01]*1\b",
    re.IGNORECASE,
)
_CRC_OPERAND_RE = re.compile(
    r"\bx\s*(?:(?:\^|\*\*)\s*\d+|[⁰¹²³⁴⁵⁶⁷⁸⁹]+|\+\s*1\b)"
    r"|\b(?:[ig]\s*=\s*[01]+|0b[01]+|[01]{3,})\b(?!\s*(?:[kmg]?bps|[kmg]?bit/s|baud)\b)",
    re.IGNORECASE,
)

_DIAGNOSTIC_LOG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"%[A-Z]+-\d-[A-Z0-9_]+"),
    re.compile(r"\bERR_[A-Z0-9_]+\b"),
    re.compile(r"\b(?:E|ERR|FAULT|ALM)-\d{2,5}\b", re.IGNORECASE),
    re.compile(
        r"\b(?:syslog|error\s+log|network\s+log|nhật\s+ký\s+lỗi|phân\s+tích\s+log|"
        r"trích\s+xuất\s+mã\s+lỗi)\b",
        re.IGNORECASE,
    ),
)

_CALC_INTENT_RE = re.compile(
    r"\b(?:tính\s+toán|tính\s+giá\s+trị|tính\s+được|quy\s+đổi|chuyển\s+đổi\s+đơn\s+vị|"
    r"kết\s+quả\s+tính|calculate|compute|convert\s+to)\b"
    r"|(?:^|[.!?;,:]|\bhãy)\s*tính\s+(?:thông\s+lượng|tốc\s+độ|thời\s+gian|độ\s+trễ|"
    r"áp\s+suất|điện\s+áp|dòng\s+điện|giá\s+trị|tổng|số|chu\s+kỳ|độ\s+sẵn\s+sàng|"
    r"lrc|crc|byte|bit)\b",
    re.IGNORECASE,
)

_QUANT_QUESTION_INTENT_RE = re.compile(
    r"\b(?:(?:là|bằng|cần|tốn|có|gồm|tạo|sinh)\s+(?:(?:thêm|bổ\s+sung|ra|"
    r"tối\s+thiểu|tối\s+đa|ít\s+nhất|nhiều\s+nhất|khoảng|tổng\s+cộng)\s+)?bao\s+nhiêu|"
    r"(?:mất|kéo\s+dài|tốn)\s+(?:khoảng\s+)?bao\s+lâu|"
    r"gấp\s+(?:bao\s+nhiêu|mấy)\s+lần|"
    r"how\s+long|how\s+many|at\s+(?:least|most)\s+how\s+many|minimum\s+number\s+of|"
    r"what\s+is\s+the\s+(?:total\s+)?"
    r"(?:time|delay|latency|duration|throughput|rate|cycle|temperature|value))\b",
    re.IGNORECASE,
)
_RATIO_CALC_INTENT_RE = re.compile(
    r"\b(?:bằng\s+bao\s+nhiêu\s+lần|gấp\s+(?:bao\s+nhiêu|mấy)\s+lần|"
    r"how\s+many\s+times\b)",
    re.IGNORECASE,
)
_SECTION_OR_TABLE_REF_RE = re.compile(
    r"§\s*\d+(?:\.\d+)*|\b(?:bảng|mục|hình)\s+\d+(?:\.\d+)*\b",
    re.IGNORECASE,
)
_WORD_NUM_DATA_UNIT_RE = re.compile(
    r"\b(?:một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)\s+"
    r"(?:byte|bit|octet|ký\s+tự|kênh|dây(?:\s+dẫn)?|đầu\s+nối|mối\s+hàn|lượt|xung|"
    r"khung|đoạn|bộ\s+lặp)\b",
    re.IGNORECASE,
)
_BARE_NUMBER_RE = re.compile(
    r"(?<![\w.§])(?:\d+(?:[.,]\d+)?)(?![\w.])"
)
_MULTI_OPTION_CALC_VERB_RE = re.compile(
    r"\b(?:cộng|tổng\s+suy\s+hao|suy\s+hao|tính\s+toán|tính\s+tổng|giảm\s+một\s+nửa|"
    r"bỏ\s+qua\s+dự\s+phòng)\b",
    re.IGNORECASE,
)
_MEASURED_ERROR_RATE_INTENT_RE = re.compile(
    r"\b(?:chọn|select|choose)\b[^.!?\n]{0,100}\b"
    r"(?:t[ỉỷ]\s+lệ\s+(?:bit\s+lỗi|lỗi\s+còn\s+lại)|bit\s+error\s+rate|residual\s+error\s+rate)\b",
    re.IGNORECASE,
)

_UNIT_CONVERSION_INTENT_RE = re.compile(
    r"\b(?:giá\s+trị\s+bằng|tương\s+đương|đổi\s+đơn\s+vị|quy\s+đổi|"
    r"equivalent\s+to|convert)\b",
    re.IGNORECASE,
)
_REFERENCE_LOOKUP_RE = re.compile(
    r"\b(?:theo|trong|tra)\b[^.!?\n]{0,80}\b"
    r"(?:bảng|mục\s+\d|giáo\s+trình|tài\s+liệu|tiêu\s+chuẩn)\b"
    r"|\b(?:according\s+to|refer\s+to)\s+(?:the\s+)?(?:table|section|standard)\b",
    re.IGNORECASE,
)
_SPEC_LIMIT_LOOKUP_RE = re.compile(
    r"\b(?:giới\s+hạn|mặc\s+định|định\s+mức|chiều\s+dài\s+tối\s+đa)\b", re.IGNORECASE
)

_PROBABILITY_COUNT_TOPIC = (
    r"(?:xác\s+suất|probability|độ\s+(?:sẵn\s+sàng|khả\s+dụng)|availability|"
    r"(?:số\s+)?tổ\s+hợp|combinations?|(?:số|đếm|bao\s+nhiêu)\s+(?:khe|cách)|"
    r"(?:number\s+of|how\s+many)\s+slots?)"
)
_PROBABILITY_COUNT_TOPIC_RE = re.compile(rf"\b{_PROBABILITY_COUNT_TOPIC}\b", re.IGNORECASE)
_PROBABILITY_COUNT_REQUEST_RE = re.compile(
    r"\b(?:bao\s+nhiêu|how\s+many|how\s+likely|what\s+is)\b"
    r"|(?:^|[.!?;:]|\bhãy)\s*(?:tính|xác\s+định|tìm|calculate|compute|determine|find)\b"
    rf"|(?:^|[.!?])\s*{_PROBABILITY_COUNT_TOPIC}\b[^.!?\n]{{0,160}}\?\s*$",
    re.IGNORECASE,
)
_PROBABILITY_COUNT_CONTEXT_RE = re.compile(
    rf"\b(?:(?:tính|calculate|compute)\s+(?:the\s+)?{_PROBABILITY_COUNT_TOPIC}|"
    r"lần\s+(?:(?:xung\s+đột|va\s+chạm)\s+)?thứ|"
    r"sau\s+(?:\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)\s+lần|"
    r"chọn\s+(?:trùng|cùng)|độc\s+lập|đồng\s+đều|ngẫu\s+nhiên|"
    r"chọn\b[^.!?\n]{0,60}\b(?:trong|từ)|"
    r"mtbf|mttr|thời\s+gian\s+(?:hoạt\s+động|ngừng|dừng)|"
    r"independent(?:ly)?|uniformly|random(?:ly)?|same\s+slot|"
    r"after(?:\s+\w+){1,4}\s+(?:collisions?|attempts?))\b",
    re.IGNORECASE,
)

_DATA_RATE_PATTERN = r"(?:[kmgt]i?)?(?:bits?|bytes?|b)(?:/s|ps)"
_DATA_SIZE_PATTERN = r"(?:[kmgt]i?)?(?:bits?|bytes?|b)"
_NUMBER_PATTERN = r"(?:\d{1,3}(?:[^\S\r\n]\d{3})+|\d+)(?:[.,]\d+)?"
_PROBABILITY_COUNT_OPTION_RE = re.compile(
    rf"(?<![\w./]){_NUMBER_PATTERN}\s*(?:%|/\s*\d+|e[+\-−]?\d+|"
    r"[×·]\s*10\s*(?:\^\s*[+\-−]?\d+|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))(?![\w/]|\.\d)"
    rf"|^\s*{_NUMBER_PATTERN}(?:\s+(?:khe|slots?|cách|tổ\s+hợp|combinations?))?\.?\s*$",
    re.IGNORECASE,
)
_NUM_UNIT_RE = re.compile(
    rf"(?<![\w.]){_NUMBER_PATTERN}[^\S\r\n]*(?:"
    rf"(?P<rate>{_DATA_RATE_PATTERN})|(?P<size>{_DATA_SIZE_PATTERN}|octets?)|"
    r"(?P<time>ns|[uµμm]s|s|sec|min|h|giây|phút|giờ)|(?P<frequency>[kmg]?hz)|"
    r"(?P<current>[uµμm]?a)|(?P<voltage>[uµμmk]?v)|(?P<pressure>kpa|mpa|pa|bar)|"
    r"(?P<power>[mk]?w)|(?P<speed>m/s)|(?P<length>mm|cm|km|m)|(?P<resistance>[km]?(?:ohms?|Ω))|"
    r"(?P<level>dbm?)|(?P<temperature>°[cf])|(?P<ratio>%)|"
    r"(?P<count>thanh\s+ghi|khung|trạm|địa\s+chỉ|mẫu|bức\s+điện|đoạn|bộ\s+lặp|"
    r"lượt|ký\s+tự|đầu\s+nối|mối\s+hàn|xung|"
    r"registers?|frames?|samples?|repeaters?|segments?|packets?))"
    r"(?![\w/])",
    re.IGNORECASE,
)
_DATA_UNIT_RE = re.compile(
    r"(?P<prefix>[kmgt]i?)?(?P<symbol>bits?|bytes?|octets?|b)(?:/s|ps)?", re.IGNORECASE
)
_ARITH_EXPR_RE = re.compile(
    rf"(?<![\w.]){_NUMBER_PATTERN}\s*(?:\*|×|÷|\^|/|\+)\s*{_NUMBER_PATTERN}\b"
)
_FORMULA_RE = re.compile(
    r"\b(?:công\s+thức|formula)\b[^.!?\n]{0,80}=\s*[^.!?\n]{0,80}[*/×÷+^]",
    re.IGNORECASE,
)


def _conversion_units(text: str) -> set[tuple[str, str]]:
    units = set()
    for match in _NUM_UNIT_RE.finditer(text):
        family = match.lastgroup
        if family is None or family in {"count", "ratio", "level"}:
            continue
        unit = match.group(family)
        data_unit = _DATA_UNIT_RE.fullmatch(unit) if family in {"size", "rate"} else None
        if data_unit:
            # Treat Mbps and Mbit/s alike without conflating the b and B symbols.
            prefix = (data_unit.group("prefix") or "").lower()
            symbol = data_unit.group("symbol")
            if len(symbol) > 1:
                symbol = "b" if symbol.lower().startswith("bit") else "B"
            unit = prefix + symbol
        units.add((family, unit))
    return units


def _count_bare_numeric_values(text: str) -> int:
    """Count standalone numeric values in ``text`` after stripping section/table numbers."""
    scrubbed = _SECTION_OR_TABLE_REF_RE.sub(" ", text)
    return len(_BARE_NUMBER_RE.findall(scrubbed))


def needs_textbook_reference_for_calc(question: QuestionInput) -> bool:
    """Return True when a calculation cites a textbook section/table without an inline formula."""
    text = normalize("NFC", question.question_text)
    if _FORMULA_RE.search(text):
        return False
    return bool(_REFERENCE_LOOKUP_RE.search(text) or _SECTION_OR_TABLE_REF_RE.search(text))


_STRUCTURED_TARGET_RE = re.compile(
    r"\b(?:chọn|xác định|tính|tìm|bao nhiêu|bao lâu|thứ mấy|chuỗi nào|"
    r"which|select|determine|calculate)\b", re.I,
)
_SEQUENCE_OPTION_RE = re.compile(r"^\s*\w+(?:\s*(?:→|->|⇒)\s*\w+)+\s*$")
_BINARY_ROW_RE = re.compile(r"(?<!\w)[01](?:[ \t]*[01]){4,}(?!\w)")
_TIMED_JOB_RE = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:[µμunm]?s|giây)\b[^\d\n;]{0,45}"
    r"\b(?:hạn|deadline)\b[^\d\n;]{0,20}\d+(?:[.,]\d+)?", re.I,
)


def _structured_calculation(text: str, options: list[str]) -> str | None:
    """Require concrete operands and a requested operation, even for tabular inputs."""
    if not _STRUCTURED_TARGET_RE.search(text):
        return None
    stem = text.lower()
    if _BINARY_ROW_RE.search(text) and (
        ("chẵn" in stem and "cột" in stem and "hàng" in stem)
        or ("hdlc" in stem and re.search(r"\b(?:nhồi|chèn|bỏ|tách)\b", stem))
        or ("phân xử" in stem and "bit" in stem)
    ):
        return "binary_modbus_decode"
    if (
        "modbus" in stem and "địa chỉ" in stem and "thanh ghi" in stem
        and re.search(r"\d+\s+(?:đến|tới)\s+\d+", stem)
        and sum(bool(_BYTE_SEQUENCE_RE.search(opt)) for opt in options) >= 2
    ):
        return "binary_modbus_decode"
    if (
        len(_TIMED_JOB_RE.findall(text)) >= 2
        and sum(bool(_SEQUENCE_OPTION_RE.fullmatch(opt)) for opt in options) >= 2
    ):
        return "schedule_calculation"
    if sum(bool(re.search(r"\d", opt)) for opt in options) < 2:
        return None
    if (
        re.search(r"\b(?:hàng đợi|bộ đệm|fifo|queue)\b", stem)
        and re.search(r"\b(?:nhịp|mô phỏng|lô|chu kỳ)\b", stem)
        and len(re.findall(r"(?<![\w.])\d+(?!\w|\.\d)", _SECTION_OR_TABLE_REF_RE.sub("", text)))
        >= 3
    ):
        return "queue_simulation"
    if len(_NUM_UNIT_RE.findall(text)) < 2:
        return None
    if (
        ("hiệu chuẩn" in stem or "điểm chuẩn" in stem) and "tuyến tính" in stem
        or "lấy mẫu" in stem and re.search(r"giới hạn|thỏa|đồng thời|tối đa", stem)
        or re.search(r"\bber\b", stem) and "bit lỗi" in stem
        or "khe" in stem and ("vòng quét" in stem or "lặp lại" in stem)
        or "phản hồi" in stem and re.search(r"đi và về|khứ hồi|hai chiều", stem)
        or "đồng bộ" in stem and "ppm" in stem
        or "thăm dò" in stem and "vòng quét" in stem
    ):
        return "numeric_unit_calculation"
    return None


# Compound units absent from the ordinary scalar parser. Keep these MC-specific:
# a denominator is part of one measurement, not another independent operand.
_MC_COMPOUND_UNIT_RE = re.compile(
    rf"(?<![\w.]){_NUMBER_PATTERN}\s*(?:"
    r"(?P<speed>k?m\s*/\s*(?:[µμunm]s|h))|"
    rf"(?P<rate>{_DATA_SIZE_PATTERN}\s*/\s*(?:[µμunm]s|giây))|"
    r"(?P<frequency>[km]?(?:bd|baud)|(?:nghìn\s+)?(?:ký\s+hiệu|symbols?|khung|frames?)"
    r"\s*/\s*(?:[µμunm]?s|giây))|"
    r"(?P<length>k?m\s*/\s*(?:đoạn|nhịp|chặng))|(?P<count>lần)|"
    rf"(?P<size>{_DATA_SIZE_PATTERN}\s*/\s*(?:khung|frame|ký\s+hiệu|symbol)))\b",
    re.I,
)
_MC_COUNT_ANSWER_RE = re.compile(
    rf"(?:^|[:=])\s*{_NUMBER_PATTERN}\s*(?:bộ|nhịp|chặng|điểm|thiết\s+bị)?\.?\s*$", re.I,
)
_MC_BIT_OPERATION_RE = re.compile(
    r"\b(?:bitmask|mask|mặt\s+nạ|dịch\s+(?:trái|phải)|shift|shr|shl|(?-i:AND|OR))\b", re.I,
)
_MC_RELATIONS = (
    {"length", "speed", "time"},
    {"size", "rate", "time"},
    {"size", "frequency", "rate"},
    {"current", "resistance", "voltage", "power"},
)


def _mc_quantities(text: str) -> Counter[str]:
    quantities = Counter(m.lastgroup for m in _MC_COMPOUND_UNIT_RE.finditer(text) if m.lastgroup)
    scalars = _MC_COMPOUND_UNIT_RE.sub(" ", text)
    quantities.update(m.lastgroup for m in _NUM_UNIT_RE.finditer(scalars) if m.lastgroup)
    return quantities


def _multi_choice_calculation(text: str, options: list[str]) -> str | None:
    """Infer a requested calculation from compatible inputs and option quantities."""
    if (
        _REFERENCE_LOOKUP_RE.search(text) or _SECTION_OR_TABLE_REF_RE.search(text)
        or re.search(
            r"\b(?:thông số (?:kỹ thuật|danh định)|mặc định|theo chuẩn\s+[a-z]+)\b", text, re.I,
        )
    ):
        return None
    if (
        _MC_BIT_OPERATION_RE.search(text)
        and any(pattern.search(text) for pattern in _BINARY_LITERAL_PATTERNS)
        and sum(any(p.search(opt) for p in _BINARY_LITERAL_PATTERNS) for opt in options) >= 2
    ):
        return "binary_modbus_decode"

    inputs = _mc_quantities(text)
    candidates: list[set[str]] = []
    for option in options:
        units = _mc_quantities(option)
        if _MC_COUNT_ANSWER_RE.search(option):
            units["count"] += 1
        if units:
            candidates.append(set(units))
    if len(candidates) < 2:
        return None

    stem = text.lower()
    outputs = set.union(*candidates)
    numeric = "numeric_unit_calculation"
    # A deadline or capacity alone is sufficient when the alternatives each
    # specify both operands (e.g. a payload and a bitrate per configuration).
    if inputs and re.search(r"\b(?:hạn|ngân sách|không quá|thỏa|đáp ứng|deadline)\b", stem):
        for dimensions in _MC_RELATIONS:
            target = dimensions.intersection(inputs)
            operands = dimensions - target
            if len(target) == 1 and sum(len(opt & operands) >= 2 for opt in candidates) >= 2:
                return numeric
    if "ratio" in outputs and _PROBABILITY_COUNT_CONTEXT_RE.search(text) and (
        inputs["ratio"] >= 2 or _ARITH_EXPR_RE.search(text)
        or (_PROBABILITY_COUNT_TOPIC_RE.search(text) and _count_bare_numeric_values(text) >= 2)
    ):
        return numeric
    if "ratio" in outputs and re.search(r"\b(?:t[ỉỷ] lệ|phần trăm|phản hồi)\b", stem):
        if inputs["count"] >= 2 or _ARITH_EXPR_RE.search(text):
            return numeric
    if inputs.total() < 2:
        return None
    if inputs["length"] >= 2:
        if "count" in outputs and re.search(r"\b(?:bộ lặp|tái tạo|đoạn|nhịp|chặng|nối)\b", stem):
            return numeric
        if "time" in outputs and re.search(r"\b(?:vận tốc|phản xạ|vọng|mỗi [µμunm]?s)\b", stem):
            return numeric
    if inputs["size"] and inputs["count"] and "rate" in outputs and "mỗi giây" in stem:
        return numeric
    if inputs["current"] and inputs["pressure"] and "ratio" in outputs:
        return numeric

    # Two independent operands and a third dimension to derive, e.g. bits
    # and bitrate yield duration, or current and resistance yield voltage.
    for dimensions in _MC_RELATIONS:
        known = dimensions.intersection(inputs)
        if len(known) >= 2 and (dimensions - known).intersection(outputs):
            return numeric
    if inputs["size"] and inputs["time"] and inputs["rate"] and "time" in outputs:
        return numeric
    return None


def _has_numeric_calc_intent(text: str, options: list[str]) -> bool:
    has_formula = bool(_ARITH_EXPR_RE.search(text) or _FORMULA_RE.search(text))
    # Loss/error counts are often stated as two populations, without an equation.
    if (
        re.search(r"\b(?:t[ỉỷ] lệ|phần trăm)\b", text, re.I)
        and re.search(
            rf"(?<!\w){_NUMBER_PATTERN}\s+(bit|khung|gói|bản tin)\s+(?:bị\s+)?(?:mất|lỗi)"
            rf"\s+(?:trên|trong)\s+(?:tổng\s+(?:số\s+)?)?{_NUMBER_PATTERN}\s+\1\b",
            text, re.I,
        )
        and sum(bool(re.fullmatch(r"\s*\d+(?:[.,]\d+)?\s*%\s*", opt)) for opt in options) >= 2
    ):
        return True
    # Scenario-based probability and counting can have no numeral in the stem.
    if (
        _PROBABILITY_COUNT_TOPIC_RE.search(text)
        and _PROBABILITY_COUNT_REQUEST_RE.search(text)
        and (has_formula or _PROBABILITY_COUNT_CONTEXT_RE.search(text))
        and sum(1 for opt in options if _PROBABILITY_COUNT_OPTION_RE.search(opt)) >= 2
    ):
        return True

    quantity_count = len(_NUM_UNIT_RE.findall(text))
    word_quantity_count = len(_WORD_NUM_DATA_UNIT_RE.findall(text))
    effective_qty = quantity_count + word_quantity_count
    if not has_formula and effective_qty == 0:
        if _RATIO_CALC_INTENT_RE.search(text) and _count_bare_numeric_values(text) >= 2:
            return True
        return False
    if _CALC_INTENT_RE.search(text):
        return True
    if not has_formula and effective_qty < 2 and _REFERENCE_LOOKUP_RE.search(text):
        return False
    if (
        not has_formula
        and _SPEC_LIMIT_LOOKUP_RE.search(text)
        and effective_qty == 1
        and not _UNIT_CONVERSION_INTENT_RE.search(text)
    ):
        return False
    if _QUANT_QUESTION_INTENT_RE.search(text) or (
        effective_qty >= 2 and _MEASURED_ERROR_RATE_INTENT_RE.search(text)
    ):
        return True
    # Multi-option quantitative evaluation (e.g. computing several numerical statements from stem)
    if (
        effective_qty >= 2
        and not _SPEC_LIMIT_LOOKUP_RE.search(text)
        and sum(1 for opt in options if _NUM_UNIT_RE.search(opt)) >= 2
        and _MULTI_OPTION_CALC_VERB_RE.search(text)
    ):
        return True
    stem_units = _conversion_units(text)
    if not stem_units:
        return False
    if _UNIT_CONVERSION_INTENT_RE.search(text):
        return True
    option_units = _conversion_units("\n".join(options))
    return any(
        len({unit for option_family, unit in option_units if option_family == family}) >= 2
        for family, _ in stem_units
    )


def has_deterministic_calc_trigger(
    question: QuestionInput, *, compound: bool = True,
) -> list[str]:
    """Return strong input-backed triggers that do not benefit from query reformulation."""
    text = normalize("NFC", question.question_text)
    options = [normalize("NFC", option.text) for option in question.options]
    reasons: list[str] = []
    has_ipv4 = _IPV4_LITERAL_RE.search(text)
    has_prefix = _CIDR_PREFIX_RE.search(text)
    network_intent = _NETWORK_CALC_INTENT_RE.search(text)
    if (has_ipv4 and has_prefix) or (
        (has_ipv4 or has_prefix) and network_intent and not _REFERENCE_LOOKUP_RE.search(text)
    ):
        reasons.append("network_ip_subnet")
    if _CRC_TOPIC_RE.search(text) and _CRC_OPERAND_RE.search(text):
        return [*reasons, "crc_polynomial_calculation"]
    binary_intent = _BINARY_CALC_INTENT_RE.search(text)
    has_stem_bin_literal = any(pattern.search(text) for pattern in _BINARY_LITERAL_PATTERNS)
    options_with_bin_literal = sum(
        1 for opt in options if any(pattern.search(opt) for pattern in _BINARY_LITERAL_PATTERNS)
    )
    if (
        (_BYTE_SEQUENCE_RE.search(text) and (binary_intent or _MODBUS_RE.search(text)))
        or (binary_intent and (has_stem_bin_literal or options_with_bin_literal >= 2))
    ):
        reasons.append("binary_modbus_decode")
    if compound and question.question_type != QuestionType.TRUE_FALSE:
        extra = compound_intent(text)
        if extra and extra not in reasons:
            reasons.append(extra)
    if _has_numeric_calc_intent(text, options) and "numeric_unit_calculation" not in reasons:
        reasons.append("numeric_unit_calculation")
    if not reasons and question.question_type != QuestionType.TRUE_FALSE:
        structured = _structured_calculation(text, options)
        if structured is None and question.question_type == QuestionType.MULTI_CHOICE:
            structured = _multi_choice_calculation(text, options)
        if structured:
            reasons.append(structured)
    return reasons


def classify_fast_path(
    question: QuestionInput,
    retrieval_resp: RetrievalResponse,
    *,
    mode: Literal["off", "auto"] = "auto",
    weak_evidence_threshold: float = 0.45,
    enable_tool_triggers: bool = True,
    compound: bool = True,
) -> FastPathDecision:
    """Deterministically route between ``fast_path_e04`` and ``agentic_e06`` (0 neural params)."""
    max_score = float(getattr(retrieval_resp, "max_rerank_score", 0.0) or 0.0)
    ev_count = len(getattr(retrieval_resp, "evidences", []) or [])

    if mode == "off":
        return FastPathDecision(
            question_id=question.question_id,
            mode="off",
            route="agentic_e06",
            reasons=["fast_path_disabled"],
            max_rerank_score=round(max_score, 6),
            evidence_count=ev_count,
            weak_evidence_threshold=weak_evidence_threshold,
        )

    tool_reasons: list[str] = []
    if enable_tool_triggers:
        calc_triggers = has_deterministic_calc_trigger(question, compound=compound)
        full_text = normalize(
            "NFC", "\n".join([question.question_text, *(opt.text for opt in question.options)])
        )
        tool_reasons.extend(
            f"tool_trigger:{reason}"
            for reason in calc_triggers
            if reason != "numeric_unit_calculation"
        )
        if any(pat.search(full_text) for pat in _DIAGNOSTIC_LOG_PATTERNS):
            tool_reasons.append("tool_trigger:diagnostic_error_log")
        if "numeric_unit_calculation" in calc_triggers:
            tool_reasons.append("tool_trigger:numeric_unit_calculation")

    reasons: list[str] = []
    if ev_count == 0:
        reasons.append("empty_step0_evidence")
    elif max_score < weak_evidence_threshold and (
        question.question_type != QuestionType.MULTI_CHOICE or bool(tool_reasons)
    ):
        reasons.append(f"weak_step0_evidence:{max_score:.3f}<{weak_evidence_threshold:.2f}")
    reasons.extend(tool_reasons)

    if reasons:
        return FastPathDecision(
            question_id=question.question_id,
            mode="auto",
            route="agentic_e06",
            reasons=reasons,
            max_rerank_score=round(max_score, 6),
            evidence_count=ev_count,
            weak_evidence_threshold=weak_evidence_threshold,
        )

    fast_reasons = (
        [f"multi_choice_theory_fast_path:{max_score:.3f}"]
        if (
            question.question_type == QuestionType.MULTI_CHOICE
            and max_score < weak_evidence_threshold
        )
        else ["strong_evidence_theory_question"]
    )
    return FastPathDecision(
        question_id=question.question_id,
        mode="auto",
        route="fast_path_e04",
        reasons=fast_reasons,
        max_rerank_score=round(max_score, 6),
        evidence_count=ev_count,
        weak_evidence_threshold=weak_evidence_threshold,
    )
