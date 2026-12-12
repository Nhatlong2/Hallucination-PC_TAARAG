"""Conditional P1/P2 Diagnostic Log & Error-Code Tools (M6-T01 — 0 Neural Parameters).

Implements ``docs/TOOL_CALLING_SPEC.md §5`` with strictly linear-time ReDoS-safe regular
expressions (no nested quantifiers, bounded input length <= 4,000 chars):
- ``TL-016 analyze_error_log`` (P1): severity counts, detected codes, root first error line,
  and suspected subsystems.
- ``TL-017 extract_error_codes`` (P1): normalized ordered deduplicated extraction of Cisco
  syslog codes (``%LINK-3-UPDOWN``), ``ERR_*`` constants, Hex codes (``0x80C3``), Siemens/PLC
  diagnostic codes, and HTTP/Modbus error codes.
- ``TL-018 analyze_network_log`` (P2): IPv4/MAC extraction, network anomaly classification,
  and suspected root OSI layer identification.
"""

from __future__ import annotations

import ipaddress
import re

from src.tools.base import BaseTool
from src.tools.schemas import (
    AnalyzeErrorLogInput,
    AnalyzeErrorLogOutput,
    AnalyzeNetworkLogInput,
    AnalyzeNetworkLogOutput,
    ExtractErrorCodesInput,
    ExtractErrorCodesOutput,
)

# All regexes below are strictly linear-time (no catastrophic backtracking / nested quantifiers)
_COMBINED_CODE_RE = re.compile(
    r"(?P<cisco>%[A-Z0-9_]{2,24}-[0-7]-[A-Z0-9_]{2,32})"
    r"|(?P<err_const>\bERR_[A-Z0-9_]{2,32}\b)"
    r"|(?P<hex>\b0[xX][0-9A-Fa-f]{2,16}\b)"
    r"|(?P<plc_block>\b(?:OB|SFB|SFC)\d{1,4}\b)"
    r"|(?P<http>\bHTTP\s+[45]\d{2}\b)"
)

_SEVERITY_RE = re.compile(
    r"\b(CRITICAL|FATAL|ERROR|ERR|WARNING|WARN|INFO)\b",
    flags=re.IGNORECASE,
)
_BRACKET_SUBSYSTEM_RE = re.compile(r"\[([A-Za-z][A-Za-z0-9_.-]{1,31})\]")
_KNOWN_SUBSYSTEM_RE = re.compile(
    r"\b(MODBUS(?:_RTU|_TCP)?|PROFIBUS|PROFINET|SCADA|PLC|OPC[-_]?UA|ETHERNET|SWITCH|ROUTER|"
    r"DHCP|DNS|ARP|STP|TCP|UDP|CAN(?:OPEN)?|RS-?485|KERNEL)\b",
    flags=re.IGNORECASE,
)

_IPV4_CANDIDATE_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_MAC_COLON_RE = re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b")
_MAC_CISCO_RE = re.compile(r"\b(?:[0-9A-Fa-f]{4}\.){2}[0-9A-Fa-f]{4}\b")

# Ordered from lowest OSI layer (L1/L2) up to Application (L7) so root physical/link faults win
_NETWORK_ANOMALY_RULES: tuple[tuple[str, str, int, re.Pattern[str]], ...] = (
    (
        "HIGH_CRC_ERRORS",
        "Layer 1/2 (Physical / Data Link)",
        1,
        re.compile(r"\b(?:crc|fcs)(?:\s+error|\s+errors|\s+fail|\s*[:=])|\d+\s+crc\b", re.I),
    ),
    (
        "RUNTS_OR_GIANTS",
        "Layer 1/2 (Physical / Data Link)",
        1,
        re.compile(r"\b(?:runts|giants|frame\s+error|input\s+errors)\b", re.I),
    ),
    (
        "DUPLEX_MISMATCH",
        "Layer 1/2 (Physical / Data Link)",
        1,
        re.compile(r"\bduplex\s+mismatch\b", re.I),
    ),
    (
        "LINK_FLAP",
        "Layer 1/2 (Physical / Data Link)",
        1,
        re.compile(r"%LINK-\d-UPDOWN|\blink\s+(?:down|flap)\b", re.I),
    ),
    (
        "ARP_CONFLICT",
        "Layer 2 (Data Link)",
        2,
        re.compile(r"\barp\s+(?:conflict|duplicate|spoof)|\bduplicate\s+ip\b", re.I),
    ),
    (
        "STP_TOPOLOGY_CHANGE",
        "Layer 2 (Data Link)",
        2,
        re.compile(r"\bstp\s+topology\s+change|\btcn\s+received|\bspanning-tree\s+block", re.I),
    ),
    (
        "TTL_EXCEEDED",
        "Layer 3 (Network)",
        3,
        re.compile(r"\bttl\s+exceeded|\btime\s+to\s+live\s+exceeded\b", re.I),
    ),
    (
        "NO_ROUTE_TO_HOST",
        "Layer 3 (Network)",
        3,
        re.compile(
            r"\bno\s+route\s+to\s+host|\bnetwork\s+unreachable|\bhost\s+unreachable\b",
            re.I,
        ),
    ),
    (
        "TCP_RST",
        "Layer 4 (Transport)",
        4,
        re.compile(r"\btcp\s+rst\b|\bconnection\s+reset\s+by\s+peer\b", re.I),
    ),
    (
        "TCP_RETRANSMISSION",
        "Layer 4 (Transport)",
        4,
        re.compile(r"\btcp\s+retransmission|\bretransmit\b", re.I),
    ),
    (
        "DHCP_FAILURE",
        "Layer 7 (Application)",
        7,
        re.compile(r"\bdhcp\s+(?:nak|timeout|failed|discover\s+timeout)\b", re.I),
    ),
    (
        "DNS_FAILURE",
        "Layer 7 (Application)",
        7,
        re.compile(r"\bdns\s+(?:timeout|nxdomain|servfail|resolution\s+failed)\b", re.I),
    ),
    (
        "MODBUS_TIMEOUT",
        "Layer 7 (Application)",
        7,
        re.compile(r"\bmodbus[^\n]{0,40}\btimeout\b|\bslave\s+\d+\s+timeout\b", re.I),
    ),
)


def extract_normalized_error_codes(text: str) -> list[str]:
    """Extract and deduplicate technical error codes preserving first-appearance order."""
    seen: set[str] = set()
    codes: list[str] = []
    for match in _COMBINED_CODE_RE.finditer(text):
        raw = match.group(0).strip()
        if match.group("hex"):
            normalized = "0x" + raw[2:].upper()
        elif match.group("http"):
            normalized = " ".join(raw.upper().split())
        else:
            normalized = raw.upper()
        if normalized not in seen:
            seen.add(normalized)
            codes.append(normalized)
    return codes


class ExtractErrorCodesTool(BaseTool):
    """``TL-017 extract_error_codes``: ReDoS-safe normalized error-code extractor (P1)."""

    tool_id = "TL-017"
    name = "extract_error_codes"
    priority = "P1"
    description = (
        "Trích xuất danh sách chuẩn hóa và khử trùng lặp mọi mã lỗi kỹ thuật "
        "(Cisco %FACILITY-SEV-MNEMONIC, ERR_*, Hex 0x..., PLC OB/SFB, HTTP 4xx/5xx)."
    )
    timeout_s = 1.5
    input_model = ExtractErrorCodesInput
    output_model = ExtractErrorCodesOutput
    is_stub = False

    def execute(self, validated_input: ExtractErrorCodesInput) -> ExtractErrorCodesOutput:
        codes = extract_normalized_error_codes(validated_input.text)
        return ExtractErrorCodesOutput(codes=codes, count=len(codes))


class AnalyzeErrorLogTool(BaseTool):
    """``TL-016 analyze_error_log``: structured industrial/PLC/OS error log analyzer (P1)."""

    tool_id = "TL-016"
    name = "analyze_error_log"
    priority = "P1"
    description = (
        "Phân tích có cấu trúc log lỗi hệ thống/PLC/OS: thống kê mức độ nghiêm trọng, "
        "trích mã lỗi, dòng lỗi gốc đầu tiên và module/subsystem nghi ngờ."
    )
    timeout_s = 2.0
    input_model = AnalyzeErrorLogInput
    output_model = AnalyzeErrorLogOutput
    is_stub = False

    def execute(self, validated_input: AnalyzeErrorLogInput) -> AnalyzeErrorLogOutput:
        severity_counts: dict[str, int] = {}
        first_error_line: str | None = None
        subsystems: list[str] = []
        seen_subsystems: set[str] = set()

        for raw_line in validated_input.log_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            sev_match = _SEVERITY_RE.search(line)
            if sev_match:
                raw_sev = sev_match.group(1).upper()
                if raw_sev in {"CRITICAL", "FATAL"}:
                    canonical_sev = "CRITICAL"
                elif raw_sev in {"ERROR", "ERR"}:
                    canonical_sev = "ERROR"
                elif raw_sev in {"WARNING", "WARN"}:
                    canonical_sev = "WARN"
                else:
                    canonical_sev = "INFO"
                severity_counts[canonical_sev] = severity_counts.get(canonical_sev, 0) + 1
                if first_error_line is None and canonical_sev in {"CRITICAL", "ERROR"}:
                    first_error_line = line

            for bracket_m in _BRACKET_SUBSYSTEM_RE.finditer(line):
                sub = bracket_m.group(1).upper()
                if sub not in seen_subsystems:
                    seen_subsystems.add(sub)
                    subsystems.append(sub)

            for known_m in _KNOWN_SUBSYSTEM_RE.finditer(line):
                sub = known_m.group(1).upper()
                if sub not in seen_subsystems:
                    seen_subsystems.add(sub)
                    subsystems.append(sub)

        detected_codes = extract_normalized_error_codes(validated_input.log_text)
        return AnalyzeErrorLogOutput(
            severity_counts=severity_counts,
            detected_codes=detected_codes,
            first_error_line=first_error_line,
            suspected_subsystems=subsystems,
        )


class AnalyzeNetworkLogTool(BaseTool):
    """``TL-018 analyze_network_log``: ReDoS-safe network anomaly & OSI layer analyzer (P2)."""

    tool_id = "TL-018"
    name = "analyze_network_log"
    priority = "P2"
    description = (
        "Phân tích bất thường trong log mạng (CRC/FCS, duplex mismatch, ARP conflict, "
        "STP topology change, TCP RST/retransmission, DHCP/DNS) và phân loại tầng OSI nghi ngờ."
    )
    timeout_s = 2.5
    input_model = AnalyzeNetworkLogInput
    output_model = AnalyzeNetworkLogOutput
    is_stub = False

    def execute(self, validated_input: AnalyzeNetworkLogInput) -> AnalyzeNetworkLogOutput:
        text = validated_input.log_text

        ips_found: list[str] = []
        seen_ips: set[str] = set()
        for ip_match in _IPV4_CANDIDATE_RE.finditer(text):
            cand = ip_match.group(0)
            try:
                normalized_ip = str(ipaddress.IPv4Address(cand))
            except ValueError:
                continue
            if normalized_ip not in seen_ips:
                seen_ips.add(normalized_ip)
                ips_found.append(normalized_ip)

        macs_found: list[str] = []
        seen_macs: set[str] = set()
        for mac_re in (_MAC_COLON_RE, _MAC_CISCO_RE):
            for mac_match in mac_re.finditer(text):
                mac_norm = mac_match.group(0).lower()
                if mac_norm not in seen_macs:
                    seen_macs.add(mac_norm)
                    macs_found.append(mac_norm)

        anomalies: list[str] = []
        best_layer_rank: int | None = None
        best_layer_label = "Unknown / No Network Anomaly Detected"

        for anomaly_name, layer_label, layer_rank, pattern in _NETWORK_ANOMALY_RULES:
            if pattern.search(text):
                anomalies.append(anomaly_name)
                if best_layer_rank is None or layer_rank < best_layer_rank:
                    best_layer_rank = layer_rank
                    best_layer_label = layer_label

        return AnalyzeNetworkLogOutput(
            ips_found=ips_found,
            macs_found=macs_found,
            anomalies=anomalies,
            suspected_osi_layer=best_layer_label,
        )


def create_diagnostic_tools(*, include_p2: bool = False) -> list[BaseTool]:
    """Instantiate conditional diagnostic tools (P1 ``TL-016..017`` + optional P2 ``TL-018``)."""
    tools: list[BaseTool] = [
        AnalyzeErrorLogTool(),
        ExtractErrorCodesTool(),
    ]
    if include_p2:
        tools.append(AnalyzeNetworkLogTool())
    return tools
