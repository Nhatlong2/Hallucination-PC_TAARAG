"""Deterministic P0 Network Tools: ``TL-005``, ``TL-006``, ``TL-007``, ``TL-009`` (M4-T01).

Implements ``docs/TOOL_CALLING_SPEC.md §3`` using Python's standard library
(``ipaddress``, ``json``) with **0 neural parameters** and strict conformance to
frozen schemas in ``src/tools/schemas.py``:
- ``CalculateSubnetTool`` (``TL-005``): IPv4 CIDR / (IP, Netmask) subnet math including
  RFC 3021 ``/31`` (2 usable hosts) and ``/32`` (1 usable host), rejecting non-contiguous
  or wildcard masks with ``ERR_INVALID_ARGS``.
- ``CheckSameSubnetTool`` (``TL-006``): Asymmetric subnet visibility check between two
  IPv4 endpoints (common PLC <-> HMI misconfiguration).
- ``ValidateIPAddressTool`` (``TL-007``): Safe IPv4/IPv6 validation, category
  classification (RFC 1918, APIPA ``169.254.0.0/16``, loopback, multicast, public), and
  Network ID / Broadcast host-usability detection.
- ``LookupProtocolTool`` (``TL-009``): Normalized static protocol/port lookup backed by
  ``data/static/protocols.json`` (IANA/IEEE/IEC), toggleable per ``OQ-05``.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
from pathlib import Path
from typing import Any

from src.tools.base import BaseTool, ToolErrorCode, ToolExecutionError
from src.tools.schemas import (
    CalculateSubnetInput,
    CalculateSubnetOutput,
    CheckSameSubnetInput,
    CheckSameSubnetOutput,
    LookupProtocolInput,
    LookupProtocolOutput,
    ValidateIPAddressInput,
    ValidateIPAddressOutput,
)

DEFAULT_PROTOCOLS_PATH = Path(__file__).resolve().parents[2] / "data" / "static" / "protocols.json"

_RFC1918_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
)
_APIPA_NETWORK = ipaddress.IPv4Network("169.254.0.0/16")
_CGNAT_NETWORK = ipaddress.IPv4Network("100.64.0.0/10")

_ALIAS_NORM_RE = re.compile(r"[^a-z0-9]+")


def _parse_strict_ipv4_address(raw: str, *, field_name: str) -> ipaddress.IPv4Address:
    """Parse a strict IPv4 address string or raise ``ERR_INVALID_ARGS``."""
    cleaned = raw.strip()
    try:
        return ipaddress.IPv4Address(cleaned)
    except ValueError as exc:
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            f"Invalid IPv4 address for {field_name!r}: {raw!r} ({exc})",
        ) from exc


def _parse_strict_ipv4_prefix(mask_str: str, *, field_name: str = "netmask") -> int:
    """Parse a prefix length (``/26``, ``26``) or contiguous dotted-quad IPv4 subnet mask.

    Explicitly rejects non-contiguous masks (e.g. ``255.255.1.0``) AND inverted host/wildcard
    masks (e.g. ``0.0.0.255``) that ``ipaddress.IPv4Network`` would otherwise accept silently.
    """
    cleaned = mask_str.strip()
    if not cleaned:
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            f"Empty {field_name!r} value.",
        )

    prefix_candidate = cleaned[1:] if cleaned.startswith("/") else cleaned
    if prefix_candidate.isdigit():
        prefix = int(prefix_candidate)
        if 0 <= prefix <= 32:
            return prefix
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            f"IPv4 prefix length out of range [0, 32] for {field_name!r}: {mask_str!r}",
        )

    # Dotted-quad subnet mask: verify valid IPv4 octets AND contiguous leading 1-bits
    try:
        mask_addr = ipaddress.IPv4Address(cleaned)
    except ValueError as exc:
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            f"Invalid IPv4 {field_name!r}: {mask_str!r} ({exc})",
        ) from exc

    mask_int = int(mask_addr)
    inv = (~mask_int) & 0xFFFFFFFF
    # A valid contiguous netmask has leading 1s followed by trailing 0s <=> inv is 2^k - 1
    if (inv & (inv + 1)) != 0:
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            f"Non-contiguous or invalid IPv4 subnet mask for {field_name!r}: {mask_str!r}",
        )
    return mask_int.bit_count()


def _parse_ipv4_interface_strict(
    *,
    cidr: str | None,
    ip: str | None,
    netmask: str | None,
) -> ipaddress.IPv4Interface:
    """Resolve either ``cidr`` or ``(ip, netmask)`` into a validated ``IPv4Interface``."""
    if cidr is not None and cidr.strip():
        raw_cidr = cidr.strip()
        if "/" not in raw_cidr:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"CIDR notation must include '/prefix' or '/netmask': {raw_cidr!r}",
            )
        ip_part, mask_part = raw_cidr.split("/", 1)
        addr = _parse_strict_ipv4_address(ip_part, field_name="cidr")
        prefix = _parse_strict_ipv4_prefix(mask_part, field_name="cidr")
        return ipaddress.IPv4Interface(f"{addr}/{prefix}")

    if ip is not None and ip.strip() and netmask is not None and netmask.strip():
        addr = _parse_strict_ipv4_address(ip, field_name="ip")
        prefix = _parse_strict_ipv4_prefix(netmask, field_name="netmask")
        return ipaddress.IPv4Interface(f"{addr}/{prefix}")

    raise ToolExecutionError(
        ToolErrorCode.ERR_INVALID_ARGS,
        "Provide either 'cidr' or both 'ip' and 'netmask'.",
    )


def _normalize_protocol_key(name: str) -> str:
    return _ALIAS_NORM_RE.sub("", name.strip().lower())


class CalculateSubnetTool(BaseTool):
    """``TL-005 calculate_subnet``: deterministic IPv4 subnet calculator (0 neural params)."""

    tool_id = "TL-005"
    name = "calculate_subnet"
    priority = "P0"
    description = (
        "Tính toán chính xác mọi thông số mạng con IPv4 từ ký hiệu CIDR hoặc cặp IP + "
        "Subnet Mask (địa chỉ mạng, broadcast, dải host khả dụng, wildcard mask, /31, /32)."
    )
    timeout_s = 1.0
    input_model = CalculateSubnetInput
    output_model = CalculateSubnetOutput
    is_stub = False

    def execute(self, validated_input: CalculateSubnetInput) -> CalculateSubnetOutput:
        iface = _parse_ipv4_interface_strict(
            cidr=validated_input.cidr,
            ip=validated_input.ip,
            netmask=validated_input.netmask,
        )
        net = iface.network
        prefix = int(net.prefixlen)
        total_addresses = int(net.num_addresses)

        if prefix == 32:
            usable_hosts = 1
            first_usable = str(net.network_address)
            last_usable = str(net.network_address)
        elif prefix == 31:
            # RFC 3021: point-to-point /31 links use both addresses as host endpoints
            usable_hosts = 2
            first_usable = str(net.network_address)
            last_usable = str(net.broadcast_address)
        else:
            usable_hosts = max(0, total_addresses - 2)
            first_usable = str(net.network_address + 1)
            last_usable = str(net.broadcast_address - 1)

        return CalculateSubnetOutput(
            network_address=str(net.network_address),
            broadcast_address=str(net.broadcast_address),
            netmask=str(net.netmask),
            wildcard_mask=str(net.hostmask),
            prefix_length=prefix,
            total_addresses=total_addresses,
            usable_hosts=usable_hosts,
            first_usable_ip=first_usable,
            last_usable_ip=last_usable,
            is_private=bool(net.is_private),
            input_ip=str(iface.ip),
            input_is_network_address=bool(iface.ip == net.network_address),
        )


class CheckSameSubnetTool(BaseTool):
    """``TL-006 check_same_subnet``: symmetric & asymmetric IPv4 subnet membership check."""

    tool_id = "TL-006"
    name = "check_same_subnet"
    priority = "P0"
    description = (
        "Kiểm tra hai địa chỉ IPv4 có nằm trong cùng một mạng con hay không, phát hiện lỗi "
        "cấu hình subnet mask bất đối xứng giữa hai thiết bị (ví dụ PLC và HMI)."
    )
    timeout_s = 1.0
    input_model = CheckSameSubnetInput
    output_model = CheckSameSubnetOutput
    is_stub = False

    def execute(self, validated_input: CheckSameSubnetInput) -> CheckSameSubnetOutput:
        addr_a = _parse_strict_ipv4_address(validated_input.ip_a, field_name="ip_a")
        addr_b = _parse_strict_ipv4_address(validated_input.ip_b, field_name="ip_b")
        prefix_a = _parse_strict_ipv4_prefix(validated_input.mask_a, field_name="mask_a")
        raw_mask_b = (
            validated_input.mask_b
            if validated_input.mask_b is not None and validated_input.mask_b.strip()
            else validated_input.mask_a
        )
        prefix_b = _parse_strict_ipv4_prefix(raw_mask_b, field_name="mask_b")

        net_a = ipaddress.IPv4Network(f"{addr_a}/{prefix_a}", strict=False)
        net_b = ipaddress.IPv4Network(f"{addr_b}/{prefix_b}", strict=False)

        a_sees_b = addr_b in net_a
        b_sees_a = addr_a in net_b
        mutual = bool(a_sees_b and b_sees_a)

        return CheckSameSubnetOutput(
            same_subnet_mutual=mutual,
            a_sees_b_local=bool(a_sees_b),
            b_sees_a_local=bool(b_sees_a),
            network_a=str(net_a),
            network_b=str(net_b),
        )


def _classify_ipv4(addr: ipaddress.IPv4Address) -> tuple[str, str]:
    if addr.is_unspecified:
        return "unspecified", "Địa chỉ không xác định 0.0.0.0 (RFC 1122)."
    if addr == ipaddress.IPv4Address("255.255.255.255"):
        return "limited_broadcast", "Địa chỉ Limited Broadcast 255.255.255.255."
    if addr.is_loopback:
        return "loopback", "Địa chỉ Loopback nội bộ (127.0.0.0/8)."
    if addr in _APIPA_NETWORK:
        return (
            "link_local_apipa",
            "Địa chỉ APIPA (169.254.0.0/16), thường xuất hiện khi thiết bị không nhận được "
            "IP từ máy chủ DHCP.",
        )
    if addr.is_multicast:
        return "multicast", "Địa chỉ Multicast lớp D (224.0.0.0/4)."
    if any(addr in priv for priv in _RFC1918_NETWORKS):
        return "private_rfc1918", "Địa chỉ nội bộ Private theo chuẩn RFC 1918."
    if addr in _CGNAT_NETWORK:
        return "cgnat_rfc6598", "Địa chỉ không gian chia sẻ CGNAT (100.64.0.0/10, RFC 6598)."
    if addr.is_reserved:
        return "reserved", "Địa chỉ dành riêng (Reserved / Experimental)."
    return "public", "Địa chỉ IPv4 công cộng (Public / Global unicast)."


def _classify_ipv6(addr: ipaddress.IPv6Address) -> tuple[str, str]:
    if addr.is_unspecified:
        return "unspecified", "Địa chỉ IPv6 không xác định (::)."
    if addr.is_loopback:
        return "loopback", "Địa chỉ IPv6 Loopback (::1)."
    if addr.is_link_local:
        return "link_local", "Địa chỉ IPv6 Link-Local (fe80::/10)."
    if addr.is_multicast:
        return "multicast", "Địa chỉ IPv6 Multicast (ff00::/8)."
    if addr.is_private:
        return "private_ula", "Địa chỉ IPv6 nội bộ Unique Local (fc00::/7)."
    if addr.is_reserved:
        return "reserved", "Địa chỉ IPv6 dành riêng (Reserved)."
    return "public", "Địa chỉ IPv6 công cộng (Global unicast)."


class ValidateIPAddressTool(BaseTool):
    """``TL-007 validate_ip_address``: non-throwing IPv4/IPv6 validator & classifier."""

    tool_id = "TL-007"
    name = "validate_ip_address"
    priority = "P0"
    description = (
        "Kiểm tra tính hợp lệ và phân loại địa chỉ IPv4/IPv6 (Private RFC 1918, Loopback, "
        "APIPA 169.254.0.0/16, Multicast, Public) và kiểm tra trùng Network ID/Broadcast."
    )
    timeout_s = 1.0
    input_model = ValidateIPAddressInput
    output_model = ValidateIPAddressOutput
    is_stub = False

    def execute(self, validated_input: ValidateIPAddressInput) -> ValidateIPAddressOutput:
        raw = validated_input.address.strip()
        try:
            addr = ipaddress.ip_address(raw)
        except ValueError as exc:
            return ValidateIPAddressOutput(
                is_valid=False,
                version=None,
                category="invalid",
                is_usable_host_in_prefix=None,
                notes=f"Địa chỉ IP không hợp lệ ({exc}).",
            )

        prefix = validated_input.prefix_length
        if isinstance(addr, ipaddress.IPv4Address):
            category, base_note = _classify_ipv4(addr)
            usable: bool | None = None
            note_parts = [base_note]

            if prefix is not None:
                if prefix > 32:
                    raise ToolExecutionError(
                        ToolErrorCode.ERR_INVALID_ARGS,
                        f"IPv4 prefix_length must be in [0, 32], got {prefix}.",
                    )
                net = ipaddress.IPv4Network(f"{addr}/{prefix}", strict=False)
                if addr.is_multicast or addr.is_unspecified or category == "limited_broadcast":
                    usable = False
                    note_parts.append(
                        f"Không thể gán làm địa chỉ host đơn (unicast) trong /{prefix}."
                    )
                elif prefix in (31, 32):
                    usable = True
                    note_parts.append(
                        f"Khả dụng làm địa chỉ điểm/host hợp lệ trong mạng {net} "
                        "(RFC 3021 /31 hoặc /32)."
                    )
                elif addr == net.network_address:
                    usable = False
                    note_parts.append(
                        f"Trùng Network ID ({net.network_address}) của mạng {net}, "
                        "không thể gán cho host."
                    )
                elif addr == net.broadcast_address:
                    usable = False
                    note_parts.append(
                        f"Trùng địa chỉ Broadcast ({net.broadcast_address}) của mạng {net}, "
                        "không thể gán cho host."
                    )
                else:
                    usable = True
                    note_parts.append(f"Là địa chỉ host khả dụng trong mạng {net}.")

            return ValidateIPAddressOutput(
                is_valid=True,
                version=4,
                category=category,
                is_usable_host_in_prefix=usable,
                notes=" ".join(note_parts),
            )

        # IPv6 address
        category, base_note = _classify_ipv6(addr)
        usable_v6: bool | None = None
        note_parts = [base_note]
        if prefix is not None:
            net_v6 = ipaddress.IPv6Network(f"{addr}/{prefix}", strict=False)
            usable_v6 = not (addr.is_multicast or addr.is_unspecified)
            note_parts.append(f"Mạng IPv6 tương ứng: {net_v6}.")

        return ValidateIPAddressOutput(
            is_valid=True,
            version=6,
            category=category,
            is_usable_host_in_prefix=usable_v6,
            notes=" ".join(note_parts),
        )


class LookupProtocolTool(BaseTool):
    """``TL-009 lookup_protocol``: normalized IANA/IEEE/IEC static protocol lookup."""

    tool_id = "TL-009"
    name = "lookup_protocol"
    priority = "P0"
    description = (
        "Tra cứu bảng thông số chuẩn hóa IANA/IEEE/IEC (tầng OSI, cổng TCP/UDP mặc định, "
        "môi trường vật lý, cơ chế truy nhập) cho giao thức mạng & công nghiệp."
    )
    timeout_s = 2.0
    input_model = LookupProtocolInput
    output_model = LookupProtocolOutput
    is_stub = False

    def __init__(
        self,
        *,
        static_table_path: Path | str | None = None,
        static_table_enabled: bool | None = None,
    ) -> None:
        self.static_table_path = (
            Path(static_table_path) if static_table_path is not None else DEFAULT_PROTOCOLS_PATH
        )
        if static_table_enabled is None:
            env_flag = os.environ.get("PC_TAARAG_STATIC_PROTOCOL_TABLE", "1").strip().lower()
            self.static_table_enabled = env_flag not in {"0", "false", "no", "off"}
        else:
            self.static_table_enabled = bool(static_table_enabled)

        self._by_name: dict[str, dict[str, Any]] = {}
        self._by_port: dict[int, dict[str, Any]] = {}
        if self.static_table_enabled:
            self._load_catalog()

    def _load_catalog(self) -> None:
        if not self.static_table_path.is_file():
            raise FileNotFoundError(
                f"Static protocol reference table not found: {self.static_table_path}"
            )
        raw = json.loads(self.static_table_path.read_text(encoding="utf-8"))
        entries = raw.get("protocols", [])
        for entry in entries:
            canonical = str(entry["protocol"])
            keys = [canonical, *(str(a) for a in entry.get("aliases", []))]
            for k in keys:
                norm = _normalize_protocol_key(k)
                if norm:
                    self._by_name[norm] = entry
            for port in entry.get("port_numbers", []):
                self._by_port[int(port)] = entry

    @staticmethod
    def _to_output(entry: dict[str, Any]) -> LookupProtocolOutput:
        return LookupProtocolOutput(
            protocol=str(entry["protocol"]),
            osi_layers=[str(x) for x in entry.get("osi_layers", [])],
            default_ports=[str(x) for x in entry.get("default_ports", [])],
            physical_medium=str(entry.get("physical_medium", "")),
            access_method=str(entry.get("access_method", "")),
            source_provenance=str(entry["source_provenance"]),
        )

    def execute(self, validated_input: LookupProtocolInput) -> LookupProtocolOutput:
        if not self.static_table_enabled:
            raise ToolExecutionError(
                ToolErrorCode.ERR_SERVICE_UNAVAILABLE,
                "Static protocol lookup table is disabled by configuration (OQ-05).",
            )

        name_entry: dict[str, Any] | None = None
        port_entry: dict[str, Any] | None = None

        if validated_input.protocol_name is not None and validated_input.protocol_name.strip():
            norm_query = _normalize_protocol_key(validated_input.protocol_name)
            name_entry = self._by_name.get(norm_query)
            if name_entry is None:
                # Try prefix/substring fallback only if unique exact substring match exists
                candidates = [
                    entry
                    for key, entry in self._by_name.items()
                    if norm_query and (norm_query == key)
                ]
                if len(candidates) == 1:
                    name_entry = candidates[0]

        if validated_input.port_number is not None:
            port_entry = self._by_port.get(int(validated_input.port_number))

        chosen = name_entry or port_entry
        if chosen is None:
            query_desc = (
                f"protocol_name={validated_input.protocol_name!r}, "
                f"port_number={validated_input.port_number!r}"
            )
            raise ToolExecutionError(
                ToolErrorCode.ERR_NOT_FOUND,
                f"Protocol/port not found in static reference catalog ({query_desc}).",
            )
        return self._to_output(chosen)


def create_network_tools(
    *,
    static_table_path: Path | str | None = None,
    static_table_enabled: bool | None = None,
) -> list[BaseTool]:
    """Instantiate all 4 deterministic P0 network tools (TL-005..TL-007, TL-009)."""
    return [
        CalculateSubnetTool(),
        CheckSameSubnetTool(),
        ValidateIPAddressTool(),
        LookupProtocolTool(
            static_table_path=static_table_path,
            static_table_enabled=static_table_enabled,
        ),
    ]
