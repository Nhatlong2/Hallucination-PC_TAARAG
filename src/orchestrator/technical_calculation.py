"""Verify typed network, register and electrical readings against a P0 observation."""

from __future__ import annotations

import re
from decimal import Decimal
from ipaddress import IPv4Interface
from unicodedata import normalize

from src.contracts.models import AnswerLabel, QuestionInput, QuestionType
from src.orchestrator.verified_calculation import VerifiedPlan, scalar_plan
from src.tools.industrial import _BINARY_LEGACY_BYTE_SCALES, _UNIT_TABLE, crc16_modbus
from src.tools.unit_verification import convert_quantity

_NUMBER = r"\d{1,12}(?:[.,]\d{1,12})?"
_DISPLAY = rf"{_NUMBER}(?:[eE][+-]?\d{{1,2}})?"
_UNIT = "|".join(map(re.escape, sorted(_UNIT_TABLE, key=len, reverse=True)))
_MEASURE = re.compile(rf"(?<![\w.,+−-])({_NUMBER})\s*({_UNIT})(?![\w/])")
_OPTION = re.compile(rf"({_DISPLAY})\s*({_UNIT}|%)")
_BYTE_STREAM = re.compile(r"\b[0-9a-f]{2}(?: [0-9a-f]{2}){1,255}\b")
_HEX = r"0x[0-9a-f]{1,16}"


def _decimal(value: str) -> Decimal:
    return Decimal(value.replace(",", "."))


def _display(value: Decimal) -> str:
    return format(value.normalize(), "f")


def _labels(checks: dict[AnswerLabel, bool]) -> tuple[AnswerLabel, ...]:
    return tuple(sorted(label for label, correct in checks.items() if correct))


def _fields(
    q: QuestionInput, specs: dict[str, tuple[str, str]], *, single: str = "",
) -> dict[AnswerLabel, bool]:
    """A field name gives a claim its meaning. Never accept just a matching numeral."""
    checks = {}
    for option in q.options:
        text = " ".join(option.text.lower().replace("−", "-").split()).removesuffix(".")
        heading, separator, body = text.partition(":")
        if not separator:
            if q.question_type != QuestionType.SINGLE_CHOICE or not single:
                return {}
            heading, body = single, text
        spec = specs.get(heading.strip())
        if spec is None:
            return {}
        pattern, actual = spec
        if not re.fullmatch(pattern, body.strip()):
            return {}
        # A register may be displayed without leading zeroes. Byte order, on
        # the other hand, is part of a wire sequence and must match exactly.
        if re.fullmatch(_HEX, actual, re.I):
            checks[option.label] = int(body, 16) == int(actual, 16)
        elif re.fullmatch(r"-?\d+", actual):
            checks[option.label] = int(body) == int(actual)
        else:
            checks[option.label] = body.strip() == actual.lower()
    return checks


def _ipv4(
    q: QuestionInput, text: str, interfaces: tuple[IPv4Interface, ...],
) -> VerifiedPlan | None:
    if not interfaces or re.search(
        r"\b(?:chia|vlsm|dành riêng thêm|cấp phát thêm|đã cấp|đã dùng|còn lại|dự trữ)\b", text
    ):
        return None
    first = interfaces[0]
    network = first.network
    prefix = network.prefixlen
    if prefix > 30 or not re.search(r"\b(?:địa chỉ|subnet|mạng con|host)\b", text):
        return None
    if q.question_type == QuestionType.MULTI_CHOICE and "đúng" not in text:
        return None
    addr = r"(?:\d{1,3}\.){3}\d{1,3}"
    if len(interfaces) == 2:
        second = interfaces[1]
        if prefix != second.network.prefixlen:
            return None
        same = network == second.network
        spec = {
            "mạng của máy đầu": (rf"{addr}(?:/\d{{1,2}})?", str(network)),
            "mạng của máy thứ hai": (rf"{addr}(?:/\d{{1,2}})?", str(second.network)),
            "cùng mạng con": ("có|không", "có" if same else "không"),
        }
        if q.question_type == QuestionType.SINGLE_CHOICE and "mạng của máy đầu" not in text:
            return None
        checks = _fields(q, spec, single="mạng của máy đầu")
        # Network addresses with and without the supplied prefix are equivalent.
        for option in q.options:
            body = option.text.partition(":")[-1].strip().removesuffix(".")
            if option.label in checks and re.fullmatch(addr, body):
                net = second.network if "thứ hai" in option.text.lower() else network
                checks[option.label] = body == str(net.network_address)
        return VerifiedPlan(
            "ipv4_pair", "check_same_subnet",
            {"ip_a": str(first.ip), "ip_b": str(second.ip),
             "mask_a": f"/{prefix}", "mask_b": f"/{prefix}"},
            {"network_a": str(network), "network_b": str(second.network),
             "same_subnet_mutual": same}, _labels(checks),
            f"Hai mạng lần lượt là {network} và {second.network}. "
            f"Hai máy {'cùng' if same else 'khác'} mạng con.", checks,
        )
    if len(interfaces) != 1:
        return None
    single = ""
    if q.question_type == QuestionType.SINGLE_CHOICE:
        if re.search(r"bao nhiêu địa chỉ (?:gán được|có thể gán)", text):
            single = "gán được"
        elif re.search(r"địa chỉ quảng bá (?:của mạng con )?là gì", text):
            single = "quảng bá"
        else:
            return None
    base, broadcast = str(network.network_address), str(network.broadcast_address)
    usable = network.num_addresses - 2
    checks = _fields(q, {
        "địa chỉ mạng": (addr, base),
        "quảng bá": (addr, broadcast),
        "địa chỉ quảng bá": (addr, broadcast),
        "gán được": (r"\d{1,10} địa chỉ", f"{usable} địa chỉ"),
        "số host khả dụng": (r"\d{1,10}", str(usable)),
    }, single=single)
    capacity = any(re.match("gán được|số host", o.text.strip(), re.I) for o in q.options)
    return VerifiedPlan(
        "ipv4_capacity" if capacity else "ipv4_subnet", "calculate_subnet",
        {"cidr": str(first)},
        {"network_address": base, "broadcast_address": broadcast,
         "usable_hosts": usable, "prefix_length": prefix}, _labels(checks),
        f"Mạng {network}, quảng bá {broadcast}. Trừ hai địa chỉ biên còn "
        f"{network.num_addresses} − 2 = {usable} địa chỉ gán được.", checks,
    )


def _register(q: QuestionInput, text: str) -> VerifiedPlan | None:
    values = re.findall(rf"\b{_HEX}\b", text)
    widths = re.findall(r"\b(8|16|32|64)[ -]?bit\b", text)
    if not widths and "octet" in text:
        widths = ["8"]
    if (
        len(widths) != 1 or not values or text.count("0x") != len(values)
        or re.search(r"\b(?:đảo bit|phủ định|xor|or|đảo byte|dịch trái|số học)\b", text)
    ):
        return None
    width = int(widths[0])
    raw = int(values[0], 16)
    if raw >= 1 << width:
        return None
    if len(values) == 1 and "thập phân" in text and re.search(r"bù (?:hai|2)|\bsigned\b", text):
        if q.question_type == QuestionType.SINGLE_CHOICE and "thập phân có dấu" not in text:
            return None
        remainder = re.sub(rf"\b(?:{_HEX}|(?:8|16|32|64)[ -]?bit|bù 2)\b", " ", text)
        if re.search(
            r"\b(?:điện áp|nhiệt độ|dịch|t[ỉỷ] lệ|hệ số|nhân|chia|đổi byte|and)\b|\d", remainder
        ):
            return None
        signed = raw - (1 << width) if raw & (1 << (width - 1)) else raw
        checks = _fields(q, {
            "có dấu": (r"-?\d{1,20}", str(signed)),
            "không dấu": (r"-?\d{1,20}", str(raw)),
        }, single="có dấu")
        return VerifiedPlan(
            "signed_word", "convert_number_base",
            {"value": values[0], "from_base": 16, "bit_width": width, "signed": True},
            {"dec_unsigned": raw, "dec_signed": signed}, _labels(checks),
            f"{values[0]} có {width} bit. Không dấu là {raw}, đọc bù hai là {signed}.", checks,
        )
    if len(values) != 2 or width > 32 or not re.search(r"\band\b", text):
        return None
    mask = int(values[1], 16)
    if mask >= 1 << width or not re.search(r"(?:mặt nạ(?: lọc bit)?|mask) " + values[1], text):
        return None
    masked = f"0x{raw & mask:0{width//4}X}"
    specs = {"sau and": (_HEX, masked)}
    detail = f"{values[0]} AND {values[1]} = {masked}."
    if "dịch" in text or q.question_type == QuestionType.MULTI_CHOICE:
        if q.question_type != QuestionType.MULTI_CHOICE:
            return None
        shift = re.search(r"dịch phải (?:logic )?(\d{1,2}) bit trên (?:giá trị|số) gốc", text)
        if not shift or int(shift[1]) >= width:
            return None
        shifted = f"0x{raw >> int(shift[1]):0{width//4}X}"
        specs["sau dịch phải"] = (_HEX, shifted)
        detail += f" Dịch phải {shift[1]} bit riêng trên giá trị gốc được {shifted}."
    checks = _fields(q, specs, single="sau and")
    return VerifiedPlan(
        "mask_and_shift", "bitwise_calculator",
        {"operation": "AND", "operand_a": values[0], "operand_b": values[1], "bit_width": width},
        {"result_dec": raw & mask, "result_hex": masked}, _labels(checks), detail, checks,
    )


def _modbus(q: QuestionInput, text: str) -> VerifiedPlan | None:
    streams = _BYTE_STREAM.findall(text)
    if len(streams) != 1 or re.search(
        r"đã gồm|đã có|gồm cả|byte thiếu|byte bị mất|\?\?|đã kèm|bao gồm cả|bao gồm crc", text
    ):
        return None
    payload = bytes.fromhex(streams[0])
    wire = streams[0].upper()
    if "tcp" in text and "thanh ghi" in text:
        if (
            len(payload) < 11 or payload[2:4] != b"\x00\x00"
            or int.from_bytes(payload[4:6], "big") != len(payload) - 6
            or payload[7] not in (3, 4) or payload[8] != len(payload) - 9 or payload[8] % 2
            or "yêu cầu" in text or "byte thấp trước" in text
        ):
            return None
        regs = [int.from_bytes(payload[i:i+2], "big") for i in range(9, len(payload), 2)]
        if q.question_type == QuestionType.SINGLE_CHOICE and "thanh ghi đầu" not in text:
            return None
        hex_regs = [f"0x{v:04X}" for v in regs]
        specs = {"thanh ghi đầu": (_HEX, hex_regs[0]), "thanh ghi đầu tiên": (_HEX, hex_regs[0])}
        if len(regs) >= 2:
            specs["thanh ghi thứ hai"] = (_HEX, hex_regs[1])
        checks = _fields(q, specs, single="thanh ghi đầu")
        fields = {
            "transaction_id": int.from_bytes(payload[:2], "big"), "protocol_id": 0,
            "mbap_length": len(payload) - 6, "mbap_length_valid": True,
            "raw_fc_hex": f"0x{payload[7]:02X}", "pdu_data_hex": payload[8:].hex(" ").upper(),
            "inferred_direction": "response", "byte_count": payload[8],
            "register_values": regs, "register_values_hex": hex_regs,
        }
        return VerifiedPlan(
            "tcp_registers", "modbus_decoder",
            {"frame_hex": wire, "mode": "tcp", "direction": "response"},
            {"parsed_fields": fields, "function_code": payload[7], "is_exception": False},
            _labels(checks), f"Ghép từng cặp byte cao trước, thấp sau. "
            f"Các thanh ghi theo thứ tự là {', '.join(hex_regs[:2])}.", checks,
        )
    if "ascii" in text and "lrc" in text and "crc" not in text:
        operation = "LRC_MODBUS"
        value = (-sum(payload)) % 256
        code = f"0x{value:02X}"
        checks = _fields(q, {
            "lrc hex": (r"0x[0-9a-f]{2}", code),
            "lrc thập phân": (r"\d{1,3}", str(value)),
        }, single="lrc hex")
        detail = f"LRC = (−{sum(payload)}) mod 256 = {value} = {code}."
    elif "rtu" in text and "crc" in text and "lrc" not in text:
        if not re.search(r"thứ tự|hai byte crc|byte truyền", text):
            return None
        operation = "CRC16_MODBUS"
        value = crc16_modbus(payload)
        code = f"0x{value:04X}"
        transmitted = value.to_bytes(2, "little").hex(" ").upper()
        checks = _fields(q, {
            "giá trị crc-16": (r"0x[0-9a-f]{4}", code),
            "hai byte truyền": (r"[0-9a-f]{2} [0-9a-f]{2}", transmitted),
        }, single="hai byte truyền")
        detail = f"CRC-16 Modbus = {code}. Gửi byte thấp trước, được {transmitted}."
    else:
        return None
    return VerifiedPlan(
        "modbus_checksum", "bitwise_calculator", {"operation": operation, "hex_bytes": wire},
        {"result_dec": value, "result_hex": code}, _labels(checks), detail, checks,
    )


def _readings(
    q: QuestionInput, specs: dict[str, tuple[Decimal, str]], primary: str,
) -> dict[AnswerLabel, bool]:
    checks = {}
    for option in q.options:
        field, sep, body = option.text.partition(":")
        if not sep:
            if q.question_type != QuestionType.SINGLE_CHOICE:
                return {}
            field, body = primary, option.text
        spec = specs.get(field.strip().lower())
        match = _OPTION.fullmatch(body.strip())
        if spec is None or not match:
            return {}
        value, unit = spec
        measured = _decimal(match[1])
        target = value if match[2] == unit else convert_quantity(value, unit, match[2])
        if target is None:
            return {}
        checks[option.label] = measured == target
    return checks


def _resistor(q: QuestionInput, text: str) -> VerifiedPlan | None:
    currents = re.findall(rf"(?<![\w.,−-])({_NUMBER})\s*(mA|A)\b", text)
    loads = re.findall(rf"(?<![\w.,−-])({_NUMBER})\s*(k?Ω|ohm)\b", text)
    if len(currents) != 1 or len(loads) != 1 or len(re.findall(_NUMBER, text)) != 2 or re.search(
        r"nối tiếp|song song|xoay chiều|hệ số|hai điện trở|tụ điện|cuộn cảm|[−-] *\d", text, re.I
    ):
        return None
    current = _decimal(currents[0][0]) / (1000 if currents[0][1] == "mA" else 1)
    resistance = _decimal(loads[0][0]) * (1000 if loads[0][1] == "kΩ" else 1)
    if not resistance:
        return None
    voltage = current * resistance
    power = current * voltage
    asks_voltage = "điện áp" in text.lower()
    asks_power = "công suất" in text.lower()
    if q.question_type == QuestionType.SINGLE_CHOICE:
        if asks_voltage == asks_power:
            return None
    elif not (asks_voltage and asks_power):
        return None
    readings = {"điện áp": (voltage, "V"), "công suất": (power, "W")}
    checks = _readings(q, readings, "điện áp" if asks_voltage else "công suất")
    exponent = 1 if asks_voltage else 2
    return scalar_plan(
        "ohmic_load", f"{_display(current)}**{exponent}*{_display(resistance)}",
        float(voltage if asks_voltage else power), _labels(checks),
        f"I = {_display(current)} A. U = I × R = {_display(voltage)} V. "
        f"P = U × I = {_display(power)} W.", checks=checks,
    )


def _sensor(q: QuestionInput, text: str) -> VerifiedPlan | None:
    if (
        not re.search(r"áp suất|cảm biến|tuyến tính", text)
        or len(re.findall(_NUMBER, text)) != 5
        or re.search(r"phi tuyến|căn bậc|bình phương|sai số|độ lệch|đảo chiều", text)
    ):
        return None
    # Both endpoints may be given as paired measurements or separate ranges.
    span = r"(?:[–—-]|đến|tới|và)"
    text = re.sub(rf"({_NUMBER})\s*{span}\s*({_NUMBER})\s*(ma|bar)\b", r"\1 \3 \2 \3", text)
    points = re.findall(rf"(?<![\w.,−-])({_NUMBER})\s*(ma|bar)\b", text)
    units = [u for _, u in points]
    if units == ["ma", "bar", "ma", "bar", "ma"]:
        low, start, high, end, reading = (_decimal(v) for v, _ in points)
    elif units == ["ma", "ma", "bar", "bar", "ma"]:
        low, high, start, end, reading = (_decimal(v) for v, _ in points)
    elif units == ["bar", "bar", "ma", "ma", "ma"]:
        start, end, low, high, reading = (_decimal(v) for v, _ in points)
    elif units == ["ma", "ma", "ma", "bar", "bar"] and re.search(
        r"(?:đang|đọc được|đo được) \d", text
    ):
        reading, low, high, start, end = (_decimal(v) for v, _ in points)
    else:
        return None
    if not (low < high and low <= reading <= high and start < end):
        return None
    if (low, high) != (4, 20) and "tuyến tính" not in text:
        return None
    fraction = (reading - low) / (high - low)
    pressure = start + fraction * (end - start)
    if q.question_type == QuestionType.MULTI_CHOICE and "toàn thang" not in text:
        return None
    checks = _readings(q, {
        "áp suất": (pressure, "bar"),
        "phần toàn thang": (fraction * 100, "%"),
    }, "áp suất")
    return scalar_plan(
        "linear_transmitter", f"{start}+({reading}-{low})*({end}-{start})/({high}-{low})",
        float(pressure), _labels(checks),
        f"Tỉ lệ ({reading} − {low})/({high} − {low}) = {_display(fraction*100)}%. "
        f"Áp suất = {start} + {_display(fraction)} × ({end} − {start}) = {_display(pressure)} bar.",
        checks=checks,
    )


def _conversion(q: QuestionInput, text: str) -> VerifiedPlan | None:
    if not re.search(
        r"quy đổi|đổi sang|tương đương|cùng (?:dung lượng|thời gian|tốc độ)|"
        r"đơn vị đích|đổi theo|theo hai biểu diễn|theo \S+ là bao nhiêu", text, re.I
    ) or re.search(
        r"nhị phân cũ|legacy|1024|gấp|chia|nhân|một nửa|tổng|hiệu |làm tròn|"
        r"(?:tiền tố|bội số|hệ) nhị phân|binary prefix|[%+×]|[−-] *\d", text, re.I
    ):
        return None
    quantities = _MEASURE.findall(text)
    if len(quantities) != 1 or re.search(r"\d\s+\d{3}\b", text):
        return None
    number, source = quantities[0]
    value = _decimal(number)
    checks = {}
    conversions = {}
    for option in q.options:
        pair = _OPTION.fullmatch(option.text.strip())
        if not pair:
            return None
        target = pair[2]
        converted = convert_quantity(value, source, target)
        if converted is None:
            return None
        conversions[target] = float(converted)
        # Numerical options may be rendered with ten significant digits.
        checks[option.label] = _decimal(pair[1]) in (converted, Decimal(f"{converted:.10g}"))
    if any(u.removesuffix("/s") in _BINARY_LEGACY_BYTE_SCALES for u in (source, *conversions)):
        if not re.search(r"\bSI(?:/IEC)?\b|bội thập phân|tiền tố thập phân", text, re.I):
            return None
    primary, *extra = conversions
    detail = ", ".join(f"{v:.10g} {unit}" for unit, v in conversions.items())
    return VerifiedPlan(
        "direct_conversion", "unit_converter",
        {"value": float(value), "from_unit": source, "to_unit": primary,
         "additional_to_units": extra, "prefix_standard": "si_iec"},
        {"conversions": conversions, "from_unit": source, "to_unit": primary,
         "converted_value": conversions[primary], "prefix_standard": "si_iec"},
        _labels(checks), f"Đổi theo SI/IEC, {_display(value)} {source} tương đương {detail}.",
        checks,
    )


def build_technical_plan(
    question: QuestionInput, *, interfaces: tuple[IPv4Interface, ...] = (),
) -> VerifiedPlan | None:
    """Bind roles, dimensions and units before a tool can authorize any choice."""
    text = " ".join(normalize("NFC", question.question_text).split())
    lower = text.lower()
    if question.question_type == QuestionType.TRUE_FALSE or re.search(
        r"\b(?:sai|ngoại trừ|không (?:đúng|phải|bằng|tương đương|hợp lệ)|"
        r"lớn hơn|nhỏ hơn|tối đa|tối thiểu|ít nhất|nhiều nhất|"
        r"cộng|trừ|tăng|giảm|gấp|thay đổi|bớt|sau khi thay)\b|[<>≤≥≠]", lower
    ):
        return None
    if interfaces:
        plan = _ipv4(question, lower, interfaces)
    elif "modbus" in lower or ("ascii" in lower and "lrc" in lower):
        plan = _modbus(question, lower)
    elif "0x" in lower:
        plan = _register(question, lower)
    elif "bar" in lower and "mA" in text:
        if re.search(r"\d\s*(?:MA|ma|Ma)\b", text):
            return None
        plan = _sensor(question, lower)
    elif "Ω" in text or "ohm" in text:
        plan = _resistor(question, text)
    else:
        plan = _conversion(question, text)
    return plan if plan and plan.covers(question) else None
