"""Deterministic P0 Industrial & Modbus Tools: ``TL-010``, ``TL-011``, ``TL-012``, ``TL-015``.

Implements ``docs/TOOL_CALLING_SPEC.md §4`` (``M4-T02``) in 100% pure Python stdlib
with **0 neural parameters** and exact schema parity with ``src/tools/schemas.py``:
- ``crc16_modbus``: shared standard Modbus RTU CRC-16 (init ``0xFFFF``, poly ``0xA001``).
- ``ConvertNumberBaseTool`` (``TL-010``): BIN/OCT/DEC/HEX & two's-complement conversion.
- ``BitwiseCalculatorTool`` (``TL-011``): ``AND``, ``OR``, ``XOR``, ``NOT``, ``SHL``,
  ``SHR``, ``GET_BIT``, parity, Modbus CRC/LRC and general polynomial CRC over GF(2).
- ``ModbusDecoderTool`` (``TL-012``): Modbus RTU (with CRC-16 check) & Modbus/TCP
  (MBAP header + PDU) frame decoder covering FC 01-06, 15, 16 & exceptions ``0x01``-``0x0B``.
- ``UnitConverterTool`` (``TL-015``): ``Decimal``-based batch conversions across 9 physical
  dimensions with case-sensitive units and SI/IEC or legacy byte prefixes.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal
from typing import Any

from src.tools.base import BaseTool, ToolErrorCode, ToolExecutionError
from src.tools.hms_formulas.error_control import DIN_19_244_GENERATOR
from src.tools.schemas import (
    BitwiseCalculatorInput,
    BitwiseCalculatorOutput,
    ConvertNumberBaseInput,
    ConvertNumberBaseOutput,
    ModbusDecoderInput,
    ModbusDecoderOutput,
    UnitConverterInput,
    UnitConverterOutput,
)

# ---------------------------------------------------------------------------
# Shared Modbus CRC-16 & Hex Byte Parsing
# ---------------------------------------------------------------------------

MODBUS_FUNCTION_NAMES: dict[int, str] = {
    1: "Read Coils",
    2: "Read Discrete Inputs",
    3: "Read Holding Registers",
    4: "Read Input Registers",
    5: "Write Single Coil",
    6: "Write Single Register",
    7: "Read Exception Status",
    8: "Diagnostics",
    15: "Write Multiple Coils",
    16: "Write Multiple Registers",
    22: "Mask Write Register",
    23: "Read/Write Multiple Registers",
    43: "Encapsulated Interface Transport",
}

MODBUS_EXCEPTION_MEANINGS: dict[int, str] = {
    1: "Illegal Function",
    2: "Illegal Data Address",
    3: "Illegal Data Value",
    4: "Server Device Failure",
    5: "Acknowledge",
    6: "Server Device Busy",
    7: "Negative Acknowledge",
    8: "Memory Parity Error",
    10: "Gateway Path Unavailable",
    11: "Gateway Target Device Failed to Respond",
}

_HEX_CLEAN_RE = re.compile(r"[\s,:\-_]+")


def crc16_modbus(data: bytes) -> int:
    """Compute standard Modbus RTU CRC-16 (init ``0xFFFF``, reflected poly ``0xA001``).

    Standard verification vector:
    ``crc16_modbus(bytes.fromhex("01 03 00 00 00 02")) == 0x0BC4``
    (transmitted on the RTU wire Low-Byte first as ``C4 0B``).
    """
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x0001:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFFFF


def parse_hex_bytes(raw_hex: str, *, field_name: str = "hex_bytes", min_bytes: int = 1) -> bytes:
    """Parse a hex byte string (supporting spaces, ``0x`` prefixes, colons/commas)."""
    if not raw_hex or not raw_hex.strip():
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            f"Field {field_name!r} must not be empty.",
        )

    # Allow both space-separated '0x01 0x03' tokens and compact '0x0103' / '0103'
    tokens = [tok for tok in _HEX_CLEAN_RE.split(raw_hex.strip()) if tok]
    cleaned_parts: list[str] = []
    for tok in tokens:
        if tok.lower().startswith("0x"):
            tok = tok[2:]
        if not tok:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Malformed hex token in {field_name!r}: {raw_hex!r}",
            )
        cleaned_parts.append(tok)

    hex_str = "".join(cleaned_parts)
    if len(hex_str) % 2 != 0:
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            f"Hex string in {field_name!r} must have an even number of hex digits "
            f"(got {len(hex_str)} digits).",
        )
    try:
        payload = bytes.fromhex(hex_str)
    except ValueError as exc:
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            f"Invalid hexadecimal characters in {field_name!r}: {raw_hex!r} ({exc})",
        ) from exc

    if len(payload) < min_bytes:
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            f"Field {field_name!r} requires at least {min_bytes} bytes, got {len(payload)}.",
        )
    return payload


def _parse_int_literal(raw: str, *, field_name: str) -> int:
    """Parse an integer operand accepting decimal, ``0x`` hex, ``0b`` bin, or ``0o`` oct."""
    cleaned = re.sub(r"[\s_]+", "", raw.strip())
    if not cleaned:
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            f"Empty numeric operand for {field_name!r}.",
        )
    try:
        return int(cleaned, 0)
    except ValueError as exc:
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            f"Invalid integer literal for {field_name!r}: {raw!r} ({exc})",
        ) from exc


# ---------------------------------------------------------------------------
# TL-010: convert_number_base
# ---------------------------------------------------------------------------

_BASE_PREFIXES: dict[int, tuple[str, ...]] = {
    2: ("0b", "0B"),
    8: ("0o", "0O"),
    10: (),
    16: ("0x", "0X"),
}


class ConvertNumberBaseTool(BaseTool):
    """``TL-010 convert_number_base``: BIN/OCT/DEC/HEX & two's-complement PLC registers."""

    tool_id = "TL-010"
    name = "convert_number_base"
    priority = "P0"
    description = (
        "Chuyển đổi chính xác số nguyên không dấu/có dấu bù 2 (8/16/32/64-bit) giữa "
        "các hệ cơ số BIN (2), OCT (8), DEC (10), HEX (16)."
    )
    timeout_s = 1.0
    input_model = ConvertNumberBaseInput
    output_model = ConvertNumberBaseOutput
    is_stub = False

    def execute(self, validated_input: ConvertNumberBaseInput) -> ConvertNumberBaseOutput:
        base = int(validated_input.from_base)
        compact = re.sub(r"[\s_]+", "", validated_input.value.strip())
        if not compact:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                "Input 'value' must not be blank.",
            )

        sign = 1
        body = compact
        if body[0] in ("+", "-"):
            sign = -1 if body[0] == "-" else 1
            body = body[1:]

        if not body:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Input value {validated_input.value!r} contains no digits.",
            )

        # Strip optional prefix ONLY if consistent with from_base
        expected_prefixes = _BASE_PREFIXES[base]
        for pref in expected_prefixes:
            if body.startswith(pref):
                body = body[len(pref) :]
                break
        else:
            # Reject mismatched explicit prefix (e.g. '0x10' passed with from_base=10)
            if len(body) >= 2 and body[:2].lower() in ("0x", "0b", "0o"):
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Prefix {body[:2]!r} does not match from_base={base}.",
                )

        if not body:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Input value {validated_input.value!r} has prefix without digits.",
            )

        try:
            magnitude = int(body, base)
        except ValueError as exc:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Invalid digit(s) in {validated_input.value!r} for base {base}.",
            ) from exc

        raw_val = sign * magnitude
        bit_width = validated_input.bit_width

        if raw_val < 0:
            if bit_width is None:
                # Choose smallest standard width able to encode raw_val in two's complement
                for cand_w in (8, 16, 32, 64):
                    if -(1 << (cand_w - 1)) <= raw_val <= (1 << (cand_w - 1)) - 1:
                        bit_width = cand_w
                        break
                if bit_width is None:
                    raise ToolExecutionError(
                        ToolErrorCode.ERR_INVALID_ARGS,
                        f"Signed value {raw_val} exceeds 64-bit two's-complement range.",
                    )
            else:
                min_s = -(1 << (bit_width - 1))
                max_s = (1 << (bit_width - 1)) - 1
                if not (min_s <= raw_val <= max_s):
                    raise ToolExecutionError(
                        ToolErrorCode.ERR_INVALID_ARGS,
                        f"Signed value {raw_val} out of range [{min_s}, {max_s}] "
                        f"for {bit_width}-bit width.",
                    )
            unsigned_val = raw_val & ((1 << bit_width) - 1)
            signed_val: int | None = raw_val
        else:
            max_w = bit_width if bit_width is not None else 64
            max_u = (1 << max_w) - 1
            if raw_val > max_u:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Value {validated_input.value!r} ({raw_val}) exceeds {max_w}-bit "
                    f"unsigned limit ({max_u}).",
                )
            unsigned_val = raw_val
            if validated_input.signed:
                eff_w = bit_width
                if eff_w is None:
                    for cand_w in (8, 16, 32, 64):
                        if unsigned_val < (1 << cand_w):
                            eff_w = cand_w
                            break
                    eff_w = eff_w or 64
                signed_val = (
                    unsigned_val - (1 << eff_w)
                    if unsigned_val >= (1 << (eff_w - 1))
                    else unsigned_val
                )
            else:
                signed_val = None

        if bit_width is not None:
            bin_str = format(unsigned_val, f"0{bit_width}b")
            hex_str = f"0x{format(unsigned_val, f'0{bit_width // 4}X')}"
        else:
            bin_str = format(unsigned_val, "b")
            hex_str = f"0x{unsigned_val:X}"
        oct_str = format(unsigned_val, "o")

        return ConvertNumberBaseOutput(
            bin=bin_str,
            oct=oct_str,
            dec_unsigned=unsigned_val,
            dec_signed=signed_val,
            hex=hex_str,
        )


# ---------------------------------------------------------------------------
# TL-011: bitwise_calculator
# ---------------------------------------------------------------------------

_MAX_CRC_DATA_BITS = 4096
_MAX_CRC_DEGREE = 64
_MAX_POLYNOMIAL_CHARS = 512
_SUPER_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_CRC_TERM = re.compile(
    r"[xX](?:\s*(?:(?:\^|\*\*)\s*([0-9]{1,2})|([⁰¹²³⁴⁵⁶⁷⁸⁹]{1,2})))?"
)


def _crc_invalid(message: str) -> ToolExecutionError:
    return ToolExecutionError(ToolErrorCode.ERR_INVALID_ARGS, message)


def normalize_binary_string(value: str) -> str:
    """Read a binary string with optional 0b prefix and grouping spaces, retaining zeros."""
    # Bound the raw text before allocating a second copy, even for whitespace-only inputs.
    if not isinstance(value, str) or len(value) > 2 * _MAX_CRC_DATA_BITS + 2:
        raise _crc_invalid("Expected a bounded binary string.")
    bits = value.strip()
    if bits.startswith(("0b", "0B")):
        bits = bits[2:]
    bits = "".join(bits.split())
    if len(bits) > _MAX_CRC_DATA_BITS or not re.fullmatch("[01]+", bits):
        raise _crc_invalid(f"Expected 1 to {_MAX_CRC_DATA_BITS} binary digits.")
    return bits


def _validate_generator(bits: str) -> str:
    if not (2 <= len(bits) <= _MAX_CRC_DEGREE + 1 and bits[0] == bits[-1] == "1"):
        raise _crc_invalid(
            f"Generator must start and end in 1 with degree 1 to {_MAX_CRC_DEGREE}."
        )
    return bits


def parse_generator_polynomial(value: str) -> str:
    """Parse a sum of monomials in GF(2)[x] and return MSB-first generator bits."""
    if not isinstance(value, str) or len(value) > _MAX_POLYNOMIAL_CHARS:
        raise _crc_invalid(f"Expected a polynomial of at most {_MAX_POLYNOMIAL_CHARS} characters.")
    expression = re.sub(r"^\s*[gG]\s*\(\s*[xX]\s*\)\s*=", "", value)
    polynomial = 0
    for term in expression.split("+"):
        term = term.strip()
        if term == "1":
            degree = 0
        else:
            match = _CRC_TERM.fullmatch(term)
            if match is None:
                raise _crc_invalid("Expected a sum of 1, x or x raised to a nonnegative integer.")
            digits = match[1] or match[2] or "1"
            degree = int(digits.translate(_SUPER_DIGITS))
            if degree > _MAX_CRC_DEGREE:
                raise _crc_invalid(f"CRC exponent exceeds {_MAX_CRC_DEGREE}.")
        # Equal terms cancel pairwise over GF(2).
        polynomial ^= 1 << degree
    return _validate_generator(format(polynomial, "b"))


def resolve_crc_generator(generator_bits: str | None, generator_polynomial: str | None) -> str:
    """Reject missing or conflicting generators instead of guessing a CRC variant."""
    bits = None
    if generator_bits is not None:
        bits = _validate_generator(normalize_binary_string(generator_bits))
    if generator_polynomial is not None:
        parsed = parse_generator_polynomial(generator_polynomial)
        if bits is not None and parsed != bits:
            raise _crc_invalid("generator_bits and generator_polynomial disagree.")
        return parsed
    if bits is None:
        raise _crc_invalid("CRC_POLYNOMIAL requires generator_bits or generator_polynomial.")
    return bits


def gf2_polynomial_remainder(dividend: int, divisor: int) -> int:
    """Bounded MSB-first polynomial division. Each XOR clears the highest remaining bit."""
    if (
        type(dividend) is not int
        or type(divisor) is not int
        or dividend < 0
        or divisor <= 1
        or dividend.bit_length() > _MAX_CRC_DATA_BITS + _MAX_CRC_DEGREE
        or divisor.bit_length() > _MAX_CRC_DEGREE + 1
    ):
        raise _crc_invalid("Invalid GF(2) division operands.")
    width = divisor.bit_length()
    while dividend.bit_length() >= width:
        dividend ^= divisor << (dividend.bit_length() - width)
    return dividend


def calculate_crc_polynomial(
    data_bits: str,
    generator_bits: str | None = None,
    generator_polynomial: str | None = None,
    preset: str | None = None,
) -> BitwiseCalculatorOutput:
    """Systematic textbook CRC, no reflection, zero initialization and zero final XOR."""
    data = normalize_binary_string(data_bits)
    if preset is not None:
        if preset != "DIN_19_244":
            raise _crc_invalid("Unknown CRC preset.")
        if generator_bits is not None and normalize_binary_string(generator_bits) != DIN_19_244_GENERATOR:
            raise _crc_invalid("generator_bits and preset disagree.")
        generator_bits = DIN_19_244_GENERATOR
    generator = resolve_crc_generator(generator_bits, generator_polynomial)
    degree = len(generator) - 1
    divisor = int(generator, 2)
    remainder = gf2_polynomial_remainder(int(data, 2) << degree, divisor)
    bits = format(remainder, f"0{degree}b")
    codeword = data + bits
    check = gf2_polynomial_remainder(int(codeword, 2), divisor)
    if check:
        raise ToolExecutionError(ToolErrorCode.ERR_COMPUTATION_ERROR, "CRC verification failed.")

    # Avoid replicating long messages inside the human-readable trace.
    details = f"CRC GF(2): G={generator}, r={degree}, R={bits}."
    if len(data) <= 64:
        details = f"CRC GF(2): I={data}, G={generator}, r={degree}, R={bits}, codeword={codeword}."
    steps = [
        f"Đa thức sinh G={generator} có bậc {degree}. Nối {degree} bit 0 vào dữ liệu.",
        f"Chia theo modulo 2 cho G, lấy phần dư R={bits}.",
        f"Ghép R sau dữ liệu và kiểm tra lại. Phần dư bằng {check}.",
    ]
    if len(data) > degree and data.endswith("0" * degree):
        pad_note = (
            f"Lưu ý: công cụ tự động nối thêm {degree} bit 0 vào data_bits; "
            f"nếu đầu vào đã nối sẵn {degree} bit 0 trước đó hãy gọi lại với chuỗi gốc I chưa nối 0."
        )
        details = f"{details} {pad_note}"
        steps.append(pad_note)
    return BitwiseCalculatorOutput(
        result_dec=remainder,
        result_hex=f"0x{remainder:X}",
        result_bin=bits,
        remainder_bits=bits,
        generator_bits=generator,
        polynomial_degree=degree,
        codeword=codeword,
        verification_remainder=format(check, f"0{degree}b"),
        verification_passed=check == 0,
        details=details,
        source_page="75" if generator == DIN_19_244_GENERATOR else "74",
        steps=steps,
    )


class BitwiseCalculatorTool(BaseTool):
    """TL-011 bitwise operations, UART parity, polynomial CRC and Modbus checksums."""

    tool_id = "TL-011"
    name = "bitwise_calculator"
    priority = "P0"
    description = (
        "Phép toán bit và parity UART. Dùng hex_bytes cho CRC16_MODBUS (RTU, trả byte Lo-Hi) "
        "và LRC_MODBUS (ASCII). CRC_POLYNOMIAL dùng data_bits và một trong các trường "
        "generator_bits, generator_polynomial hoặc preset='DIN_19_244', trả remainder_bits và codeword. "
        "Dùng EXTRACT_FIELD (high_bit, low_bit, b0=LSB) để trích trường bit liên tiếp. "
        "Đổi số có dấu mã bù hai bằng convert_number_base."
    )
    timeout_s = 1.0
    input_model = BitwiseCalculatorInput
    output_model = BitwiseCalculatorOutput
    is_stub = False

    def execute(self, validated_input: BitwiseCalculatorInput) -> BitwiseCalculatorOutput:
        op = validated_input.operation
        if validated_input.preset is not None and op != "CRC_POLYNOMIAL":
            raise _crc_invalid("preset requires CRC_POLYNOMIAL.")
        if op == "CRC_POLYNOMIAL":
            if validated_input.data_bits is None:
                raise _crc_invalid("CRC_POLYNOMIAL requires data_bits.")
            return calculate_crc_polynomial(
                validated_input.data_bits,
                validated_input.generator_bits,
                validated_input.generator_polynomial,
                validated_input.preset,
            )
        if op in ("CRC16_MODBUS", "LRC_MODBUS"):
            raw_hex = validated_input.hex_bytes
            field_name = "hex_bytes"
            if raw_hex is None:
                raw_hex = validated_input.operand_a
                field_name = "operand_a"
            if raw_hex is None:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Operation {op!r} requires 'hex_bytes' or 'operand_a'.",
                )
            # Delimiters may separate whole bytes, including groups in compact hex notation.
            byte_group = r"(?:0x)?(?:[0-9a-f]{2})+"
            if not re.fullmatch(
                rf"{byte_group}(?:(?:[\s,:_]+|-){byte_group})*",
                raw_hex.strip(),
                flags=re.IGNORECASE,
            ):
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Field {field_name!r} requires complete hexadecimal bytes (00–FF).",
                )
            payload = parse_hex_bytes(raw_hex, field_name=field_name)
            if op == "LRC_MODBUS":
                total = sum(payload) & 0xFF
                lrc = (-total) & 0xFF
                return BitwiseCalculatorOutput(
                    result_dec=lrc,
                    result_hex=f"0x{lrc:02X}",
                    result_bin=f"{lrc:08b}",
                    details=(
                        f"LRC Modbus ASCII: sum=0x{total:02X} ({total}), LRC=0x{lrc:02X} ({lrc})"
                    ),
                    steps=[
                        f"Cộng các byte theo modulo 256 được 0x{total:02X}.",
                        f"Lấy bù hai của tổng được LRC 0x{lrc:02X}.",
                    ],
                )
            crc = crc16_modbus(payload)
            lo = crc & 0xFF
            hi = (crc >> 8) & 0xFF
            return BitwiseCalculatorOutput(
                result_dec=crc,
                result_hex=f"0x{crc:04X}",
                result_bin=f"{crc:016b}",
                details=f"Byte truyền RTU (Lo-Hi): {lo:02X} {hi:02X}",
                source_page="189",
                steps=[
                    "Khởi tạo 0xFFFF, tính CRC-16 Modbus với đa thức đảo 0xA001.",
                    f"CRC 0x{crc:04X} được gửi byte thấp trước, theo thứ tự {lo:02X} {hi:02X}.",
                ],
            )

        width = int(validated_input.bit_width)
        mask = (1 << width) - 1
        hex_digits = width // 4

        if validated_input.operand_a is None:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Operation {op!r} requires 'operand_a'.",
            )
        if op in ("PARITY_EVEN", "PARITY_ODD"):
            raw_bits = re.sub(r"[\s_]+", "", validated_input.operand_a.strip())
            if re.fullmatch(r"[01]{4,64}", raw_bits):
                bin_val = int(raw_bits, 2)
                disp_width = len(raw_bits)
                ones = bin_val.bit_count()
                parity_bit = (ones % 2) if op == "PARITY_EVEN" else (1 - (ones % 2))
                parity_kind = "even" if op == "PARITY_EVEN" else "odd"
                return BitwiseCalculatorOutput(
                    result_dec=parity_bit,
                    result_hex=f"0x{parity_bit:X}",
                    result_bin=str(parity_bit),
                    details=(
                        f"{op}: ones_count={ones} in {raw_bits} ({disp_width}-bit binary); "
                        f"{parity_kind} parity bit={parity_bit}"
                    ),
                    source_page="71",
                    steps=[
                        f"Có {ones} bit 1 trong chuỗi nhị phân {raw_bits}.",
                        f"Chọn bit kiểm tra {parity_kind} = {parity_bit}.",
                    ],
                )
        a_raw = _parse_int_literal(validated_input.operand_a, field_name="operand_a")
        if op == "EXTRACT_FIELD":
            high_bit = validated_input.high_bit
            low_bit = validated_input.low_bit
            if high_bit is None or low_bit is None or not 0 <= low_bit <= high_bit < width:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    "EXTRACT_FIELD requires 0 <= low_bit <= high_bit < bit_width.",
                )
            if a_raw < 0 or a_raw > mask:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"EXTRACT_FIELD requires an unsigned {width}-bit operand_a.",
                )
            field_width = high_bit - low_bit + 1
            result = (a_raw >> low_bit) & ((1 << field_width) - 1)
            bits = f"{result:0{field_width}b}"
            return BitwiseCalculatorOutput(
                result_dec=result,
                result_hex=f"0x{result:X}",
                result_bin=bits,
                details=f"0x{a_raw:0{hex_digits}X}[b{high_bit}:b{low_bit}] = {bits}₂ = {result}",
                steps=[
                    f"Chuyển 0x{a_raw:0{hex_digits}X} sang nhị phân {width} bit: {a_raw:0{width}b}.",
                    f"Dịch phải {low_bit} bit và lấy {field_width} bit [b{high_bit}:b{low_bit}] = {bits}₂ = {result} (0x{result:X}).",
                ],
            )
        a = a_raw & mask

        if op == "NOT":
            res = (~a) & mask
            return BitwiseCalculatorOutput(
                result_dec=res,
                result_hex=f"0x{res:0{hex_digits}X}",
                result_bin=f"{res:0{width}b}",
                details=f"NOT({width}-bit) of 0x{a:0{hex_digits}X}",
            )

        if op in ("PARITY_EVEN", "PARITY_ODD"):
            ones = a.bit_count()
            parity_bit = (ones % 2) if op == "PARITY_EVEN" else (1 - (ones % 2))
            parity_kind = "even" if op == "PARITY_EVEN" else "odd"
            return BitwiseCalculatorOutput(
                result_dec=parity_bit,
                result_hex=f"0x{parity_bit:X}",
                result_bin=str(parity_bit),
                details=(
                    f"{op}: ones_count={ones} in 0x{a:0{hex_digits}X} "
                    f"({a:0{width}b}); {parity_kind} parity bit={parity_bit}"
                ),
                source_page="71",
                steps=[
                    f"Có {ones} bit 1 trong {a:0{width}b}.",
                    f"Chọn bit kiểm tra {parity_kind} = {parity_bit}.",
                ],
            )

        if validated_input.operand_b is None:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Operation {op!r} requires both 'operand_a' and 'operand_b'.",
            )
        b_raw = _parse_int_literal(validated_input.operand_b, field_name="operand_b")

        if op in ("AND", "OR", "XOR"):
            b = b_raw & mask
            if op == "AND":
                res = (a & b) & mask
            elif op == "OR":
                res = (a | b) & mask
            else:
                res = (a ^ b) & mask
            return BitwiseCalculatorOutput(
                result_dec=res,
                result_hex=f"0x{res:0{hex_digits}X}",
                result_bin=f"{res:0{width}b}",
                details=f"0x{a:0{hex_digits}X} {op} 0x{b:0{hex_digits}X} ({width}-bit)",
            )

        if op in ("SHL", "SHR"):
            if b_raw < 0 or b_raw > 32:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Shift amount for {op} must be in [0, 32], got {b_raw}.",
                )
            res = ((a << b_raw) & mask) if op == "SHL" else ((a >> b_raw) & mask)
            return BitwiseCalculatorOutput(
                result_dec=res,
                result_hex=f"0x{res:0{hex_digits}X}",
                result_bin=f"{res:0{width}b}",
                details=f"0x{a:0{hex_digits}X} {op} {b_raw} ({width}-bit)",
            )

        if op == "GET_BIT":
            if b_raw < 0 or b_raw >= width:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Bit index for GET_BIT must be in [0, {width - 1}], got {b_raw}.",
                )
            bit_val = (a >> b_raw) & 1
            return BitwiseCalculatorOutput(
                result_dec=bit_val,
                result_hex=f"0x{bit_val:X}",
                result_bin=str(bit_val),
                details=f"Bit[{b_raw}] of 0x{a:0{hex_digits}X} ({a:0{width}b}) = {bit_val}",
            )

        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            f"Unsupported bitwise operation: {op!r}",
        )


# ---------------------------------------------------------------------------
# TL-012: modbus_decoder
# ---------------------------------------------------------------------------


def _decode_pdu_fields(
    *,
    fc: int,
    pdu_data: bytes,
    direction: str,
    valid_read_frame: bool,
) -> dict[str, Any]:
    """Decode structured register/coil/address fields from a non-exception Modbus PDU."""
    fields: dict[str, Any] = {"pdu_data_hex": pdu_data.hex(" ").upper()}

    def bad_length(expected: str) -> None:
        raise ToolExecutionError(
            ToolErrorCode.ERR_INVALID_ARGS,
            f"FC {fc:02d}: expected {expected}, got {len(pdu_data)} data bytes. "
            "Check frame_hex, byte count and direction.",
        )

    # FC 01..04: Read Coils / Discrete Inputs / Holding Registers / Input Registers
    if fc in (1, 2, 3, 4):
        is_resp = direction == "response"
        if direction == "auto" and pdu_data:
            # An address in 0x0300..0x03FF looks like a three-byte response.
            # Prefer a verified read request with a legal quantity in that overlap.
            is_resp = pdu_data[0] == len(pdu_data) - 1
            if is_resp and len(pdu_data) == 4:
                quantity = int.from_bytes(pdu_data[2:], "big")
                if valid_read_frame and 1 <= quantity <= (2000 if fc < 3 else 125):
                    is_resp = False
                elif fc in (3, 4):
                    # Register values always occupy whole pairs of bytes.
                    is_resp = False
        if not is_resp:
            if len(pdu_data) != 4:
                bad_length("4 request data bytes")
            start_addr = int.from_bytes(pdu_data[0:2], "big")
            quantity = int.from_bytes(pdu_data[2:4], "big")
            fields["inferred_direction"] = "request"
            fields["start_address"] = start_addr
            fields["start_address_hex"] = f"0x{start_addr:04X}"
            fields["quantity"] = quantity
        else:
            if not pdu_data or pdu_data[0] == 0 or pdu_data[0] != len(pdu_data) - 1:
                bad_length("a byte count followed by exactly that many bytes")
            if fc in (3, 4) and pdu_data[0] % 2:
                bad_length("an even register byte count")
            byte_count = pdu_data[0]
            payload = pdu_data[1:]
            fields["inferred_direction"] = "response"
            fields["byte_count"] = byte_count
            if fc in (3, 4) and len(payload) % 2 == 0:
                regs = [
                    int.from_bytes(payload[i : i + 2], "big")
                    for i in range(0, len(payload), 2)
                ]
                fields["register_values"] = regs
                fields["register_values_hex"] = [f"0x{r:04X}" for r in regs]
            else:
                fields["data_bytes_hex"] = payload.hex(" ").upper()
        return fields

    # FC 05 / FC 06: Write Single Coil / Write Single Register
    if fc in (5, 6):
        if len(pdu_data) != 4:
            bad_length("4 address and value bytes")
        addr = int.from_bytes(pdu_data[0:2], "big")
        val = int.from_bytes(pdu_data[2:4], "big")
        fields["address"] = addr
        fields["address_hex"] = f"0x{addr:04X}"
        fields["value"] = val
        fields["value_hex"] = f"0x{val:04X}"
        if fc == 5:
            coil_state = "ON" if val == 0xFF00 else ("OFF" if val == 0x0000 else "INVALID")
            fields["coil_state"] = coil_state
        return fields

    # FC 15 / FC 16: Write Multiple Coils / Registers
    if fc in (15, 16):
        if direction == "response" or (direction == "auto" and len(pdu_data) == 4):
            if len(pdu_data) != 4:
                bad_length("4 response data bytes")
            fields["inferred_direction"] = "response"
            fields["start_address"] = int.from_bytes(pdu_data[0:2], "big")
            fields["quantity"] = int.from_bytes(pdu_data[2:4], "big")
        else:
            if len(pdu_data) < 5:
                bad_length("address, quantity, byte count and payload")
            fields["inferred_direction"] = "request"
            fields["start_address"] = int.from_bytes(pdu_data[0:2], "big")
            fields["quantity"] = int.from_bytes(pdu_data[2:4], "big")
            byte_count = pdu_data[4]
            count = fields["quantity"]
            expected = (count + 7) // 8 if fc == 15 else 2 * count
            if not count or byte_count != expected or len(pdu_data) != 5 + expected:
                bad_length(f"5 header bytes and {expected} payload bytes for quantity {count}")
            payload = pdu_data[5:]
            fields["byte_count"] = byte_count
            if fc == 16 and len(payload) % 2 == 0:
                fields["register_values"] = [
                    int.from_bytes(payload[i : i + 2], "big")
                    for i in range(0, len(payload), 2)
                ]
            else:
                fields["data_bytes_hex"] = payload.hex(" ").upper()
        return fields

    return fields


class ModbusDecoderTool(BaseTool):
    """``TL-012 modbus_decoder``: Modbus RTU (CRC-16) & Modbus/TCP (MBAP) frame decoder."""

    tool_id = "TL-012"
    name = "modbus_decoder"
    priority = "P0"
    description = (
        "Giải mã khung bản tin Modbus RTU (kiểm tra tự động CRC-16) và Modbus/TCP "
        "(MBAP Header + PDU), nhận diện Slave/Unit ID, Function Code (01-06, 15, 16) "
        "và mã ngoại lệ (Exception Code 0x01-0x0B)."
    )
    timeout_s = 1.5
    input_model = ModbusDecoderInput
    output_model = ModbusDecoderOutput
    is_stub = False

    def execute(self, validated_input: ModbusDecoderInput) -> ModbusDecoderOutput:
        mode = validated_input.mode
        min_len = 4 if mode == "rtu" else 8
        raw = parse_hex_bytes(validated_input.frame_hex, field_name="frame_hex", min_bytes=min_len)

        parsed_fields: dict[str, Any] = {}
        crc_valid: bool | None = None

        if mode == "rtu":
            slave_id = raw[0]
            pdu = raw[1:-2]
            received_lo, received_hi = raw[-2], raw[-1]
            received_crc = received_lo | (received_hi << 8)
            computed_crc = crc16_modbus(raw[:-2])
            crc_valid = received_crc == computed_crc
            parsed_fields["received_crc_hex"] = f"0x{received_crc:04X}"
            parsed_fields["computed_crc_hex"] = f"0x{computed_crc:04X}"
            parsed_fields["received_crc_wire"] = f"{received_lo:02X} {received_hi:02X}"
        else:
            tx_id = int.from_bytes(raw[0:2], "big")
            proto_id = int.from_bytes(raw[2:4], "big")
            mbap_len = int.from_bytes(raw[4:6], "big")
            slave_id = raw[6]
            pdu = raw[7:]
            if proto_id != 0:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Invalid Modbus/TCP MBAP Protocol ID: expected 0x0000, got 0x{proto_id:04X}.",
                )
            parsed_fields["transaction_id"] = tx_id
            parsed_fields["protocol_id"] = proto_id
            parsed_fields["mbap_length"] = mbap_len
            parsed_fields["mbap_length_valid"] = mbap_len == (len(raw) - 6)

        if not pdu:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                "Modbus frame PDU is empty.",
            )

        raw_fc = pdu[0]
        is_exception = raw_fc >= 0x80
        parsed_fields["raw_fc_hex"] = f"0x{raw_fc:02X}"

        if is_exception:
            base_fc = raw_fc & 0x7F
            fn_name = MODBUS_FUNCTION_NAMES.get(base_fc, f"Unknown Function Code (0x{base_fc:02X})")
            if len(pdu) < 2:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    "Modbus exception PDU missing exception code byte.",
                )
            exc_code = pdu[1]
            exc_meaning = MODBUS_EXCEPTION_MEANINGS.get(
                exc_code,
                f"Unknown Exception Code (0x{exc_code:02X})",
            )
            return ModbusDecoderOutput(
                mode=mode,
                slave_id=slave_id,
                function_code=base_fc,
                function_name=fn_name,
                is_exception=True,
                exception_code=exc_code,
                exception_meaning=exc_meaning,
                crc_valid=crc_valid,
                parsed_fields=parsed_fields,
            )

        fn_name = MODBUS_FUNCTION_NAMES.get(raw_fc, f"Unknown Function Code (0x{raw_fc:02X})")
        pdu_details = _decode_pdu_fields(
            fc=raw_fc,
            pdu_data=pdu[1:],
            direction=validated_input.direction,
            valid_read_frame=(
                len(raw) == 8 and crc_valid is True
                if mode == "rtu"
                else len(raw) == 12 and parsed_fields["mbap_length_valid"]
            ),
        )
        parsed_fields.update(pdu_details)

        return ModbusDecoderOutput(
            mode=mode,
            slave_id=slave_id,
            function_code=raw_fc,
            function_name=fn_name,
            is_exception=False,
            exception_code=None,
            exception_meaning=None,
            crc_valid=crc_valid,
            parsed_fields=parsed_fields,
        )


# ---------------------------------------------------------------------------
# TL-015: unit_converter
# ---------------------------------------------------------------------------

# Maps canonical/alias unit string -> (dimension_group, multiplier_to_base_unit)
# Strictly distinguishes b (bit) vs B (Byte), KB (10^3) vs KiB (2^10), m vs M, V vs A.
_UNIT_TABLE: dict[str, tuple[str, Decimal]] = {
    # 1. Data rate (base = bps = 1 bit/s)
    "bps": ("data_rate", Decimal("1")),
    "b/s": ("data_rate", Decimal("1")),
    "bit/s": ("data_rate", Decimal("1")),
    "bits/s": ("data_rate", Decimal("1")),
    "kbps": ("data_rate", Decimal("1000")),
    "Kbps": ("data_rate", Decimal("1000")),
    "kb/s": ("data_rate", Decimal("1000")),
    "Kb/s": ("data_rate", Decimal("1000")),
    "kbit/s": ("data_rate", Decimal("1000")),
    "Kbit/s": ("data_rate", Decimal("1000")),
    "Kibit/s": ("data_rate", Decimal("1024")),
    "Mbps": ("data_rate", Decimal("1000000")),
    "Mb/s": ("data_rate", Decimal("1000000")),
    "Mbit/s": ("data_rate", Decimal("1000000")),
    "MBit/s": ("data_rate", Decimal("1000000")),
    "mbps": ("data_rate", Decimal("1000000")),
    "Mibit/s": ("data_rate", Decimal("1048576")),
    "Gbps": ("data_rate", Decimal("1000000000")),
    "Gb/s": ("data_rate", Decimal("1000000000")),
    "Gbit/s": ("data_rate", Decimal("1000000000")),
    "Gibit/s": ("data_rate", Decimal("1073741824")),
    "Bps": ("data_rate", Decimal("8")),
    "B/s": ("data_rate", Decimal("8")),
    "byte/s": ("data_rate", Decimal("8")),
    "Byte/s": ("data_rate", Decimal("8")),
    "bytes/s": ("data_rate", Decimal("8")),
    "Bytes/s": ("data_rate", Decimal("8")),
    "KB/s": ("data_rate", Decimal("8000")),
    "kB/s": ("data_rate", Decimal("8000")),
    "KiB/s": ("data_rate", Decimal("8192")),
    "MB/s": ("data_rate", Decimal("8000000")),
    "MiB/s": ("data_rate", Decimal("8388608")),
    "GB/s": ("data_rate", Decimal("8000000000")),
    "GiB/s": ("data_rate", Decimal("8589934592")),
    # 2. Data size (base = bit = 1 bit)
    "bit": ("data_size", Decimal("1")),
    "bits": ("data_size", Decimal("1")),
    "b": ("data_size", Decimal("1")),
    "kbit": ("data_size", Decimal("1000")),
    "Kibit": ("data_size", Decimal("1024")),
    "Mbit": ("data_size", Decimal("1000000")),
    "Mibit": ("data_size", Decimal("1048576")),
    "Gbit": ("data_size", Decimal("1000000000")),
    "Gibit": ("data_size", Decimal("1073741824")),
    "byte": ("data_size", Decimal("8")),
    "bytes": ("data_size", Decimal("8")),
    "Byte": ("data_size", Decimal("8")),
    "B": ("data_size", Decimal("8")),
    "KB": ("data_size", Decimal("8000")),
    "kB": ("data_size", Decimal("8000")),
    "KiB": ("data_size", Decimal("8192")),
    "MB": ("data_size", Decimal("8000000")),
    "MiB": ("data_size", Decimal("8388608")),
    "GB": ("data_size", Decimal("8000000000")),
    "GiB": ("data_size", Decimal("8589934592")),
    # 3. Time (base = s)
    "ns": ("time", Decimal("0.000000001")),
    "us": ("time", Decimal("0.000001")),
    "\u00b5s": ("time", Decimal("0.000001")),  # micro sign µs
    "\u03bcs": ("time", Decimal("0.000001")),  # Greek small mu μs
    "ms": ("time", Decimal("0.001")),
    "s": ("time", Decimal("1")),
    "sec": ("time", Decimal("1")),
    "second": ("time", Decimal("1")),
    "seconds": ("time", Decimal("1")),
    "min": ("time", Decimal("60")),
    "minute": ("time", Decimal("60")),
    "minutes": ("time", Decimal("60")),
    "h": ("time", Decimal("3600")),
    "hr": ("time", Decimal("3600")),
    "hour": ("time", Decimal("3600")),
    "hours": ("time", Decimal("3600")),
    "day": ("time", Decimal("86400")),
    "days": ("time", Decimal("86400")),
    # 4. Frequency (base = Hz)
    "Hz": ("frequency", Decimal("1")),
    "kHz": ("frequency", Decimal("1000")),
    "MHz": ("frequency", Decimal("1000000")),
    "GHz": ("frequency", Decimal("1000000000")),
    # 5. Cable length (base = m)
    "mm": ("length", Decimal("0.001")),
    "cm": ("length", Decimal("0.01")),
    "m": ("length", Decimal("1")),
    "km": ("length", Decimal("1000")),
    "ft": ("length", Decimal("0.3048")),
    # 6. Voltage (base = V)
    "mV": ("voltage", Decimal("0.001")),
    "V": ("voltage", Decimal("1")),
    "kV": ("voltage", Decimal("1000")),
    # 7. Current (base = A)
    "uA": ("current", Decimal("0.000001")),
    "\u00b5A": ("current", Decimal("0.000001")),
    "\u03bcA": ("current", Decimal("0.000001")),
    "mA": ("current", Decimal("0.001")),
    "A": ("current", Decimal("1")),
    # 8. Pressure (base = Pa)
    "Pa": ("pressure", Decimal("1")),
    "kPa": ("pressure", Decimal("1000")),
    "MPa": ("pressure", Decimal("1000000")),
    "mbar": ("pressure", Decimal("100")),
    "bar": ("pressure", Decimal("100000")),
    # 9. Power (base = W)
    "mW": ("power", Decimal("0.001")),
    "W": ("power", Decimal("1")),
    "kW": ("power", Decimal("1000")),
    "MW": ("power", Decimal("1000000")),
}

# Overrides only byte units and their /s counterparts, keeping telecom bit rates decimal.
_BINARY_LEGACY_BYTE_SCALES = {
    "KB": Decimal("8192"),
    "kB": Decimal("8192"),
    "MB": Decimal("8388608"),
    "GB": Decimal("8589934592"),
}


class UnitConverterTool(BaseTool):
    """``TL-015 unit_converter``: exact Decimal engineering & communications unit converter."""

    tool_id = "TL-015"
    name = "unit_converter"
    priority = "P0"
    description = (
        "Quy đổi tốc độ truyền, dung lượng và đơn vị vật lý. Dùng additional_to_units "
        "để đổi nhiều đơn vị đích cùng lượt. Phân biệt b/bit và B/byte (1 B=8 bit), "
        "SI (k/M=1000/10^6) và IEC (Ki/Mi=1024/2^20)."
    )
    timeout_s = 1.0
    input_model = UnitConverterInput
    output_model = UnitConverterOutput
    is_stub = False

    def execute(self, validated_input: UnitConverterInput) -> UnitConverterOutput:
        if not math.isfinite(validated_input.value):
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Input value must be a finite number, got {validated_input.value!r}.",
            )

        from_u = validated_input.from_unit.strip()
        to_u = validated_input.to_unit.strip()

        if from_u not in _UNIT_TABLE:
            raise ToolExecutionError(
                ToolErrorCode.ERR_INVALID_ARGS,
                f"Unsupported source unit: {from_u!r}.",
            )
        from_dim, from_scale = _UNIT_TABLE[from_u]
        legacy = validated_input.prefix_standard == "binary_legacy"
        overrides = _BINARY_LEGACY_BYTE_SCALES if legacy else {}
        from_scale = overrides.get(from_u.removesuffix("/s"), from_scale)
        base_value = Decimal(str(validated_input.value)) * from_scale
        additional_targets = (unit.strip() for unit in validated_input.additional_to_units)
        targets = dict.fromkeys([to_u, *(unit for unit in additional_targets if unit)])
        conversions: dict[str, float] = {}
        for unit in targets:
            if unit not in _UNIT_TABLE:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Unsupported target unit: {unit!r}.",
                )
            to_dim, scale = _UNIT_TABLE[unit]
            if from_dim != to_dim:
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Incompatible physical dimensions: cannot convert {from_u!r} ({from_dim}) "
                    f"to {unit!r} ({to_dim}).",
                )
            scale = overrides.get(unit.removesuffix("/s"), scale)
            converted = float(base_value / scale)
            if not math.isfinite(converted):
                raise ToolExecutionError(
                    ToolErrorCode.ERR_INVALID_ARGS,
                    f"Conversion result for {unit!r} exceeds the finite float range.",
                )
            conversions[unit] = converted

        convention = (
            "Legacy (KB=1024 B, MB=1024^2 B, GB=1024^3 B; k/M/G bit/s thập phân; 1 B=8 bit)"
            if legacy
            else "SI/IEC (k=10^3, M=10^6, G=10^9; Ki=2^10, Mi=2^20, Gi=2^30; 1 B=8 bit)"
        )
        source_value = str(validated_input.value).removesuffix(".0")
        results = ", ".join(
            f"{str(value).removesuffix('.0')} {unit}" for unit, value in conversions.items()
        )
        primary_scale = overrides.get(to_u.removesuffix("/s"), _UNIT_TABLE[to_u][1])

        return UnitConverterOutput(
            converted_value=conversions[to_u],
            from_unit=from_u,
            to_unit=to_u,
            factor=float(from_scale / primary_scale),
            conversions=conversions,
            prefix_standard=validated_input.prefix_standard,
            formula_note=f"{convention}: {source_value} {from_u} = {results}",
        )


def create_industrial_tools() -> list[BaseTool]:
    """Instantiate all 4 deterministic P0 industrial tools (TL-010, TL-011, TL-012, TL-015)."""
    return [
        ConvertNumberBaseTool(),
        BitwiseCalculatorTool(),
        ModbusDecoderTool(),
        UnitConverterTool(),
    ]
