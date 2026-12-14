"""SI and industrial-communication unit parsing & normalization (0B deterministic).

All conversions follow standard SI prefixes and Hoàng Minh Sơn (2006)
"Mạng truyền thông công nghiệp" conventions.
"""

from __future__ import annotations

import math
import re
from typing import Any

# Speed of light constant used in Hoàng Minh Sơn (2006), pp. 18-19
SPEED_OF_LIGHT_M_S: float = 3.0e8
SIMPLIFIED_PROPAGATION_SPEED_M_S: float = 2.0e8

_NUM_UNIT_RE = re.compile(
    r"^\s*([+-]?[\d.,_]+(?:[eE][+-]?\d+)?)\s*([a-zA-Zµμ/_-]+)?\s*$"
)
_GROUPED_COMMA_RE = re.compile(r"[+-]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?")
_GROUPED_DOT_RE = re.compile(r"[+-]?[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?")
_DECIMAL_RE = re.compile(r"[+-]?(?:\d+(?:_\d+)*(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?")


def parse_number_str(raw: str) -> float | None:
    """Parse finite quantities with English or Vietnamese digit grouping.

    Zero-prefixed fractions and scientific notation retain decimal separators.
    """
    text = raw.strip()
    if _GROUPED_COMMA_RE.fullmatch(text):
        text = text.replace(",", "")
    elif _GROUPED_DOT_RE.fullmatch(text):
        text = text.replace(".", "").replace(",", ".")
    elif _DECIMAL_RE.fullmatch(text):
        text = text.replace("_", "").replace(",", ".")
    else:
        return None
    value = float(text)
    return value if math.isfinite(value) else None


_BITRATE_FACTORS: dict[str, float] = {
    prefix + symbol: scale * bits
    for prefix, scale in (("", 1.0), ("k", 1e3), ("m", 1e6), ("g", 1e9))
    for symbol, bits in (
        ("bps", 1), ("bit/s", 1), ("bits/s", 1), ("b/s", 1),
        ("byte/s", 8), ("bytes/s", 8),
    )
}
_BYTE_RATE_RE = re.compile(r"([kKmMgG]?)B(?i:ps|/s)")

_LENGTH_FACTORS: dict[str, float] = {
    "mm": 1e-3,
    "cm": 1e-2,
    "m": 1.0,
    "km": 1e3,
}

_TIME_FACTORS: dict[str, float] = {
    "ns": 1e-9,
    "us": 1e-6,
    "µs": 1e-6,
    "μs": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
    "sec": 1.0,
    "min": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "y": 31_536_000.0,
    "yr": 31_536_000.0,
}

_FREQ_FACTORS: dict[str, float] = {
    "hz": 1.0,
    "baud": 1.0,
    "khz": 1e3,
    "kbaud": 1e3,
    "mhz": 1e6,
    "mbaud": 1e6,
    "ghz": 1e9,
}

_VOLTAGE_FACTORS: dict[str, float] = {
    "uv": 1e-6,
    "µv": 1e-6,
    "mv": 1e-3,
    "v": 1.0,
    "kv": 1e3,
}

_CURRENT_MA_FACTORS: dict[str, float] = {
    "ua": 1e-3,
    "µa": 1e-3,
    "ma": 1.0,
    "a": 1e3,
}


def _parse_quantity(
    raw: float | int | str,
    factors: dict[str, float],
    default_unit: str,
    explicit_unit: str | None = None,
    *,
    kind: str,
) -> float:
    """Parse numeric or string value with optional unit into canonical base unit."""
    if isinstance(raw, bool):
        raise ValueError(f"Boolean is not a valid {kind} value.")

    unit_key: str
    if isinstance(raw, (int, float)):
        num = float(raw)
        unit_key = (explicit_unit or default_unit).strip()
    elif isinstance(raw, str):
        m = _NUM_UNIT_RE.fullmatch(raw)
        if not m or (num := parse_number_str(m.group(1))) is None:
            raise ValueError(f"Invalid {kind} expression: {raw!r}")
        parsed_unit = m.group(2)
        unit_key = (parsed_unit or explicit_unit or default_unit).strip()
    else:
        raise ValueError(f"Unsupported type for {kind}: {type(raw).__name__}")

    # The letter B in MB/s denotes bytes. The full word Bit in MBit/s still denotes bits.
    if kind == "bitrate" and (byte_rate := _BYTE_RATE_RE.fullmatch(unit_key)):
        unit_key = byte_rate.group(1) + "byte/s"
    unit_key = unit_key.lower()
    if unit_key not in factors:
        raise ValueError(
            f"Unsupported {kind} unit {unit_key!r}. Supported: {sorted(factors.keys())}"
        )
    result = num * factors[unit_key]
    if not math.isfinite(result):
        raise ValueError(f"{kind} must be finite.")
    return result


def normalize_bitrate_bps(value: float | int | str, unit: str | None = None) -> float:
    """Normalize bitrate (bps, kbit/s, Mbit/s, Gbit/s) to bit/s."""
    return _parse_quantity(value, _BITRATE_FACTORS, "bps", unit, kind="bitrate")


def normalize_length_m(value: float | int | str, unit: str | None = None) -> float:
    """Normalize length (mm, cm, m, km) to meters."""
    return _parse_quantity(value, _LENGTH_FACTORS, "m", unit, kind="length")


def normalize_time_s(value: float | int | str, unit: str | None = None) -> float:
    """Normalize time (ns, us, ms, s, min, h, d, y) to seconds."""
    return _parse_quantity(value, _TIME_FACTORS, "s", unit, kind="time")


def normalize_frequency_hz(value: float | int | str, unit: str | None = None) -> float:
    """Normalize frequency / symbol rate (Hz, kHz, MHz, GHz, baud) to Hz."""
    return _parse_quantity(value, _FREQ_FACTORS, "hz", unit, kind="frequency")


def normalize_voltage_v(value: float | int | str, unit: str | None = None) -> float:
    """Normalize voltage (uV, mV, V, kV) to Volts."""
    return _parse_quantity(value, _VOLTAGE_FACTORS, "v", unit, kind="voltage")


def normalize_current_ma(value: float | int | str, unit: str | None = None) -> float:
    """Normalize current (uA, mA, A) to milliAmps (mA)."""
    return _parse_quantity(value, _CURRENT_MA_FACTORS, "ma", unit, kind="current")


def build_result(
    *,
    value: Any,
    unit: str,
    summary: str,
    steps: list[str],
    source_page: str,
    **extra: Any,
) -> dict[str, Any]:
    """Construct a standardized Formula Engine output dict."""
    result: dict[str, Any] = {
        "value": value,
        "unit": unit,
        "summary": summary,
        "steps": steps,
        "source_page": source_page,
    }
    result.update(extra)
    return result
