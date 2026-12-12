"""Verify a unit conversion against a stated or previously established quantity."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, DecimalException
from typing import Any

from pydantic import ValidationError

from src.contracts.models import ToolCall, ToolResult
from src.tools.industrial import _BINARY_LEGACY_BYTE_SCALES, _UNIT_TABLE
from src.tools.schemas import UnitConverterInput


@dataclass(frozen=True)
class GroundedQuantity:
    value: Decimal
    unit: str
    role: str
    call_id: str | None = None


@dataclass(frozen=True)
class VerifiedUnitConversion:
    source: GroundedQuantity
    values: Mapping[str, Decimal]
    call_id: str


def finite_decimal(value: object) -> Decimal | None:
    """Read numeric evidence without admitting booleans or numeric-looking text."""
    if type(value) not in (int, float, Decimal):
        return None
    try:
        number = Decimal(str(value))
    except (ValueError, DecimalException):
        return None
    return number if number.is_finite() else None


def unit_spec(unit: str, standard: str = "si_iec") -> tuple[str, Decimal] | None:
    """Return the dimension and factor to its base unit, preserving case."""
    spec = _UNIT_TABLE.get(unit)
    if spec is None or standard not in {"si_iec", "binary_legacy"}:
        return None
    dimension, factor = spec
    if standard == "binary_legacy":
        factor = _BINARY_LEGACY_BYTE_SCALES.get(unit.removesuffix("/s"), factor)
    return dimension, factor


def convert_quantity(
    value: Decimal, from_unit: str, to_unit: str, standard: str = "si_iec",
) -> Decimal | None:
    source, target = unit_spec(from_unit, standard), unit_spec(to_unit, standard)
    if source is None or target is None or source[0] != target[0] or not value.is_finite():
        return None
    try:
        converted = value * source[1] / target[1]
    except DecimalException:
        return None
    return converted if converted.is_finite() else None


def agrees_with_unit_value(expected: Decimal, observed: object) -> bool:
    """Allow the rounding of a Decimal when transported as a finite float."""
    value = finite_decimal(observed)
    return value is not None and abs(value - expected) <= abs(expected) * Decimal("1e-12")


def tool_observation(
    call: ToolCall, result: ToolResult, *, tool_name: str, tool_id: str,
) -> Mapping[str, Any] | None:
    if (
        call.tool_name != tool_name
        or call.tool_id not in {tool_id, "ALLOWLISTED"}
        or result.call_id != call.call_id
        or result.tool_name != call.tool_name
        or result.status != "ok"
        or result.truncated
        or not isinstance(result.data, dict)
    ):
        return None
    return result.data


def verify_unit_conversion(
    call: ToolCall,
    result: ToolResult,
    sources: Sequence[GroundedQuantity],
    *,
    standard: str,
) -> VerifiedUnitConversion | None:
    """Require a unique source and independently check all returned unit values."""
    data = tool_observation(call, result, tool_name="unit_converter", tool_id="TL-015")
    if data is None:
        return None
    value = finite_decimal(call.arguments.get("value"))
    if value is None:
        return None
    try:
        args = UnitConverterInput.model_validate(call.arguments)
    except ValidationError:
        return None
    source_unit, target_unit = args.from_unit.strip(), args.to_unit.strip()
    if (
        args.prefix_standard != standard
        or data.get("prefix_standard", standard) != standard
        or data.get("from_unit") != source_unit
        or data.get("to_unit") != target_unit
    ):
        return None
    bound = {
        source for source in sources
        if source.unit == source_unit and source.value == value and source.call_id != call.call_id
    }
    if len(bound) != 1:
        return None
    targets = {target_unit, *(u.strip() for u in args.additional_to_units if u.strip())}
    batch = data.get("conversions", {})
    if (
        not isinstance(batch, Mapping) or not set(batch) <= targets
        or any(convert_quantity(value, source_unit, unit, standard) is None for unit in targets)
    ):
        return None
    factor = convert_quantity(Decimal(1), source_unit, target_unit, standard)
    if factor is None or (
        "factor" in data and not agrees_with_unit_value(factor, data["factor"])
    ):
        return None
    primary = convert_quantity(value, source_unit, target_unit, standard)
    if primary is None or not agrees_with_unit_value(primary, data.get("converted_value")):
        return None
    verified = {target_unit: primary}
    for unit, observed in batch.items():
        expected = convert_quantity(value, source_unit, unit, standard)
        if expected is None or not agrees_with_unit_value(expected, observed):
            return None
        verified[unit] = expected
    return VerifiedUnitConversion(bound.pop(), verified, call.call_id)
