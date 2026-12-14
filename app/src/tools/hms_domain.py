"""Deterministic P0 Hoàng Minh Sơn (2006) Textbook Formula Tools: ``TL-022`` & ``TL-023``.

Wraps the 0B pure-stdlib math core ported from AIHAHAHA (``src/tools/hms_formulas/``)
as allowlisted OpenAI/Hermes P0 tools so Qwen3-4B calls them intentionally rather than
relying on brittle regex hijacking:
- ``ErrorControlCalculatorTool`` (``TL-022``): Data Efficiency (pp. 69-70), MTBF (p. 68),
  1D/2D Parity & Hamming Distance (pp. 71-72), and HDLC/CAN Bit Stuffing (pp. 75, 170).
- ``BusPhyCalculatorTool`` (``TL-023``): CSMA/CD (p. 64), CSMA/CA theory (p. 66),
  CAN speed-vs-distance table (Sec. 4.2), Propagation/Bit-time (pp. 18-19),
  Nyquist/Shannon capacity (pp. 102-103), RS-485 electrical / 32 UL (pp. 84, 93),
  MBP IEC 1158-2 FDE 9 mA power budget (Table 2.6 p. 99), and Frame/Bus timing.
"""

from __future__ import annotations

from typing import Any

from src.tools.base import BaseTool, ToolErrorCode, ToolExecutionError
from src.tools.hms_formulas import (
    calc_bit_stuffing,
    calc_csma_ca,
    calc_csma_cd,
    calc_data_efficiency,
    calc_frame_and_bus_timing,
    calc_mtbf,
    calc_parity_and_hamming,
    calc_propagation_and_bit_time,
    calc_rs485_and_mbp_electrical,
)
from src.tools.schemas import (
    BusPhyCalculatorInput,
    BusPhyCalculatorOutput,
    ErrorControlCalculatorInput,
    ErrorControlCalculatorOutput,
)


_ERROR_CONTROL_HINTS: dict[str, str] = {
    "data_efficiency": (
        'data_efficiency requires m (int), n (int), p (float in [0,1]). '
        'Example: {"operation":"data_efficiency","m":80,"n":110,"p":1e-4}'
    ),
    "mtbf": (
        'mtbf requires n (int), v_bps (float/str), r_ber (float in (0,1]). '
        'Example: {"operation":"mtbf","n":100,"v_bps":1000000,"r_ber":1e-9}'
    ),
    "parity_hamming": (
        'parity_hamming requires scheme ("1d"|"2d"|"hamming"); '
        'for "hamming" pass hamming_distance (int) or max_detectable_errors (int). '
        'Example: {"operation":"parity_hamming","scheme":"2d","rows":7,"cols":7}'
    ),
    "bit_stuffing": (
        'bit_stuffing requires bits, standard ("HDLC"|"CAN"), mode ("decode" gỡ nhồi, "encode" nhồi bit). '
        'Example: {"operation":"bit_stuffing","bits":"01111101","standard":"HDLC","mode":"decode"}'
    ),
}

_BUS_PHY_HINTS: dict[str, str] = {
    "csma_cd": (
        'csma_cd requires >=2 of n_bits (int), v_bps (float/str), length_m (float/str). '
        'Example: {"operation":"csma_cd","v_bps":"100 Mbit/s","length_m":100}'
    ),
    "csma_ca": (
        'csma_ca (lý thuyết l*v<10^8) requires v_bps (float/str) and/or length_m (float/str). '
        'Example: {"operation":"csma_ca","v_bps":"1 Mbit/s"}'
    ),
    "can_distance_table": (
        'can_distance_table (bảng CAN Mục 4.2) accepts v_bps (float/str) and/or length_m (<=5000 m). '
        'Example: {"operation":"can_distance_table","v_bps":"1 Mbit/s"}'
    ),
    "propagation_bit_time": (
        'propagation_bit_time requires >=1 of f_hz, v_bps, length_m, epsilon. '
        'Example: {"operation":"propagation_bit_time","length_m":200,"v_bps":1000000}'
    ),
    "nyquist_shannon": (
        'nyquist_shannon requires bandwidth_hz (float/str) + signal_levels (>1, Nyquist) '
        'or snr_linear/snr_db (Shannon), or capacity_bps (inverse X / S/N). '
        'Example: {"operation":"nyquist_shannon","bandwidth_hz":3000,"signal_levels":4}'
    ),
    "rs485_electrical": (
        'rs485_electrical requires (v_a & v_b) or (v_os/v_noise/v_gpd) for V_CM/V_OD, '
        'or unit_loads/num_stations for 32 UL. '
        'Example: {"operation":"rs485_electrical","unit_loads":0.25}'
    ),
    "mbp_power_budget": (
        'mbp_power_budget (FDE 9 mA, Bảng 2.6 tr.99) accepts num_stations (int), '
        'station_current_ma (10), supply_limit_ma (110/250/500) or mbp_type ("type_i"|"type_ii"|"type_iii"|"type_iv"). '
        'Example: {"operation":"mbp_power_budget","num_stations":9,"supply_limit_ma":110}'
    ),
    "frame_bus_timing": (
        'frame_bus_timing requires sub_mode: "frame_time" (n_bits, v_bps) | '
        '"frame_efficiency" (frame_type, payload_bytes/data_bits) | '
        '"slot_time" (t_sl, t_sli) | "bus_cycle" (station_times, t_overhead). '
        'Example: {"operation":"frame_bus_timing","sub_mode":"frame_time","n_bits":1000,"v_bps":1000000}'
    ),
}


def _invalid_args_error(
    op: str,
    detail: str,
    hints: dict[str, str],
) -> ToolExecutionError:
    hint = hints.get(op, "")
    if hint and hint not in detail:
        msg = f"{detail} | {hint}" if detail else hint
    else:
        msg = detail or hint
    return ToolExecutionError(ToolErrorCode.ERR_INVALID_ARGS, msg)


def _split_details(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in raw.items()
        if k not in {"value", "unit", "summary", "steps", "source_page"}
    }


class ErrorControlCalculatorTool(BaseTool):
    """``TL-022 error_control_calculator``: Data efficiency, MTBF, Parity/Hamming, Bit Stuffing."""

    tool_id = "TL-022"
    name = "error_control_calculator"
    priority = "P0"
    description = (
        "Tính toán xác định 0B các công thức bảo toàn dữ liệu sách Hoàng Minh Sơn (2006): "
        "data_efficiency (E = m*(1-p)^n/n, tr.69-70), mtbf (T_MTBF = n/(v*R) ra s/giờ/ngày/năm, tr.68), "
        "parity_hamming (1D HD=2, 2D HD=4 tr.72, HD=k+1), bit_stuffing (mode=decode để gỡ nhồi HDLC tr.75 & CAN tr.170)."
    )
    timeout_s = 1.0
    input_model = ErrorControlCalculatorInput
    output_model = ErrorControlCalculatorOutput
    is_stub = False

    def execute(self, validated_input: ErrorControlCalculatorInput) -> ErrorControlCalculatorOutput:
        op = validated_input.operation
        try:
            if op == "data_efficiency":
                missing = [
                    k
                    for k, val in (
                        ("m", validated_input.m),
                        ("n", validated_input.n),
                        ("p", validated_input.p),
                    )
                    if val is None
                ]
                if missing:
                    raise _invalid_args_error(
                        op, f"Thiếu {', '.join(missing)}.", _ERROR_CONTROL_HINTS
                    )
                assert validated_input.m is not None
                assert validated_input.n is not None
                assert validated_input.p is not None
                raw = calc_data_efficiency(
                    m=validated_input.m,
                    n=validated_input.n,
                    p=validated_input.p,
                )
            elif op == "mtbf":
                missing = [
                    k
                    for k, val in (
                        ("n", validated_input.n),
                        ("v_bps", validated_input.v_bps),
                        ("r_ber", validated_input.r_ber),
                    )
                    if val is None
                ]
                if missing:
                    raise _invalid_args_error(
                        op, f"Thiếu {', '.join(missing)}.", _ERROR_CONTROL_HINTS
                    )
                assert validated_input.n is not None
                assert validated_input.v_bps is not None
                assert validated_input.r_ber is not None
                raw = calc_mtbf(
                    n=validated_input.n,
                    v_bps=validated_input.v_bps,
                    r_ber=validated_input.r_ber,
                )
            elif op == "parity_hamming":
                scheme = validated_input.scheme or "hamming"
                if (
                    scheme == "hamming"
                    and validated_input.hamming_distance is None
                    and validated_input.max_detectable_errors is None
                ):
                    raise _invalid_args_error(
                        op,
                        "Thiếu hamming_distance hoặc max_detectable_errors (hoặc chọn scheme='1d'/'2d').",
                        _ERROR_CONTROL_HINTS,
                    )
                raw = calc_parity_and_hamming(
                    scheme=scheme,
                    data_bits=validated_input.m,
                    rows=validated_input.rows if validated_input.rows is not None else 7,
                    cols=validated_input.cols if validated_input.cols is not None else 7,
                    hamming_distance=validated_input.hamming_distance,
                    max_detectable_errors=validated_input.max_detectable_errors,
                )
            elif op == "bit_stuffing":
                if not validated_input.bits:
                    raise _invalid_args_error(
                        op, "Thiếu chuỗi nhị phân bits.", _ERROR_CONTROL_HINTS
                    )
                bits, standard = validated_input.bits, validated_input.standard
                encoded = calc_bit_stuffing(bits, standard, decode=False)
                try:
                    decoded = calc_bit_stuffing(bits, standard, decode=True)
                except ValueError:
                    # A valid raw payload need not be a valid stuffed stream.
                    if validated_input.decode:
                        raise
                    decoded = None
                raw = decoded if validated_input.decode and decoded else encoded
                raw["encoded_result"] = encoded["value"]
                raw["decoded_result"] = decoded["value"] if decoded else None
                raw["destuffed_if_decode"] = raw["decoded_result"]
                if validated_input.mode is None:
                    original = raw["decoded_result"] or "chuỗi nhồi không hợp lệ"
                    raw["summary"] = (
                        f"{standard} nhồi bit (encode) = {encoded['value']}. "
                        f"Gỡ nhồi bit (decode, chuỗi gốc) = {original}."
                    )
                    if decoded:
                        raw["steps"] = encoded["steps"] + decoded["steps"]
            else:
                raise ValueError(f"Unsupported operation: {op!r}")
        except ToolExecutionError:
            raise
        except ValueError as exc:
            raise _invalid_args_error(op, str(exc), _ERROR_CONTROL_HINTS) from exc
        except Exception as exc:  # noqa: BLE001
            raise ToolExecutionError(ToolErrorCode.ERR_COMPUTATION_ERROR, str(exc)) from exc

        return ErrorControlCalculatorOutput(
            operation=op,
            result=raw["value"],
            encoded_result=raw.get("encoded_result"),
            decoded_result=raw.get("decoded_result"),
            unit=str(raw.get("unit") or ""),
            summary=str(raw.get("summary") or ""),
            source_page=str(raw.get("source_page") or ""),
            steps=[str(s) for s in (raw.get("steps") or [])[:6]],
            details=_split_details(raw),
        )


class BusPhyCalculatorTool(BaseTool):
    """``TL-023 bus_phy_calculator``: CSMA/CD, CSMA/CA, CAN table, Nyquist/Shannon, RS-485/MBP, Timing."""

    tool_id = "TL-023"
    name = "bus_phy_calculator"
    priority = "P0"
    description = (
        "Tính toán xác định 0B các công thức lớp vật lý & truy nhập bus sách Hoàng Minh Sơn (2006): "
        "csma_cd (l*v < 10^8*n, tr.64), csma_ca (lý thuyết l*v < 10^8, tr.66), "
        "can_distance_table (bảng tốc độ-chiều dài thực tế bus CAN Mục 4.2: 1Mbit/s->40m), "
        "propagation_bit_time (v=f*n, T_B, k=1/sqrt(eps), T_s, tr.18-19), "
        "nyquist_shannon (C=2H*log2(X), C=H*log2(1+S/N), tr.102-103), "
        "rs485_electrical (V_CM, V_OD, 32 Unit Loads, tr.84/93), "
        "mbp_power_budget (FDE 9 mA, kiểu I/II/III/IV: 110/110/250/500 mA, 9/9/22/32 trạm Bảng 2.6 tr.99), "
        "frame_bus_timing (T_frame, hiệu suất khung UART/PROFIBUS/Ethernet, T_TT, T_cycle)."
    )
    timeout_s = 1.0
    input_model = BusPhyCalculatorInput
    output_model = BusPhyCalculatorOutput
    is_stub = False

    def execute(self, validated_input: BusPhyCalculatorInput) -> BusPhyCalculatorOutput:
        op = validated_input.operation
        try:
            if op == "csma_cd":
                provided = sum(
                    x is not None
                    for x in (
                        validated_input.n_bits,
                        validated_input.v_bps,
                        validated_input.length_m,
                    )
                )
                if provided < 2:
                    raise _invalid_args_error(
                        op,
                        "Cần ít nhất 2 trong (n_bits, v_bps, length_m).",
                        _BUS_PHY_HINTS,
                    )
                raw = calc_csma_cd(
                    n_bits=validated_input.n_bits,
                    v_bps=validated_input.v_bps,
                    length_m=validated_input.length_m,
                )
            elif op == "csma_ca":
                if validated_input.v_bps is None and validated_input.length_m is None:
                    raise _invalid_args_error(
                        op, "Thiếu v_bps hoặc length_m.", _BUS_PHY_HINTS
                    )
                raw = calc_csma_ca(
                    v_bps=validated_input.v_bps,
                    length_m=validated_input.length_m,
                    lookup_can=False,
                )
            elif op == "can_distance_table":
                raw = calc_csma_ca(
                    v_bps=validated_input.v_bps,
                    length_m=validated_input.length_m,
                    lookup_can=True,
                )
            elif op == "propagation_bit_time":
                if all(
                    x is None
                    for x in (
                        validated_input.f_hz,
                        validated_input.v_bps,
                        validated_input.length_m,
                        validated_input.epsilon,
                        validated_input.bandwidth_hz,
                        validated_input.signal_levels,
                        validated_input.snr_linear,
                        validated_input.snr_db,
                    )
                ):
                    raise _invalid_args_error(
                        op,
                        "Thiếu ít nhất 1 trong (f_hz, v_bps, length_m, epsilon).",
                        _BUS_PHY_HINTS,
                    )
                raw = calc_propagation_and_bit_time(
                    f_hz=validated_input.f_hz,
                    n_bits_per_symbol=validated_input.n_bits_per_symbol,
                    v_bps=validated_input.v_bps,
                    length_m=validated_input.length_m,
                    epsilon=validated_input.epsilon,
                    bandwidth_hz=validated_input.bandwidth_hz,
                    signal_levels=validated_input.signal_levels,
                    snr_linear=validated_input.snr_linear,
                    snr_db=validated_input.snr_db,
                )
            elif op == "nyquist_shannon":
                if validated_input.bandwidth_hz is None and validated_input.f_hz is None:
                    raise _invalid_args_error(
                        op, "Thiếu bandwidth_hz.", _BUS_PHY_HINTS
                    )
                if (
                    validated_input.signal_levels is None
                    and validated_input.snr_linear is None
                    and validated_input.snr_db is None
                    and validated_input.capacity_bps is None
                    and validated_input.v_bps is None
                ):
                    raise _invalid_args_error(
                        op,
                        "Thiếu signal_levels (Nyquist), snr_linear/snr_db (Shannon), hoặc capacity_bps (giải ngược).",
                        _BUS_PHY_HINTS,
                    )
                cap_mode = (
                    validated_input.sub_mode
                    if validated_input.sub_mode in {"nyquist", "shannon", "capacity"}
                    else "capacity"
                )
                raw = calc_propagation_and_bit_time(
                    f_hz=validated_input.f_hz,
                    n_bits_per_symbol=validated_input.n_bits_per_symbol,
                    v_bps=validated_input.v_bps,
                    length_m=validated_input.length_m,
                    epsilon=validated_input.epsilon,
                    bandwidth_hz=validated_input.bandwidth_hz,
                    capacity_bps=validated_input.capacity_bps,
                    signal_levels=validated_input.signal_levels,
                    snr_linear=validated_input.snr_linear,
                    snr_db=validated_input.snr_db,
                    mode=cap_mode,
                )
            elif op == "rs485_electrical":
                sub_mode = validated_input.sub_mode or (
                    "rs485_unit_loads"
                    if (
                        validated_input.v_a is None
                        and validated_input.v_b is None
                        and (
                            validated_input.unit_loads is not None
                            or validated_input.num_stations is not None
                        )
                    )
                    else "rs485"
                )
                raw = calc_rs485_and_mbp_electrical(
                    mode=sub_mode,
                    v_a=validated_input.v_a,
                    v_b=validated_input.v_b,
                    v_os=validated_input.v_os,
                    v_noise=validated_input.v_noise,
                    v_gpd=validated_input.v_gpd,
                    unit_loads=validated_input.unit_loads,
                    num_stations=validated_input.num_stations,
                )
            elif op == "mbp_power_budget":
                sub_mode = validated_input.sub_mode or "mbp_budget"
                raw = calc_rs485_and_mbp_electrical(
                    mode=sub_mode,
                    num_stations=validated_input.num_stations,
                    station_current_ma=validated_input.station_current_ma,
                    supply_limit_ma=validated_input.supply_limit_ma,
                    mbp_type=validated_input.mbp_type,
                    fde_reserve_ma=validated_input.fde_reserve_ma,
                )
            elif op == "frame_bus_timing":
                if validated_input.sub_mode:
                    sub_mode = validated_input.sub_mode
                elif validated_input.station_times is not None:
                    sub_mode = "bus_cycle"
                elif (
                    validated_input.frame_type is not None
                    or validated_input.payload_bytes is not None
                    or validated_input.data_bits is not None
                ):
                    sub_mode = "frame_efficiency"
                elif validated_input.t_sl != 0.0 or validated_input.t_sli != 0.0:
                    sub_mode = "slot_time"
                else:
                    sub_mode = "frame_time"

                if sub_mode in {"frame_time", "t_frame"}:
                    missing = [
                        k
                        for k, val in (
                            ("n_bits", validated_input.n_bits),
                            ("v_bps", validated_input.v_bps),
                        )
                        if val is None
                    ]
                    if missing:
                        raise _invalid_args_error(
                            op,
                            f"Thiếu {', '.join(missing)} cho sub_mode='frame_time'.",
                            _BUS_PHY_HINTS,
                        )
                elif sub_mode in {"bus_cycle", "t_cycle", "cycle_time"} and not validated_input.station_times:
                    raise _invalid_args_error(
                        op,
                        "Thiếu station_times cho sub_mode='bus_cycle'.",
                        _BUS_PHY_HINTS,
                    )

                if isinstance(validated_input.n_bits, float) and not validated_input.n_bits.is_integer():
                    raise _invalid_args_error(op, "n_bits phải là số nguyên bit.", _BUS_PHY_HINTS)
                raw = calc_frame_and_bus_timing(
                    mode=sub_mode,
                    n_bits=int(validated_input.n_bits or 0),
                    v_bps=validated_input.v_bps if validated_input.v_bps is not None else 1.0,
                    frame_type=validated_input.frame_type,
                    t_sl=validated_input.t_sl,
                    t_sli=validated_input.t_sli,
                    station_times=validated_input.station_times,
                    t_overhead=validated_input.t_overhead,
                    payload_bytes=validated_input.payload_bytes,
                    overhead_bytes=validated_input.overhead_bytes,
                    data_bits=validated_input.data_bits,
                    parity_bits=validated_input.parity_bits,
                    stop_bits=validated_input.stop_bits,
                    start_bits=validated_input.start_bits,
                )
            else:
                raise ValueError(f"Unsupported operation: {op!r}")
        except ToolExecutionError:
            raise
        except ValueError as exc:
            raise _invalid_args_error(op, str(exc), _BUS_PHY_HINTS) from exc
        except Exception as exc:  # noqa: BLE001
            raise ToolExecutionError(ToolErrorCode.ERR_COMPUTATION_ERROR, str(exc)) from exc

        return BusPhyCalculatorOutput(
            operation=op,
            result=raw["value"],
            unit=str(raw.get("unit") or ""),
            summary=str(raw.get("summary") or ""),
            source_page=str(raw.get("source_page") or ""),
            steps=[str(s) for s in (raw.get("steps") or [])[:6]],
            details=_split_details(raw),
        )


def create_hms_domain_tools() -> list[BaseTool]:
    """Instantiate the 2 deterministic P0 Hoàng Minh Sơn (2006) formula tools."""
    return [ErrorControlCalculatorTool(), BusPhyCalculatorTool()]
