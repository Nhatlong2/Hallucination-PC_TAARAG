"""Frame transmission timing, protocol frame efficiency, bus cycle, and safe AST math.

Implements function 10 of the 10 deterministic Hoàng Minh Sơn (2006) functions:
  10. calc_frame_and_bus_timing
"""

from __future__ import annotations

from typing import Any

from .safe_math import safe_eval_math
from .units import build_result, normalize_bitrate_bps, normalize_time_s


def calc_frame_and_bus_timing(
    mode: str,
    n_bits: int = 0,
    v_bps: float | str = 1.0,
    frame_type: str | None = None,
    t_sl: float | str = 0.0,
    t_sli: float | str = 0.0,
    station_times: list[float | str] | None = None,
    t_overhead: float | str = 0.0,
    expr: str | None = None,
    *,
    payload_bytes: int | None = None,
    overhead_bytes: int | None = None,
    data_bits: int | None = None,
    parity_bits: int = 1,
    stop_bits: float = 1.0,
    start_bits: int = 1,
    v_unit: str | None = None,
) -> dict[str, Any]:
    """Compute frame transmission time, UART/PROFIBUS/Ethernet MAC efficiency,
    slot/turnaround time T_TT, bus cycle time T_cycle, or safe AST math expression.
    """
    if not isinstance(mode, str) or not mode.strip():
        raise ValueError("mode must be a non-empty string.")
    key = mode.strip().lower()

    # --- Mode 1: Frame transmission time T_frame = N_bits / v ---
    if key in ("frame_time", "t_frame"):
        if isinstance(n_bits, bool) or n_bits <= 0:
            raise ValueError(f"n_bits must be > 0, got {n_bits}.")
        v_norm = normalize_bitrate_bps(v_bps, v_unit)
        if v_norm <= 0.0:
            raise ValueError(f"v_bps must be > 0, got {v_bps}.")
        t_frame_s = n_bits / v_norm
        steps = [
            f"Thời gian truyền khung: T_frame = N_bits / v = {n_bits} / {v_norm:g} = {t_frame_s:.6g} s "
            f"({t_frame_s * 1e3:.6g} ms | {t_frame_s * 1e6:.6g} us)."
        ]
        return build_result(
            value=t_frame_s,
            unit="s",
            summary=f"T_frame = {t_frame_s:.6g} s ({t_frame_s * 1e3:.4g} ms)",
            steps=steps,
            source_page="18, 69",
            mode="frame_time",
            n_bits=n_bits,
            v_bps=v_norm,
            t_frame_s=t_frame_s,
            t_frame_ms=t_frame_s * 1e3,
            t_frame_us=t_frame_s * 1e6,
        )

    # --- Mode 2: Protocol Frame Efficiency (UART, PROFIBUS, Ethernet MAC, Custom) ---
    if key in ("frame_efficiency", "efficiency"):
        ft = frame_type.strip().lower() if isinstance(frame_type, str) and frame_type.strip() else "custom"

        if ft in ("uart", "async"):
            d_bits = data_bits if data_bits is not None else (n_bits if n_bits > 0 else 8)
            if d_bits <= 0 or start_bits < 0 or parity_bits < 0 or stop_bits <= 0:
                raise ValueError("Invalid UART bit counts.")
            total_bits = float(start_bits + d_bits + parity_bits + stop_bits)
            eff = d_bits / total_bits
            steps = [
                f"Khung ký tự UART bất đồng bộ: {start_bits} start + {d_bits} data + {parity_bits} parity + {stop_bits:g} stop = {total_bits:g} bit.",
                f"Hiệu suất khung UART = {d_bits} / {total_bits:g} = {eff:.6f} ({eff * 100:.2f}%).",
            ]
            return build_result(
                value=eff,
                unit="ratio",
                summary=f"Hiệu suất khung UART = {eff:.4f} ({eff * 100:.2f}%)",
                steps=steps,
                source_page="69, 80",
                mode="frame_efficiency",
                frame_type="uart",
                data_bits=d_bits,
                total_bits=total_bits,
                efficiency=eff,
                percent=round(eff * 100.0, 2),
            )

        if ft in ("profibus", "profibus_dp"):
            if payload_bytes is None or payload_bytes <= 0:
                raise ValueError("PROFIBUS frame efficiency requires payload_bytes > 0.")
            ov_bytes = overhead_bytes if overhead_bytes is not None else 9  # SD2 variable frame overhead = 9 bytes
            if ov_bytes < 0:
                raise ValueError("overhead_bytes must be >= 0.")
            total_bytes = payload_bytes + ov_bytes
            byte_eff = payload_bytes / total_bytes
            uart_eff = 8.0 / 11.0  # PROFIBUS FDL uses 11-bit UART characters (1 start, 8 data, 1 even parity, 1 stop)
            bit_eff = byte_eff * uart_eff
            steps = [
                f"Khung PROFIBUS (SD2): dữ liệu = {payload_bytes} byte, điều khiển/overhead = {ov_bytes} byte -> tổng = {total_bytes} byte.",
                f"Hiệu suất theo byte = {payload_bytes} / {total_bytes} = {byte_eff:.6f} ({byte_eff * 100:.2f}%).",
                f"Tính cả đóng gói UART 11 bit/byte (8/11): hiệu suất bit thực tế = {bit_eff:.6f} ({bit_eff * 100:.2f}%).",
            ]
            return build_result(
                value=byte_eff,
                unit="ratio",
                summary=f"Hiệu suất khung PROFIBUS = {byte_eff:.4f} ({byte_eff * 100:.2f}%; gồm UART 11-bit: {bit_eff * 100:.2f}%)",
                steps=steps,
                source_page="150-154",
                mode="frame_efficiency",
                frame_type="profibus",
                payload_bytes=payload_bytes,
                overhead_bytes=ov_bytes,
                total_bytes=total_bytes,
                efficiency=byte_eff,
                effective_bit_efficiency=bit_eff,
                percent=round(byte_eff * 100.0, 2),
            )

        if ft in ("ethernet", "ethernet_mac", "ieee802.3"):
            if payload_bytes is None or payload_bytes <= 0:
                raise ValueError("Ethernet MAC frame efficiency requires payload_bytes > 0.")
            if payload_bytes > 1500:
                raise ValueError(f"Standard Ethernet IEEE 802.3 payload cannot exceed 1500 bytes, got {payload_bytes}.")
            padded_payload = max(payload_bytes, 46)
            padding_bytes = padded_payload - payload_bytes
            mac_ov = overhead_bytes if overhead_bytes is not None else 18  # 6B DA + 6B SA + 2B Len/Type + 4B FCS
            wire_ov = mac_ov + 8  # + 7B Preamble + 1B SFD
            total_mac_bytes = padded_payload + mac_ov
            total_wire_bytes = padded_payload + wire_ov
            mac_eff = payload_bytes / total_mac_bytes
            wire_eff = payload_bytes / total_wire_bytes
            steps = [
                f"Khung Ethernet MAC (IEEE 802.3): dữ liệu hữu ích = {payload_bytes} byte (đệm = {padding_bytes} byte để đạt tối thiểu 46 byte).",
                f"Overhead MAC = {mac_ov} byte -> tổng khung MAC = {total_mac_bytes} byte => hiệu suất MAC = {mac_eff:.6f} ({mac_eff * 100:.2f}%).",
                f"Tính cả Preamble+SFD (+8 byte, tổng {total_wire_bytes} byte): hiệu suất đường truyền = {wire_eff:.6f} ({wire_eff * 100:.2f}%).",
            ]
            return build_result(
                value=mac_eff,
                unit="ratio",
                summary=f"Hiệu suất khung Ethernet MAC = {mac_eff:.4f} ({mac_eff * 100:.2f}%; gồm Preamble+SFD: {wire_eff * 100:.2f}%)",
                steps=steps,
                source_page="210-215",
                mode="frame_efficiency",
                frame_type="ethernet_mac",
                payload_bytes=payload_bytes,
                padding_bytes=padding_bytes,
                overhead_bytes=mac_ov,
                total_mac_bytes=total_mac_bytes,
                total_wire_bytes=total_wire_bytes,
                efficiency=mac_eff,
                wire_efficiency=wire_eff,
                percent=round(mac_eff * 100.0, 2),
            )

        # Custom efficiency
        if data_bits is not None and n_bits > 0:
            if data_bits <= 0 or data_bits > n_bits:
                raise ValueError("data_bits must be in (0, n_bits].")
            eff = data_bits / n_bits
            return build_result(
                value=eff,
                unit="ratio",
                summary=f"Hiệu suất khung = {data_bits}/{n_bits} = {eff:.4f} ({eff * 100:.2f}%)",
                steps=[f"Hiệu suất khung = {data_bits} / {n_bits} = {eff:.6f}."],
                source_page="69",
                mode="frame_efficiency",
                frame_type="custom",
                data_bits=data_bits,
                n_bits=n_bits,
                efficiency=eff,
                percent=round(eff * 100.0, 2),
            )
        if payload_bytes is not None and overhead_bytes is not None:
            if payload_bytes <= 0 or overhead_bytes < 0:
                raise ValueError("payload_bytes must be > 0 and overhead_bytes >= 0.")
            total_b = payload_bytes + overhead_bytes
            eff = payload_bytes / total_b
            return build_result(
                value=eff,
                unit="ratio",
                summary=f"Hiệu suất khung = {payload_bytes}/{total_b} = {eff:.4f} ({eff * 100:.2f}%)",
                steps=[f"Hiệu suất khung = {payload_bytes} / ({payload_bytes} + {overhead_bytes}) = {eff:.6f}."],
                source_page="69",
                mode="frame_efficiency",
                frame_type="custom",
                payload_bytes=payload_bytes,
                overhead_bytes=overhead_bytes,
                total_bytes=total_b,
                efficiency=eff,
                percent=round(eff * 100.0, 2),
            )
        raise ValueError(
            f"Unsupported frame_type {frame_type!r} or missing payload/bit parameters."
        )

    # --- Mode 3: Slot / Turnaround Time T_TT = T_SL + T_SLi ---
    if key in ("slot_time", "t_tt", "turnaround"):
        tsl_s = normalize_time_s(t_sl)
        tsli_s = normalize_time_s(t_sli)
        if tsl_s < 0.0 or tsli_s < 0.0:
            raise ValueError("t_sl and t_sli must be >= 0.")
        t_tt = tsl_s + tsli_s
        steps = [
            f"Thời gian khe / đáp ứng T_TT = T_SL + T_SLi = {tsl_s:g} + {tsli_s:g} = {t_tt:.6g} s ({t_tt * 1e3:.6g} ms).",
        ]
        return build_result(
            value=t_tt,
            unit="s",
            summary=f"T_TT = {t_tt:.6g} s ({t_tt * 1e3:.4g} ms)",
            steps=steps,
            source_page="63-65",
            mode="slot_time",
            t_sl_s=tsl_s,
            t_sli_s=tsli_s,
            t_tt_s=t_tt,
            t_tt_ms=t_tt * 1e3,
            t_tt_us=t_tt * 1e6,
        )

    # --- Mode 4: Bus Cycle Time T_cycle = sum(T_station) + T_overhead ---
    if key in ("bus_cycle", "t_cycle", "cycle_time"):
        if not station_times:
            raise ValueError("bus_cycle mode requires a non-empty station_times list.")
        parsed_times = [normalize_time_s(t) for t in station_times]
        if any(t < 0.0 for t in parsed_times):
            raise ValueError("All station_times must be >= 0.")
        ov_s = normalize_time_s(t_overhead)
        if ov_s < 0.0:
            raise ValueError("t_overhead must be >= 0.")
        sum_st = sum(parsed_times)
        t_cycle = sum_st + ov_s
        steps = [
            f"Chu kỳ bus T_cycle = sum(T_station) + T_overhead với {len(parsed_times)} trạm.",
            f"Tổng thời gian các trạm = {sum_st:.6g} s, thời gian phụ trợ T_overhead = {ov_s:.6g} s.",
            f"T_cycle = {t_cycle:.6g} s ({t_cycle * 1e3:.6g} ms).",
        ]
        return build_result(
            value=t_cycle,
            unit="s",
            summary=f"T_cycle = {t_cycle:.6g} s ({t_cycle * 1e3:.4g} ms, {len(parsed_times)} trạm)",
            steps=steps,
            source_page="63-65, 160",
            mode="bus_cycle",
            station_count=len(parsed_times),
            station_times_s=parsed_times,
            sum_station_times_s=sum_st,
            t_overhead_s=ov_s,
            t_cycle_s=t_cycle,
            t_cycle_ms=t_cycle * 1e3,
        )

    # --- Mode 5: Safe AST Arithmetic Evaluator ---
    if key in ("math", "expr", "eval_math", "ast_math"):
        if not expr:
            raise ValueError("math mode requires a non-empty expr string.")
        val = safe_eval_math(expr)
        steps = [f"Tính toán biểu thức số học an toàn (AST whitelist): {expr} = {val:g}."]
        return build_result(
            value=val,
            unit="dimensionless",
            summary=f"{expr} = {val:g}",
            steps=steps,
            source_page="AST-0B",
            mode="math",
            expr=expr,
        )

    raise ValueError(
        f"Unsupported mode {mode!r}. Use 'frame_time', 'frame_efficiency', 'slot_time', 'bus_cycle', or 'math'."
    )
