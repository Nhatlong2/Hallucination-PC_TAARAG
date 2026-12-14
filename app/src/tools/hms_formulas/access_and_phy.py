"""Bus access (CSMA/CD, CSMA/CA), propagation/channel capacity, and PHY electrical functions.

Implements 4 of the 10 deterministic Hoàng Minh Sơn (2006) functions:
  4. calc_csma_cd (p. 64)
  5. calc_csma_ca (p. 66, Section 4.2 CAN table)
  6. calc_propagation_and_bit_time (pp. 18-19 + Section 3.1 pp. 102-103 Nyquist/Shannon)
  7. calc_rs485_and_mbp_electrical (pp. 84, 93 + Table 2.6 p. 99 MBP FDE 9 mA reserve)
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, NamedTuple

from .units import (
    SIMPLIFIED_PROPAGATION_SPEED_M_S,
    SPEED_OF_LIGHT_M_S,
    build_result,
    normalize_bitrate_bps,
    normalize_current_ma,
    normalize_frequency_hz,
    normalize_length_m,
    normalize_voltage_v,
)

# CAN speed vs. maximum bus length lookup table (Hoàng Minh Sơn, Section 4.2)
CAN_SPEED_DISTANCE_TABLE: dict[int, int] = {
    1_000_000: 40,
    500_000: 100,
    250_000: 250,
    125_000: 500,
    50_000: 1000,
    20_000: 2500,
    10_000: 5000,
}


class _MBPSupply(NamedTuple):
    protection: str
    voltage_v: float
    current_ma: float
    power_w: float
    max_stations: int


# Hoàng Minh Sơn (2006), Table 2.6, p. 99. Rated station counts are
# independent of the arithmetic current budget after the FDE reserve.
_MBP_TABLE = {
    "type_i": _MBPSupply("EEx ia/ib IIC", 13.5, 110.0, 1.8, 9),
    "type_ii": _MBPSupply("EEx ib IIC", 13.5, 110.0, 1.8, 9),
    "type_iii": _MBPSupply("EEx ib IIB", 13.5, 250.0, 4.2, 22),
    "type_iv": _MBPSupply("Non-Ex", 24.0, 500.0, 12.0, 32),
}
_MBP_ALIASES = {
    **dict.fromkeys(("i", "1", "type1", "type_1", "ex_ia", "iic"), "type_i"),
    **dict.fromkeys(("ii", "2", "type2", "type_2", "ex_ib"), "type_ii"),
    **dict.fromkeys(("iii", "3", "type3", "type_3", "iib"), "type_iii"),
    **dict.fromkeys(("iv", "4", "type4", "type_4", "non_ex"), "type_iv"),
}
MBP_SUPPLY_LIMITS_MA: dict[str, float] = {
    **{key: spec.current_ma for key, spec in _MBP_TABLE.items()},
    **{alias: _MBP_TABLE[key].current_ma for alias, key in _MBP_ALIASES.items()},
}


def calc_csma_cd(
    n_bits: int | float | None = None,
    v_bps: float | str | None = 0.0,
    length_m: float | str | None = None,
    *,
    k: float = 0.67,
    v_unit: str | None = None,
    length_unit: str | None = None,
) -> dict[str, Any]:
    """CSMA/CD collision detection condition: n/v > 2*T_s <=> l*v < 10^8 * n (p. 64).

    Returns both the textbook simplified propagation speed (2e8 m/s) and the
    physical cable velocity (v_p = k * c, default k = 0.67, c = 3e8 m/s).
    """
    if isinstance(n_bits, bool) or isinstance(k, bool):
        raise ValueError("n_bits and k must be numeric, not bool.")
    if k <= 0.0 or k > 1.0:
        raise ValueError(f"Velocity factor k must be in (0, 1], got {k}.")

    n_val: float | None = None
    if n_bits is not None:
        n_val = float(n_bits)
        if n_val <= 0.0:
            raise ValueError(f"Frame length n_bits must be > 0, got {n_bits}.")

    v_val: float | None = None
    if v_bps is not None:
        v_parsed = normalize_bitrate_bps(v_bps, v_unit)
        if v_parsed < 0.0:
            raise ValueError(f"Bitrate v_bps must be > 0, got {v_bps}.")
        if v_parsed > 0.0:
            v_val = v_parsed

    l_val: float | None = None
    if length_m is not None:
        l_val = normalize_length_m(length_m, length_unit)
        if l_val <= 0.0:
            raise ValueError(f"Cable length length_m must be > 0, got {length_m}.")

    v_p_simple = SIMPLIFIED_PROPAGATION_SPEED_M_S
    v_p_phys = k * SPEED_OF_LIGHT_M_S

    unknowns = sum(x is None for x in (n_val, v_val, l_val))
    if unknowns > 1:
        raise ValueError(
            "calc_csma_cd requires at least two of (n_bits, v_bps, length_m)."
        )

    # Case 1: Solve for minimum frame length n_bits
    if n_val is None:
        assert v_val is not None and l_val is not None
        t_s_simple = l_val / v_p_simple
        t_s_phys = l_val / v_p_phys
        n_min_simple = (l_val * v_val) / 1e8
        n_min_phys = (2.0 * l_val * v_val) / v_p_phys
        steps = [
            f"Điều kiện phát hiện xung đột CSMA/CD (tr. 64): n/v > 2*T_s <=> l*v < 10^8 * n.",
            f"Công thức rút gọn (v_p = 2e8 m/s): T_s = {t_s_simple:.6g} s => n_min = l*v / 10^8 = {n_min_simple:.6g} bit.",
            f"Công thức vật lý (k = {k}, v_p = {v_p_phys:.6g} m/s): T_s = {t_s_phys:.6g} s => n_min = {n_min_phys:.6g} bit (làm tròn lên: {math.ceil(n_min_phys)} bit).",
        ]
        return build_result(
            value=n_min_simple,
            unit="bits",
            summary=f"CSMA/CD: n >= {n_min_simple:.6g} bit (vật lý k={k}: {n_min_phys:.2f} bit)",
            steps=steps,
            source_page="64",
            solved_for="n_bits",
            v_bps=v_val,
            length_m=l_val,
            n_min_simplified=n_min_simple,
            n_min_physical=n_min_phys,
            n_min_physical_ceil=math.ceil(n_min_phys),
            simplified={
                "v_p_m_s": v_p_simple,
                "t_s_s": t_s_simple,
                "two_t_s_s": 2.0 * t_s_simple,
                "n_min_bits": n_min_simple,
            },
            physical={
                "k": k,
                "v_p_m_s": v_p_phys,
                "t_s_s": t_s_phys,
                "two_t_s_s": 2.0 * t_s_phys,
                "n_min_bits": n_min_phys,
                "n_min_bits_ceil": math.ceil(n_min_phys),
            },
        )

    # Case 2: Solve for maximum cable length length_m
    if l_val is None:
        assert n_val is not None and v_val is not None
        l_max_simple = (1e8 * n_val) / v_val
        l_max_phys = (n_val * v_p_phys) / (2.0 * v_val)
        t_frame = n_val / v_val
        steps = [
            f"Điều kiện CSMA/CD (tr. 64): l_max = 10^8 * n / v (với v_p = 2e8 m/s).",
            f"Với n = {n_val:g} bit, v = {v_val:g} bit/s (T_frame = {t_frame:.6g} s):",
            f"Rút gọn (2e8 m/s): l_max = {l_max_simple:.6g} m; Vật lý (k = {k}): l_max = {l_max_phys:.6g} m.",
        ]
        return build_result(
            value=l_max_simple,
            unit="m",
            summary=f"CSMA/CD: l_max = {l_max_simple:.6g} m (vật lý k={k}: {l_max_phys:.2f} m)",
            steps=steps,
            source_page="64",
            solved_for="length_m",
            n_bits=n_val,
            v_bps=v_val,
            t_frame_s=t_frame,
            l_max_simplified=l_max_simple,
            l_max_physical=l_max_phys,
            simplified={"v_p_m_s": v_p_simple, "l_max_m": l_max_simple},
            physical={"k": k, "v_p_m_s": v_p_phys, "l_max_m": l_max_phys},
        )

    # Case 3: Solve for maximum bitrate v_bps
    if v_val is None:
        assert n_val is not None and l_val is not None
        v_max_simple = (1e8 * n_val) / l_val
        v_max_phys = (n_val * v_p_phys) / (2.0 * l_val)
        steps = [
            f"Điều kiện CSMA/CD (tr. 64): v_max = 10^8 * n / l (với v_p = 2e8 m/s).",
            f"Rút gọn (2e8 m/s): v_max = {v_max_simple:.6g} bit/s; Vật lý (k = {k}): v_max = {v_max_phys:.6g} bit/s.",
        ]
        return build_result(
            value=v_max_simple,
            unit="bps",
            summary=f"CSMA/CD: v_max = {v_max_simple:.6g} bit/s (vật lý k={k}: {v_max_phys:.6g} bit/s)",
            steps=steps,
            source_page="64",
            solved_for="v_bps",
            n_bits=n_val,
            length_m=l_val,
            v_max_simplified=v_max_simple,
            v_max_physical=v_max_phys,
            simplified={"v_p_m_s": v_p_simple, "v_max_bps": v_max_simple},
            physical={"k": k, "v_p_m_s": v_p_phys, "v_max_bps": v_max_phys},
        )

    # Case 4: Verify condition when all 3 are provided
    t_frame = n_val / v_val
    t_s_simple = l_val / v_p_simple
    t_s_phys = l_val / v_p_phys
    two_t_s_simple = 2.0 * t_s_simple
    two_t_s_phys = 2.0 * t_s_phys
    n_min_simple = (l_val * v_val) / 1e8
    n_min_phys = (2.0 * l_val * v_val) / v_p_phys
    l_max_simple = (1e8 * n_val) / v_val
    l_max_phys = (n_val * v_p_phys) / (2.0 * v_val)

    sat_simple = t_frame >= two_t_s_simple - 1e-15
    sat_strict_simple = t_frame > two_t_s_simple + 1e-15
    sat_phys = t_frame >= two_t_s_phys - 1e-15

    steps = [
        f"Kiểm tra điều kiện CSMA/CD (tr. 64): n/v >= 2*T_s với n = {n_val:g} bit, v = {v_val:g} bit/s, l = {l_val:g} m.",
        f"T_frame = n/v = {t_frame:.6g} s.",
        f"Rút gọn (2e8 m/s): 2*T_s = {two_t_s_simple:.6g} s (n_min = {n_min_simple:.6g} bit) -> {'ĐẠT' if sat_simple else 'KHÔNG ĐẠT'}.",
        f"Vật lý (k = {k}): 2*T_s = {two_t_s_phys:.6g} s (n_min = {n_min_phys:.6g} bit) -> {'ĐẠT' if sat_phys else 'KHÔNG ĐẠT'}.",
    ]
    return build_result(
        value=sat_simple,
        unit="bool",
        summary=f"CSMA/CD kiểm tra: {'ĐẠT' if sat_simple else 'KHÔNG ĐẠT'} (T_frame={t_frame:.4g}s vs 2*T_s={two_t_s_simple:.4g}s)",
        steps=steps,
        source_page="64",
        solved_for="verify",
        n_bits=n_val,
        v_bps=v_val,
        length_m=l_val,
        t_frame_s=t_frame,
        n_min_simplified=n_min_simple,
        n_min_physical=n_min_phys,
        l_max_simplified=l_max_simple,
        l_max_physical=l_max_phys,
        satisfied_simplified=sat_simple,
        strictly_satisfied_simplified=sat_strict_simple,
        satisfied_physical=sat_phys,
        simplified={
            "v_p_m_s": v_p_simple,
            "t_s_s": t_s_simple,
            "two_t_s_s": two_t_s_simple,
            "n_min_bits": n_min_simple,
            "l_max_m": l_max_simple,
            "satisfied": sat_simple,
        },
        physical={
            "k": k,
            "v_p_m_s": v_p_phys,
            "t_s_s": t_s_phys,
            "two_t_s_s": two_t_s_phys,
            "n_min_bits": n_min_phys,
            "l_max_m": l_max_phys,
            "satisfied": sat_phys,
        },
    )


def calc_csma_ca(
    v_bps: float | str | None = None,
    length_m: float | str | None = None,
    lookup_can: bool = False,
    *,
    k: float = 0.67,
    v_unit: str | None = None,
    length_unit: str | None = None,
) -> dict[str, Any]:
    """CSMA/CA bitwise arbitration (1/v > 2*T_s <=> l*v < 10^8, p. 66) & CAN table (Sec. 4.2)."""
    if isinstance(lookup_can, bool) is False:
        raise ValueError("lookup_can must be a boolean.")
    if isinstance(k, bool) or k <= 0.0 or k > 1.0:
        raise ValueError(f"Velocity factor k must be in (0, 1], got {k}.")

    v_val: float | None = None
    if v_bps is not None:
        v_val = normalize_bitrate_bps(v_bps, v_unit)
        if v_val <= 0.0:
            raise ValueError(f"Bitrate v_bps must be > 0, got {v_bps}.")

    l_val: float | None = None
    if length_m is not None:
        l_val = normalize_length_m(length_m, length_unit)
        if l_val <= 0.0:
            raise ValueError(f"Cable length length_m must be > 0, got {length_m}.")

    v_p_simple = SIMPLIFIED_PROPAGATION_SPEED_M_S
    v_p_phys = k * SPEED_OF_LIGHT_M_S

    if lookup_can:
        if v_val is None and l_val is None:
            return build_result(
                value=dict(CAN_SPEED_DISTANCE_TABLE),
                unit="bps->m",
                summary="Bảng tra tốc độ truyền và chiều dài tối đa bus CAN (Mục 4.2).",
                steps=[
                    "Bảng CAN (Mục 4.2): 1 Mbit/s->40m, 500 kbit/s->100m, 250 kbit/s->250m, 125 kbit/s->500m, 50 kbit/s->1000m, 20 kbit/s->2500m, 10 kbit/s->5000m."
                ],
                source_page="66, Section 4.2",
                can_table=dict(CAN_SPEED_DISTANCE_TABLE),
            )

        if v_val is not None and l_val is None:
            v_int = int(round(v_val))
            theoretical_l_max = 1e8 / v_val
            exact_match = v_int in CAN_SPEED_DISTANCE_TABLE
            if exact_match:
                can_max_m = CAN_SPEED_DISTANCE_TABLE[v_int]
                steps = [
                    f"Tra bảng CAN (Mục 4.2): tại tốc độ {v_int:,} bit/s, chiều dài bus tối đa = {can_max_m} m.",
                    f"So sánh giới hạn lý thuyết CSMA/CA (l*v < 10^8, tr. 66): l < {theoretical_l_max:.6g} m (thực tế CAN ngắn hơn do trễ phần cứng & lấy mẫu bit).",
                ]
            else:
                # Choose closest higher-or-equal standard speed (conservative distance limit)
                supported = sorted(CAN_SPEED_DISTANCE_TABLE.keys())
                chosen_speed = next((s for s in supported if s >= v_val), supported[-1])
                can_max_m = CAN_SPEED_DISTANCE_TABLE[chosen_speed]
                steps = [
                    f"Tốc độ {v_val:g} bit/s không nằm trong bậc chuẩn CAN; lấy bậc gần nhất an toàn {chosen_speed:,} bit/s -> {can_max_m} m.",
                    f"Giới hạn lý thuyết CSMA/CA (l*v < 10^8): l < {theoretical_l_max:.6g} m.",
                ]
            return build_result(
                value=can_max_m,
                unit="m",
                summary=f"CAN tại {v_val:g} bit/s: chiều dài tối đa = {can_max_m} m (lý thuyết CSMA/CA < {theoretical_l_max:.6g} m)",
                steps=steps,
                source_page="66, Section 4.2",
                v_bps=v_val,
                exact_table_match=exact_match,
                can_max_length_m=can_max_m,
                theoretical_l_max_m=theoretical_l_max,
                can_table=dict(CAN_SPEED_DISTANCE_TABLE),
            )

        if l_val is not None and v_val is None:
            eligible = [spd for spd, dist in CAN_SPEED_DISTANCE_TABLE.items() if dist >= l_val]
            if not eligible:
                raise ValueError(
                    f"Length {l_val} m exceeds maximum standard CAN bus length (5000 m at 10 kbit/s)."
                )
            max_speed = max(eligible)
            steps = [
                f"Tra bảng CAN (Mục 4.2) với chiều dài cáp l = {l_val:g} m: tốc độ tối đa cho phép = {max_speed:,} bit/s (hỗ trợ đến {CAN_SPEED_DISTANCE_TABLE[max_speed]} m).",
            ]
            return build_result(
                value=max_speed,
                unit="bps",
                summary=f"CAN với chiều dài {l_val:g} m: tốc độ tối đa = {max_speed:,} bit/s",
                steps=steps,
                source_page="66, Section 4.2",
                length_m=l_val,
                can_max_v_bps=max_speed,
                can_table=dict(CAN_SPEED_DISTANCE_TABLE),
            )

        # Both given with lookup_can=True: verify against CAN table
        assert v_val is not None and l_val is not None
        v_int = int(round(v_val))
        supported = sorted(CAN_SPEED_DISTANCE_TABLE.keys())
        chosen_speed = v_int if v_int in CAN_SPEED_DISTANCE_TABLE else next(
            (s for s in supported if s >= v_val), supported[-1]
        )
        can_limit_m = CAN_SPEED_DISTANCE_TABLE[chosen_speed]
        within_can = l_val <= can_limit_m
        within_theory = (l_val * v_val) < 1e8
        return build_result(
            value=within_can,
            unit="bool",
            summary=f"CAN ({v_val:g} bit/s, {l_val:g} m): {'ĐẠT' if within_can else 'VƯỢT NGƯỠNG'} (giới hạn CAN = {can_limit_m} m)",
            steps=[
                f"Giới hạn CAN chuẩn ở {chosen_speed:,} bit/s là {can_limit_m} m; chiều dài yêu cầu {l_val:g} m -> {'ĐẠT' if within_can else 'KHÔNG ĐẠT'}.",
            ],
            source_page="66, Section 4.2",
            v_bps=v_val,
            length_m=l_val,
            can_max_length_m=can_limit_m,
            within_can_limit=within_can,
            satisfied_theoretical=within_theory,
            can_table=dict(CAN_SPEED_DISTANCE_TABLE),
        )

    # Theoretical CSMA/CA bitwise arbitration (p. 66)
    if v_val is None and l_val is None:
        raise ValueError("calc_csma_ca requires v_bps, length_m, or lookup_can=True.")

    if l_val is None:
        assert v_val is not None
        l_max_simple = 1e8 / v_val
        l_max_phys = v_p_phys / (2.0 * v_val)
        can_rec = CAN_SPEED_DISTANCE_TABLE.get(int(round(v_val)))
        steps = [
            "Điều kiện phân xử bit CSMA/CA (tr. 66): 1/v > 2*T_s <=> l*v < 10^8.",
            f"Với v = {v_val:g} bit/s: l < 10^8 / v = {l_max_simple:.6g} m (vật lý k = {k}: l < {l_max_phys:.6g} m).",
        ]
        if can_rec is not None:
            steps.append(f"Lưu ý thực tế CAN (Mục 4.2) ở {int(round(v_val)):,} bit/s: giới hạn chuẩn = {can_rec} m.")
        return build_result(
            value=l_max_simple,
            unit="m",
            summary=f"CSMA/CA: l < {l_max_simple:.6g} m (vật lý k={k}: {l_max_phys:.2f} m)",
            steps=steps,
            source_page="66",
            v_bps=v_val,
            l_max_simplified=l_max_simple,
            l_max_physical=l_max_phys,
            can_recommended_m=can_rec,
            simplified={"v_p_m_s": v_p_simple, "l_max_m": l_max_simple},
            physical={"k": k, "v_p_m_s": v_p_phys, "l_max_m": l_max_phys},
            can_table=dict(CAN_SPEED_DISTANCE_TABLE),
        )

    if v_val is None:
        assert l_val is not None
        v_max_simple = 1e8 / l_val
        v_max_phys = v_p_phys / (2.0 * l_val)
        steps = [
            "Điều kiện phân xử bit CSMA/CA (tr. 66): l*v < 10^8 => v < 10^8 / l.",
            f"Với l = {l_val:g} m: v < {v_max_simple:.6g} bit/s (vật lý k = {k}: v < {v_max_phys:.6g} bit/s).",
        ]
        return build_result(
            value=v_max_simple,
            unit="bps",
            summary=f"CSMA/CA: v < {v_max_simple:.6g} bit/s (vật lý k={k}: {v_max_phys:.6g} bit/s)",
            steps=steps,
            source_page="66",
            length_m=l_val,
            v_max_simplified=v_max_simple,
            v_max_physical=v_max_phys,
            simplified={"v_p_m_s": v_p_simple, "v_max_bps": v_max_simple},
            physical={"k": k, "v_p_m_s": v_p_phys, "v_max_bps": v_max_phys},
            can_table=dict(CAN_SPEED_DISTANCE_TABLE),
        )

    # Both v_val and l_val given: verify l * v < 10^8
    t_bit = 1.0 / v_val
    two_t_s_simple = 2.0 * (l_val / v_p_simple)
    two_t_s_phys = 2.0 * (l_val / v_p_phys)
    sat_simple = (l_val * v_val) < 1e8
    sat_phys = t_bit > two_t_s_phys
    steps = [
        f"Kiểm tra điều kiện CSMA/CA (tr. 66): l*v < 10^8 với l = {l_val:g} m, v = {v_val:g} bit/s.",
        f"l*v = {l_val * v_val:.6g} {'<' if sat_simple else '>='} 10^8 -> {'ĐẠT' if sat_simple else 'KHÔNG ĐẠT'}.",
    ]
    return build_result(
        value=sat_simple,
        unit="bool",
        summary=f"CSMA/CA kiểm tra: {'ĐẠT' if sat_simple else 'KHÔNG ĐẠT'} (l*v = {l_val*v_val:.4g} vs 1e8)",
        steps=steps,
        source_page="66",
        v_bps=v_val,
        length_m=l_val,
        t_bit_s=t_bit,
        l_max_simplified=1e8 / v_val,
        l_max_physical=v_p_phys / (2.0 * v_val),
        satisfied_simplified=sat_simple,
        satisfied_physical=sat_phys,
        simplified={"v_p_m_s": v_p_simple, "two_t_s_s": two_t_s_simple, "satisfied": sat_simple},
        physical={"k": k, "v_p_m_s": v_p_phys, "two_t_s_s": two_t_s_phys, "satisfied": sat_phys},
        can_table=dict(CAN_SPEED_DISTANCE_TABLE),
    )


def calc_propagation_and_bit_time(
    f_hz: float | str | None = None,
    n_bits_per_symbol: float = 1.0,
    v_bps: float | str | None = None,
    length_m: float | str | None = None,
    epsilon: float | None = None,
    *,
    bandwidth_hz: float | str | None = None,
    capacity_bps: float | str | None = None,
    signal_levels: float | None = None,
    snr_linear: float | None = None,
    snr_db: float | None = None,
    mode: str | None = None,
    f_unit: str | None = None,
    v_unit: str | None = None,
    length_unit: str | None = None,
    bandwidth_unit: str | None = None,
) -> dict[str, Any]:
    """Propagation delay, bit time (pp. 18-19) & Nyquist/Shannon channel capacity (pp. 102-103)."""
    mode_key = mode.strip().lower() if isinstance(mode, str) and mode.strip() else None

    # --- Branch B: Channel Capacity (Nyquist & Shannon, Section 3.1 pp. 102-103) ---
    is_capacity = (
        mode_key in ("nyquist", "shannon", "capacity")
        or bandwidth_hz is not None
        or capacity_bps is not None
        or signal_levels is not None
        or snr_linear is not None
        or snr_db is not None
    )
    if is_capacity:
        raw_bw = bandwidth_hz if bandwidth_hz is not None else f_hz
        if raw_bw is None:
            raise ValueError("Nyquist/Shannon capacity requires bandwidth_hz (or f_hz).")
        h_hz = normalize_frequency_hz(raw_bw, bandwidth_unit or f_unit)
        if h_hz <= 0.0:
            raise ValueError(f"Bandwidth H must be > 0, got {raw_bw}.")

        raw_cap = capacity_bps if capacity_bps is not None else v_bps
        if (
            raw_cap is not None
            and signal_levels is None
            and snr_linear is None
            and snr_db is None
        ):
            c_bps = normalize_bitrate_bps(raw_cap, v_unit)
            if c_bps <= 0.0:
                raise ValueError(f"Channel capacity C must be > 0, got {raw_cap}.")
            exp_nyq = c_bps / (2.0 * h_hz)
            exp_sha = c_bps / h_hz
            if exp_sha > 100.0 or exp_nyq > 100.0:
                raise ValueError("Capacity-to-bandwidth ratio exceeds finite inverse bound.")
            inv_levels = 2.0 ** exp_nyq
            inv_snr_lin = (2.0 ** exp_sha) - 1.0
            inv_snr_db = 10.0 * math.log10(inv_snr_lin) if inv_snr_lin > 0.0 else float("-inf")
            inv_steps: list[str] = []
            if mode_key in (None, "capacity", "nyquist"):
                inv_steps.append(
                    f"Giải ngược Nyquist (tr. 102): X = 2^(C / (2*H)) = 2^({c_bps:g} / (2*{h_hz:g})) = {inv_levels:.6g} mức."
                )
            if mode_key in (None, "capacity", "shannon"):
                inv_steps.append(
                    f"Giải ngược Shannon (tr. 103): S/N = 2^(C / H) - 1 = 2^({c_bps:g} / {h_hz:g}) - 1 = {inv_snr_lin:.6g} ({inv_snr_db:.4g} dB)."
                )
            if mode_key == "nyquist":
                return build_result(
                    value=inv_levels,
                    unit="levels",
                    summary=f"Số mức trạng thái tín hiệu Nyquist: X = {inv_levels:.6g} mức (C = {c_bps:g} bit/s, H = {h_hz:g} Hz)",
                    steps=inv_steps,
                    source_page="102",
                    bandwidth_hz=h_hz,
                    capacity_bps=c_bps,
                    signal_levels=inv_levels,
                    inverse_solved=True,
                )
            if mode_key == "shannon":
                return build_result(
                    value=inv_snr_lin,
                    unit="ratio",
                    summary=f"Tỷ số S/N tối thiểu Shannon: S/N = {inv_snr_lin:.6g} ({inv_snr_db:.4g} dB) với C = {c_bps:g} bit/s, H = {h_hz:g} Hz",
                    steps=inv_steps,
                    source_page="103",
                    bandwidth_hz=h_hz,
                    capacity_bps=c_bps,
                    snr_linear=inv_snr_lin,
                    snr_db=inv_snr_db,
                    inverse_solved=True,
                )
            return build_result(
                value={"signal_levels": inv_levels, "snr_linear": inv_snr_lin, "snr_db": inv_snr_db},
                unit="inverse_parameters",
                summary=f"Giải ngược Nyquist X = {inv_levels:.6g} mức; Shannon S/N = {inv_snr_lin:.6g} ({inv_snr_db:.4g} dB)",
                steps=inv_steps,
                source_page="102-103",
                bandwidth_hz=h_hz,
                capacity_bps=c_bps,
                signal_levels=inv_levels,
                snr_linear=inv_snr_lin,
                snr_db=inv_snr_db,
                inverse_solved=True,
            )

        nyquist_bps: float | None = None
        shannon_bps: float | None = None
        resolved_snr_lin: float | None = None
        resolved_snr_db: float | None = None
        steps: list[str] = []

        if mode_key == "nyquist" or signal_levels is not None:
            if signal_levels is None or isinstance(signal_levels, bool) or signal_levels <= 1.0:
                raise ValueError("Nyquist capacity requires signal_levels (X) > 1.")
            nyquist_bps = 2.0 * h_hz * math.log2(float(signal_levels))
            steps.append(
                f"Định lý Nyquist (Mục 3.1, tr. 102): C = 2 * H * log2(X) = 2 * {h_hz:g} * log2({signal_levels:g}) = {nyquist_bps:.6g} bit/s."
            )

        if mode_key == "shannon" or snr_linear is not None or snr_db is not None:
            if snr_linear is not None and snr_db is not None:
                raise ValueError("Provide either snr_linear or snr_db, not both.")
            if snr_db is not None:
                if isinstance(snr_db, bool):
                    raise ValueError("snr_db must be numeric.")
                resolved_snr_db = float(snr_db)
                if not math.isfinite(resolved_snr_db) or resolved_snr_db > 1000:
                    raise ValueError("snr_db must be finite and <= 1000 dB. Use snr_linear for a ratio.")
                resolved_snr_lin = 10.0 ** (resolved_snr_db / 10.0)
                steps.append(f"Đổi SNR từ dB sang tuyến tính: S/N = 10^({resolved_snr_db:g}/10) = {resolved_snr_lin:.6g}.")
            elif snr_linear is not None:
                if isinstance(snr_linear, bool) or snr_linear < 0.0:
                    raise ValueError(f"snr_linear (S/N) must be >= 0, got {snr_linear}.")
                resolved_snr_lin = float(snr_linear)
                resolved_snr_db = (
                    10.0 * math.log10(resolved_snr_lin) if resolved_snr_lin > 0.0 else float("-inf")
                )
            else:
                raise ValueError("Shannon capacity requires snr_linear or snr_db.")

            shannon_bps = h_hz * math.log2(1.0 + resolved_snr_lin)
            steps.append(
                f"Định lý Shannon (Mục 3.1, tr. 103): C = H * log2(1 + S/N) = {h_hz:g} * log2(1 + {resolved_snr_lin:.6g}) = {shannon_bps:.6g} bit/s."
            )

        if nyquist_bps is None and shannon_bps is None:
            raise ValueError("Specify signal_levels (Nyquist) and/or snr_linear/snr_db (Shannon).")

        if mode_key == "nyquist" or (nyquist_bps is not None and shannon_bps is None):
            assert nyquist_bps is not None
            primary = nyquist_bps
            summary = f"Dung lượng kênh Nyquist: C = {nyquist_bps:.6g} bit/s (H = {h_hz:g} Hz, X = {signal_levels:g})"
        elif mode_key == "shannon" or (shannon_bps is not None and nyquist_bps is None):
            assert shannon_bps is not None
            primary = shannon_bps
            summary = f"Dung lượng kênh Shannon: C = {shannon_bps:.6g} bit/s (H = {h_hz:g} Hz, S/N = {resolved_snr_lin:.4g})"
        else:
            assert nyquist_bps is not None and shannon_bps is not None
            primary = min(nyquist_bps, shannon_bps)
            steps.append(f"Dung lượng cực đại thực tế = min(C_Nyquist, C_Shannon) = {primary:.6g} bit/s.")
            summary = (
                f"Nyquist = {nyquist_bps:.4g} bit/s, Shannon = {shannon_bps:.4g} bit/s "
                f"=> giới hạn = {primary:.4g} bit/s"
            )

        return build_result(
            value=primary,
            unit="bps",
            summary=summary,
            steps=steps,
            source_page="102-103",
            bandwidth_hz=h_hz,
            signal_levels=signal_levels,
            snr_linear=resolved_snr_lin,
            snr_db=resolved_snr_db,
            nyquist_capacity_bps=nyquist_bps,
            shannon_capacity_bps=shannon_bps,
            capacity_kbps=primary / 1e3,
            capacity_mbps=primary / 1e6,
        )

    # --- Branch A: Bit time, baud rate, dielectric velocity factor & propagation delay (pp. 18-19) ---
    if isinstance(n_bits_per_symbol, bool) or n_bits_per_symbol <= 0.0:
        raise ValueError(f"n_bits_per_symbol must be > 0, got {n_bits_per_symbol}.")

    f_val = normalize_frequency_hz(f_hz, f_unit) if f_hz is not None else None
    if f_val is not None and f_val <= 0.0:
        raise ValueError(f"Symbol rate f_hz must be > 0, got {f_hz}.")

    v_val = normalize_bitrate_bps(v_bps, v_unit) if v_bps is not None else None
    if v_val is not None and v_val <= 0.0:
        raise ValueError(f"Bitrate v_bps must be > 0, got {v_bps}.")

    l_val = normalize_length_m(length_m, length_unit) if length_m is not None else None
    if l_val is not None and l_val <= 0.0:
        raise ValueError(f"Length length_m must be > 0, got {length_m}.")

    if epsilon is not None:
        if isinstance(epsilon, bool) or epsilon < 1.0:
            raise ValueError(f"Relative permittivity epsilon must be >= 1.0, got {epsilon}.")

    if f_val is None and v_val is None and l_val is None and epsilon is None:
        raise ValueError(
            "Provide at least one of f_hz, v_bps, length_m, epsilon (or bandwidth_hz for Nyquist/Shannon)."
        )

    steps = []
    computed_v: float | None = v_val
    if f_val is not None and computed_v is None:
        computed_v = f_val * float(n_bits_per_symbol)
        steps.append(
            f"Tốc độ truyền bit (tr. 18): v = f * n = {f_val:g} * {n_bits_per_symbol:g} = {computed_v:g} bit/s."
        )

    t_bit_s: float | None = None
    if computed_v is not None:
        t_bit_s = 1.0 / computed_v
        steps.append(
            f"Thời gian truyền 1 bit (tr. 18): T_B = 1 / v = 1 / {computed_v:g} = {t_bit_s:.6g} s ({t_bit_s * 1e6:.6g} us)."
        )

    k_factor: float | None = None
    v_p_m_s: float | None = None
    if epsilon is not None:
        k_factor = 1.0 / math.sqrt(float(epsilon))
        v_p_m_s = k_factor * SPEED_OF_LIGHT_M_S
        steps.append(
            f"Hệ số vận tốc (tr. 19): k = 1 / sqrt(epsilon) = 1 / sqrt({epsilon:g}) = {k_factor:.6f} "
            f"=> v_p = k * c = {v_p_m_s:.6g} m/s."
        )

    t_s_simplified: float | None = None
    t_s_physical: float | None = None
    if l_val is not None:
        t_s_simplified = l_val / SIMPLIFIED_PROPAGATION_SPEED_M_S
        steps.append(
            f"Thời gian lan truyền rút gọn (v_p = 2e8 m/s, tr. 19): T_s = l / 200_000_000 = {t_s_simplified:.6g} s ({t_s_simplified * 1e6:.6g} us)."
        )
        eff_k = k_factor if k_factor is not None else (2.0 / 3.0)
        eff_vp = v_p_m_s if v_p_m_s is not None else (eff_k * SPEED_OF_LIGHT_M_S)
        t_s_physical = l_val / eff_vp
        if k_factor is not None:
            steps.append(
                f"Thời gian lan truyền theo epsilon = {epsilon:g}: T_s = l / (k * c) = {t_s_physical:.6g} s ({t_s_physical * 1e6:.6g} us)."
            )

    # Choose primary (value, unit, summary) cleanly based on inputs
    if l_val is not None:
        primary_val: Any = t_s_physical if epsilon is not None else t_s_simplified
        unit = "s"
        summary = f"Thời gian lan truyền T_s = {primary_val:.6g} s (rút gọn 2e8 m/s: {t_s_simplified:.6g} s)"
    elif epsilon is not None:
        primary_val = k_factor
        unit = "dimensionless"
        summary = f"Hệ số vận tốc k = {k_factor:.4f} (v_p = {v_p_m_s:.4g} m/s với epsilon = {epsilon:g})"
    elif f_val is not None and v_val is None:
        primary_val = computed_v
        unit = "bps"
        summary = f"Tốc độ bit v = {computed_v:g} bit/s, T_B = {t_bit_s:.6g} s"
    else:
        assert t_bit_s is not None
        primary_val = t_bit_s
        unit = "s"
        summary = f"Thời gian 1 bit T_B = {t_bit_s:.6g} s ({t_bit_s * 1e6:.4g} us)"

    return build_result(
        value=primary_val,
        unit=unit,
        summary=summary,
        steps=steps,
        source_page="18-19",
        f_hz=f_val,
        n_bits_per_symbol=n_bits_per_symbol,
        v_bps=computed_v,
        t_bit_s=t_bit_s,
        t_bit_ms=(t_bit_s * 1e3) if t_bit_s is not None else None,
        t_bit_us=(t_bit_s * 1e6) if t_bit_s is not None else None,
        t_bit_ns=(t_bit_s * 1e9) if t_bit_s is not None else None,
        epsilon=epsilon,
        k=k_factor,
        v_p_m_s=v_p_m_s,
        length_m=l_val,
        t_s_simplified_s=t_s_simplified,
        t_s_physical_s=t_s_physical,
        t_s_simplified_us=(t_s_simplified * 1e6) if t_s_simplified is not None else None,
        t_s_physical_us=(t_s_physical * 1e6) if t_s_physical is not None else None,
    )


def _station_limit(load: float) -> int:
    # 32 // 0.1 in binary floating point gives 319, not the rated 320.
    return 32 // Fraction(str(load))


def calc_rs485_and_mbp_electrical(
    mode: str,
    v_a: float | str | None = None,
    v_b: float | str | None = None,
    v_os: float | str = 0.0,
    v_noise: float | str = 0.0,
    v_gpd: float | str = 0.0,
    unit_loads: float | None = None,
    *,
    num_stations: int | None = None,
    station_ul: float = 1.0,
    station_currents_ma: list[float | str] | None = None,
    station_current_ma: float | str = 10.0,
    supply_limit_ma: float | str | None = None,
    mbp_type: str | None = None,
    fde_reserve_ma: float | str = 9.0,
) -> dict[str, Any]:
    """RS-485 electrical parameters (pp. 84, 93) & MBP IEC 1158-2 current budget (Table 2.6, p. 99)."""
    if not isinstance(mode, str) or not mode.strip():
        raise ValueError("mode must be a non-empty string.")
    key = mode.strip().lower()

    # --- RS-485 Voltage & Differential / Common-Mode ---
    if key in ("rs485", "rs485_voltage", "rs485_vcm"):
        steps: list[str] = []
        v_od: float | None = None
        tx_valid: bool | None = None
        rx_detect: bool | None = None
        logic_state: str | None = None

        if v_a is not None and v_b is not None:
            va_v = normalize_voltage_v(v_a)
            vb_v = normalize_voltage_v(v_b)
            v_cm = 0.5 * (va_v + vb_v)
            v_od = va_v - vb_v
            abs_vod = abs(v_od)
            tx_valid = abs_vod >= 1.5
            rx_detect = abs_vod >= 0.2
            if v_od >= 0.2:
                logic_state = "HIGH (V_A - V_B >= +200 mV)"
            elif v_od <= -0.2:
                logic_state = "LOW (V_A - V_B <= -200 mV)"
            else:
                logic_state = "INDETERMINATE (|V_OD| < 200 mV)"
            steps.append(
                f"RS-485 (tr. 84): V_CM = (V_A + V_B)/2 = ({va_v:g} + {vb_v:g})/2 = {v_cm:.4g} V."
            )
            steps.append(
                f"Điện áp vi sai V_OD = V_A - V_B = {v_od:.4g} V (|V_OD| = {abs_vod:.4g} V): "
                f"phát >= 1.5 V ({'ĐẠT' if tx_valid else 'KHÔNG ĐẠT'}), thu ±200 mV ({'NHẬN BIẾT' if rx_detect else 'VÙNG BẤT ĐỊNH'})."
            )
        elif v_a is not None or v_b is not None:
            raise ValueError("Provide both v_a and v_b together, or omit both to use v_os/v_noise/v_gpd.")
        else:
            vos_v = normalize_voltage_v(v_os)
            vnoise_v = normalize_voltage_v(v_noise)
            vgpd_v = normalize_voltage_v(v_gpd)
            v_cm = vos_v + vnoise_v + vgpd_v
            steps.append(
                f"RS-485 (tr. 84): V_CM = V_OS + V_NOISE + V_GPD = {vos_v:g} + {vnoise_v:g} + {vgpd_v:g} = {v_cm:.4g} V."
            )

        v_cm_in_range = -7.0 <= v_cm <= 12.0
        steps.append(
            f"Dải điện áp chế độ chung cho phép RS-485: -7 V <= V_CM <= +12 V -> {'HỢP LỆ' if v_cm_in_range else 'VƯỢT NGƯỠNG'}."
        )

        # Optional unit load summary if passed alongside voltage check
        ul_info: dict[str, Any] = {"max_unit_loads": 32.0}
        if unit_loads is not None or num_stations is not None:
            per_ul = float(unit_loads) if (unit_loads is not None and num_stations is not None) else float(station_ul)
            if num_stations is not None:
                if num_stations <= 0 or per_ul <= 0.0:
                    raise ValueError("num_stations and unit load must be > 0.")
                total_ul = num_stations * per_ul
                ul_info.update(
                    {
                        "total_ul": total_ul,
                        "max_stations": _station_limit(per_ul),
                        "within_limit": total_ul <= 32.0,
                    }
                )
            elif unit_loads is not None:
                if unit_loads <= 0.0:
                    raise ValueError("unit_loads must be > 0.")
                ul_info.update(
                    {
                        "total_ul": float(unit_loads),
                        "max_stations": _station_limit(unit_loads) if unit_loads <= 1.0 else 32,
                        "within_limit": unit_loads <= 32.0,
                    }
                )

        return build_result(
            value=v_cm,
            unit="V",
            summary=f"RS-485: V_CM = {v_cm:.4g} V ({'trong dải -7..+12V' if v_cm_in_range else 'vượt dải -7..+12V'})",
            steps=steps,
            source_page="84, 93",
            mode="rs485",
            v_cm=v_cm,
            v_od=v_od,
            v_cm_range_v=(-7.0, 12.0),
            v_cm_in_range=v_cm_in_range,
            min_vod_v=1.5,
            sensitivity_mv=200.0,
            transmitter_vod_valid=tx_valid,
            receiver_detectable=rx_detect,
            logic_state=logic_state,
            **ul_info,
        )

    # --- RS-485 Unit Loads & Max Stations (pp. 84, 93) ---
    if key in ("rs485_ul", "rs485_unit_loads", "unit_loads", "rs485_max_stations"):
        max_ul = 32.0
        if isinstance(station_ul, bool) or station_ul <= 0.0:
            raise ValueError("station_ul must be > 0.")
        if unit_loads is not None and (isinstance(unit_loads, bool) or unit_loads <= 0.0):
            raise ValueError("unit_loads must be > 0.")
        if num_stations is not None and (isinstance(num_stations, bool) or num_stations <= 0):
            raise ValueError("num_stations must be a positive integer.")

        if key == "rs485_max_stations":
            per_ul = float(unit_loads) if unit_loads is not None else float(station_ul)
            max_st = _station_limit(per_ul)
            steps = [
                f"RS-485 chuẩn cho phép tối đa 32 Unit Loads (UL) trên 1 đoạn mạng (tr. 84, 93).",
                f"Mỗi trạm tiêu thụ {per_ul:g} UL => số trạm tối đa = floor(32 / {per_ul:g}) = {max_st} trạm.",
            ]
            return build_result(
                value=max_st,
                unit="stations",
                summary=f"RS-485: tối đa {max_st} trạm (mỗi trạm {per_ul:g} UL, giới hạn 32 UL)",
                steps=steps,
                source_page="84, 93",
                mode="rs485_max_stations",
                max_unit_loads=max_ul,
                station_ul=per_ul,
                max_stations=max_st,
                total_ul=max_st * per_ul,
                within_limit=True,
            )

        if num_stations is not None:
            per_ul = float(unit_loads) if unit_loads is not None else float(station_ul)
            total_ul = num_stations * per_ul
            within = total_ul <= max_ul + 1e-12
            max_st = _station_limit(per_ul)
            steps = [
                f"Tổng tải đơn vị RS-485 = {num_stations} trạm * {per_ul:g} UL = {total_ul:g} UL.",
                f"So với giới hạn 32 UL (tr. 84, 93): {'ĐẠT' if within else 'VƯỢT NGƯỠNG'} (tối đa {max_st} trạm).",
            ]
            return build_result(
                value=total_ul,
                unit="UL",
                summary=f"RS-485: tổng tải = {total_ul:g} UL / 32 UL ({'ĐẠT' if within else 'VƯỢT NGƯỠNG'})",
                steps=steps,
                source_page="84, 93",
                mode="rs485_unit_loads",
                max_unit_loads=max_ul,
                num_stations=num_stations,
                station_ul=per_ul,
                total_ul=total_ul,
                max_stations=max_st,
                within_limit=within,
            )

        if unit_loads is not None:
            if unit_loads <= 1.0:
                max_st = _station_limit(unit_loads)
                steps = [
                    f"Với bộ thu phát {unit_loads:g} UL/trạm và giới hạn RS-485 = 32 UL => tối đa {max_st} trạm.",
                ]
                return build_result(
                    value=max_st,
                    unit="stations",
                    summary=f"RS-485 ({unit_loads:g} UL/trạm): tối đa {max_st} trạm",
                    steps=steps,
                    source_page="84, 93",
                    mode="rs485_unit_loads",
                    max_unit_loads=max_ul,
                    station_ul=float(unit_loads),
                    total_ul=float(unit_loads),
                    max_stations=max_st,
                    within_limit=True,
                )
            within = unit_loads <= max_ul + 1e-12
            steps = [
                f"Kiểm tra tổng tải RS-485 = {unit_loads:g} UL so với giới hạn 32 UL -> {'ĐẠT' if within else 'VƯỢT NGƯỠNG'}.",
            ]
            return build_result(
                value=float(unit_loads),
                unit="UL",
                summary=f"RS-485: {unit_loads:g} UL / 32 UL ({'ĐẠT' if within else 'VƯỢT NGƯỠNG'})",
                steps=steps,
                source_page="84, 93",
                mode="rs485_unit_loads",
                max_unit_loads=max_ul,
                total_ul=float(unit_loads),
                max_stations=32,
                within_limit=within,
            )

        # Default RS-485 UL spec lookup
        return build_result(
            value=32,
            unit="stations",
            summary="RS-485 tiêu chuẩn: tối đa 32 Unit Loads (32 trạm 1 UL, 64 trạm 1/2 UL, 128 trạm 1/4 UL).",
            steps=["Chuẩn RS-485 (tr. 84, 93): tải tối đa trên 1 đoạn bus = 32 Unit Loads."],
            source_page="84, 93",
            mode="rs485_unit_loads",
            max_unit_loads=32.0,
            max_stations=32,
            total_ul=0.0,
            within_limit=True,
        )

    # --- MBP IEC 1158-2 Electrical Specs & Table 2.6 p. 99 FDE 9 mA Current Budget ---
    if key in ("mbp", "mbp_specs", "mbp_current", "mbp_budget", "mbp_iec_1158_2"):
        fde_ma = normalize_current_ma(fde_reserve_ma)
        if fde_ma < 0.0:
            raise ValueError(f"fde_reserve_ma must be >= 0, got {fde_reserve_ma}.")

        per_st_ma = normalize_current_ma(station_current_ma)
        if per_st_ma <= 0.0:
            raise ValueError(f"station_current_ma must be > 0, got {station_current_ma}.")

        limit_ma: float | None = None
        if supply_limit_ma is not None:
            limit_ma = normalize_current_ma(supply_limit_ma)
            if limit_ma <= 0.0:
                raise ValueError(f"supply_limit_ma must be > 0, got {supply_limit_ma}.")
        supply = None
        tkey = None
        if mbp_type is not None:
            tkey = mbp_type.strip().lower().replace(" ", "_").replace("-", "_")
            tkey = _MBP_ALIASES.get(tkey, tkey)
            supply = _MBP_TABLE.get(tkey)
            if supply is None:
                raise ValueError(
                    f"Unknown mbp_type {mbp_type!r}. Use type_i, type_ii, type_iii or type_iv."
                )
            if limit_ma is not None and limit_ma != supply.current_ma:
                raise ValueError(f"{tkey} requires supply_limit_ma={supply.current_ma:g} (Bảng 2.6).")
            limit_ma = supply.current_ma

        base_specs = {
            "baud_rate_bps": 31_250,
            "baud_rate_kbps": 31.25,
            "quiescent_current_ma": 10.0,
            "modulation_current_ma": 9.0,
            "fde_reserve_ma": fde_ma,
            "supply_limits_table_ma": {name: row.current_ma for name, row in _MBP_TABLE.items()},
        }

        has_budget_inputs = (
            station_currents_ma is not None
            or num_stations is not None
            or limit_ma is not None
            or key in ("mbp_current", "mbp_budget")
        )

        if not has_budget_inputs:
            return build_result(
                value=31_250,
                unit="bps",
                summary="MBP IEC 1158-2: 31.25 kbit/s, dòng tĩnh cơ bản 10 mA, điều chế ±9 mA, dự phòng FDE 9 mA (Bảng 2.6, tr. 99).",
                steps=[
                    "MBP IEC 1158-2 (tr. 99): tốc độ cố định 31.25 kbit/s, mã Manchester.",
                    "Cấp nguồn qua bus: dòng tĩnh >= 10 mA/trạm, tín hiệu điều chế dòng ±9 mA, dự phòng FDE = 9 mA.",
                    *(f"Kiểu {name[5:].upper()} ({row.protection}): {row.voltage_v:g} V, "
                      f"{row.current_ma:g} mA, {row.power_w:g} W, tối đa {row.max_stations} trạm."
                      for name, row in _MBP_TABLE.items()),
                ],
                source_page="99",
                mode="mbp_specs",
                **base_specs,
            )

        if station_currents_ma is not None:
            parsed_currents = [normalize_current_ma(c) for c in station_currents_ma]
            if any(c < 0.0 for c in parsed_currents):
                raise ValueError("All station currents must be >= 0 mA.")
            stations_sum_ma = sum(parsed_currents)
            st_count = len(parsed_currents)
        elif num_stations is not None:
            if isinstance(num_stations, bool) or num_stations < 0:
                raise ValueError(f"num_stations must be >= 0, got {num_stations}.")
            stations_sum_ma = num_stations * per_st_ma
            st_count = num_stations
        else:
            stations_sum_ma = 0.0
            st_count = 0

        total_current_ma = stations_sum_ma + fde_ma
        effective_limit = limit_ma if limit_ma is not None else 110.0
        within_budget = total_current_ma <= effective_limit + 1e-12
        margin_ma = effective_limit - total_current_ma
        max_st_by_current = max(0, int((effective_limit - fde_ma) // per_st_ma))
        # A 110 mA supply can be I or II, both rated for nine stations.
        table_max = next(
            (row.max_stations for row in _MBP_TABLE.values() if row.current_ma == limit_ma), None
        )
        max_st_segment = min(table_max or 32, max_st_by_current)
        fits = within_budget and st_count <= (table_max or 32)

        steps = [
            f"MBP IEC 1158-2 (Bảng 2.6, tr. 99): I_tổng = tổng dòng các trạm + I_FDE (dự phòng {fde_ma:g} mA).",
            f"Số trạm = {st_count}, tổng dòng trạm = {stations_sum_ma:g} mA, dự phòng FDE = {fde_ma:g} mA => I_tổng = {total_current_ma:g} mA.",
            f"Riêng theo dòng {effective_limit:g} mA: dư {margin_ma:g} mA, tối đa {max_st_by_current} trạm ở {per_st_ma:g} mA/trạm.",
        ]
        rating = ""
        if table_max is not None:
            rating = f" Bảng 2.6 giới hạn {table_max} trạm."
            if supply:
                rating = f" {tkey} ({supply.protection}, {supply.voltage_v:g} V, {supply.power_w:g} W)." + rating
            steps.append(rating.strip())
        return build_result(
            value=total_current_ma,
            unit="mA",
            summary=(
                f"MBP IEC 1158-2: I_tổng = {total_current_ma:g} mA / {effective_limit:g} mA "
                f"({'ĐẠT' if fits else 'VƯỢT NGƯỠNG'}, FDE = {fde_ma:g} mA).{rating}"
            ),
            steps=steps,
            source_page="99",
            mode="mbp_budget",
            num_stations=st_count,
            stations_sum_ma=stations_sum_ma,
            total_current_ma=total_current_ma,
            supply_limit_ma=effective_limit,
            mbp_type=tkey,
            supply_voltage_v=supply.voltage_v if supply else None,
            supply_power_w=supply.power_w if supply else None,
            protection=supply.protection if supply else None,
            table_2_6_max_stations=table_max,
            within_budget=within_budget,
            fits=fits,
            margin_ma=margin_ma,
            max_stations_by_current=max_st_by_current,
            max_stations_standard_segment=max_st_segment,
            **base_specs,
        )

    raise ValueError(
        f"Unsupported electrical mode {mode!r}. Use 'rs485', 'rs485_unit_loads', 'rs485_max_stations', 'mbp', or 'mbp_budget'."
    )
