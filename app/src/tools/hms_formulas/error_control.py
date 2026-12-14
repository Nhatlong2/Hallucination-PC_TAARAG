"""Error control, efficiency, reliability, parity, and bit-stuffing functions.

Implements 5 of the 10 deterministic Hoàng Minh Sơn (2006) functions:
  1. calc_crc (pp. 74, 75, 189)
  2. calc_data_efficiency (pp. 69-70)
  3. calc_mtbf (p. 68)
  8. calc_parity_and_hamming (pp. 71-72)
  9. calc_bit_stuffing (pp. 75, 170)
"""

from __future__ import annotations

from typing import Any

from .units import build_result, normalize_bitrate_bps

DIN_19_244_GENERATOR = "11100101"

_CRC_PRESETS: dict[str, dict[str, Any]] = {
    "DIN_19_244": {
        "generator_bits": DIN_19_244_GENERATOR,
        "source_page": "75",
        "description": f"Đa thức sinh chuẩn DIN 19 244 (G = {DIN_19_244_GENERATOR})",
    },
    "CRC16_MODBUS": {
        "poly_normal": 0x8005,
        "poly_reflected": 0xA001,
        "init": 0xFFFF,
        "source_page": "189",
        "description": "CRC-16 Modbus RTU (đa thức 0x8005 / đảo bit 0xA001, khởi tạo 0xFFFF)",
    },
}


def _validate_bitstring(bits: str, name: str = "bits") -> str:
    if not isinstance(bits, str):
        raise ValueError(f"{name} must be a binary string.")
    cleaned = "".join(bits.split())
    if not cleaned:
        raise ValueError(f"{name} must not be empty.")
    if any(ch not in ("0", "1") for ch in cleaned):
        raise ValueError(f"{name} must contain only '0' and '1', got {bits!r}.")
    return cleaned


def _crc_mod2_divide(dividend: str, generator: str) -> tuple[str, str, list[str]]:
    """Modulo-2 XOR polynomial division returning (quotient, remainder, steps)."""
    if generator[0] != "1":
        raise ValueError(f"Generator polynomial must start with '1', got {generator!r}.")
    g_len = len(generator)
    if len(dividend) < g_len:
        raise ValueError("Dividend length must be >= generator length.")

    buf = list(dividend)
    quotient_bits: list[str] = []
    steps: list[str] = [f"Số bị chia = {dividend}, đa thức sinh G = {generator} (bậc k = {g_len - 1})"]

    for i in range(len(dividend) - g_len + 1):
        if buf[i] == "1":
            quotient_bits.append("1")
            before = "".join(buf[i : i + g_len])
            for j in range(g_len):
                buf[i + j] = "0" if buf[i + j] == generator[j] else "1"
            after = "".join(buf[i : i + g_len])
            steps.append(f"Bước vị trí {i}: {before} XOR {generator} = {after}")
        else:
            quotient_bits.append("0")

    remainder = "".join(buf[-(g_len - 1) :]) if g_len > 1 else ""
    quotient = "".join(quotient_bits)
    return quotient, remainder, steps


def _parse_modbus_payload(
    data_bits: str,
    data_bytes: bytes | None,
    data_hex: str | None,
) -> bytes:
    if data_bytes is not None:
        if not isinstance(data_bytes, (bytes, bytearray)) or len(data_bytes) == 0:
            raise ValueError("data_bytes must be a non-empty bytes object.")
        return bytes(data_bytes)

    raw_hex = data_hex
    if raw_hex is None and data_bits:
        cleaned = "".join(data_bits.split())
        if all(ch in ("0", "1") for ch in cleaned) and len(cleaned) >= 8 and len(cleaned) % 8 == 0:
            return int(cleaned, 2).to_bytes(len(cleaned) // 8, byteorder="big")
        raw_hex = cleaned

    if raw_hex is not None:
        h = raw_hex.strip().replace(" ", "").replace(":", "").replace("-", "")
        if h.lower().startswith("0x"):
            h = h[2:]
        if not h or len(h) % 2 != 0:
            raise ValueError(f"Invalid hex payload for CRC16_MODBUS: {raw_hex!r}")
        try:
            return bytes.fromhex(h)
        except ValueError as exc:
            raise ValueError(f"Invalid hex payload for CRC16_MODBUS: {raw_hex!r}") from exc

    raise ValueError("CRC16_MODBUS requires data_bytes, data_hex, or byte-aligned data_bits.")


def calc_crc(
    data_bits: str = "",
    generator_bits: str | None = None,
    preset: str | None = None,
    *,
    data_bytes: bytes | None = None,
    data_hex: str | None = None,
    verify: bool = False,
) -> dict[str, Any]:
    """Compute CRC via modulo-2 XOR polynomial division or Modbus CRC-16.

    Hoàng Minh Sơn (2006):
    - p. 74: ``I="110101"``, ``G="1011"`` -> ``R="111"``, ``D="110101111"``.
    - p. 75: preset ``"DIN_19_244"`` (``G="11100101"``).
    - p. 189: preset ``"CRC16_MODBUS"`` (``0x8005`` / reflected ``0xA001``).
    """
    preset_key = preset.strip().upper() if isinstance(preset, str) and preset.strip() else None

    if preset_key == "CRC16_MODBUS":
        payload = _parse_modbus_payload(data_bits, data_bytes, data_hex)
        crc = 0xFFFF
        steps = [
            f"Payload ({len(payload)} byte): {payload.hex().upper()}",
            "Khởi tạo CRC = 0xFFFF, đa thức phản chiếu = 0xA001 (từ 0x8005).",
        ]
        for byte_val in payload:
            crc ^= byte_val
            for _ in range(8):
                if crc & 0x0001:
                    crc = (crc >> 1) ^ 0xA001
                else:
                    crc >>= 1
        low_byte = crc & 0xFF
        high_byte = (crc >> 8) & 0xFF
        crc_hex = f"0x{crc:04X}"
        crc_le_hex = f"{low_byte:02X}{high_byte:02X}"
        steps.append(
            f"Kết quả CRC-16 Modbus = {crc_hex} (truyền theo thứ tự Low-High: {low_byte:02X} {high_byte:02X})."
        )
        valid: bool | None = (crc == 0) if verify else None
        return build_result(
            value=crc_hex,
            unit="hex",
            summary=f"CRC-16 Modbus = {crc_hex} (bytes truyền LE: {crc_le_hex})",
            steps=steps,
            source_page="189",
            preset="CRC16_MODBUS",
            polynomial="0x8005/0xA001",
            crc_int=crc,
            crc_hex=crc_hex,
            crc_bytes_le=[low_byte, high_byte],
            crc_bytes_be=[high_byte, low_byte],
            crc_le_hex=crc_le_hex,
            payload_hex=payload.hex().upper(),
            valid=valid,
        )

    if preset_key is not None:
        if preset_key not in _CRC_PRESETS:
            raise ValueError(
                f"Unknown CRC preset {preset!r}. Supported: {sorted(_CRC_PRESETS.keys())}"
            )
        if generator_bits is None:
            generator_bits = _CRC_PRESETS[preset_key]["generator_bits"]
        source_page = _CRC_PRESETS[preset_key]["source_page"]
    else:
        source_page = "74"

    if generator_bits is None:
        raise ValueError("generator_bits is required unless a valid preset is specified.")

    clean_data = _validate_bitstring(data_bits, "data_bits")
    clean_gen = _validate_bitstring(generator_bits, "generator_bits")
    if len(clean_gen) < 2:
        raise ValueError("generator_bits must have at least 2 bits (degree >= 1).")

    degree = len(clean_gen) - 1
    if verify:
        quotient, remainder, steps = _crc_mod2_divide(clean_data, clean_gen)
        is_valid = all(ch == "0" for ch in remainder)
        steps.append(
            f"Kiểm tra khung nhận D = {clean_data}: số dư R = {remainder} -> "
            f"{'HỢP LỆ (không phát hiện lỗi)' if is_valid else 'PHÁT HIỆN LỖI (R != 0)'}."
        )
        return build_result(
            value=remainder,
            unit="bits",
            summary=f"Kiểm tra CRC: dư R = {remainder} ({'hợp lệ' if is_valid else 'có lỗi'})",
            steps=steps,
            source_page=source_page,
            data_bits=clean_data,
            generator_bits=clean_gen,
            degree=degree,
            quotient=quotient,
            remainder=remainder,
            transmitted_frame=clean_data,
            preset=preset_key,
            valid=is_valid,
        )

    padded = clean_data + ("0" * degree)
    quotient, remainder, steps = _crc_mod2_divide(padded, clean_gen)
    transmitted = clean_data + remainder
    steps.append(f"Ghép {degree} bit 0 vào I = {clean_data} -> {padded}.")
    steps.append(f"Số dư CRC R = {remainder}; Khung truyền D = I || R = {transmitted}.")
    return build_result(
        value=remainder,
        unit="bits",
        summary=f"CRC R = {remainder}, khung truyền D = {transmitted} (G = {clean_gen})",
        steps=steps,
        source_page=source_page,
        data_bits=clean_data,
        generator_bits=clean_gen,
        degree=degree,
        quotient=quotient,
        remainder=remainder,
        transmitted_frame=transmitted,
        preset=preset_key,
        valid=None,
    )


def calc_data_efficiency(m: int, n: int, p: float) -> dict[str, Any]:
    """Effective data transmission efficiency E = m * (1 - p)^n / n (pp. 69-70)."""
    if isinstance(m, bool) or isinstance(n, bool) or isinstance(p, bool):
        raise ValueError("m, n, and p must be numeric, not bool.")
    if m <= 0 or n <= 0:
        raise ValueError("m and n must be strictly positive integers.")
    if m > n:
        raise ValueError(f"Useful data bits m ({m}) cannot exceed total frame bits n ({n}).")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"Bit error probability p must be in [0, 1], got {p}.")

    frame_eff_ideal = m / n
    frame_success_prob = (1.0 - p) ** n
    exact = (m * frame_success_prob) / n
    r2 = round(exact, 2)
    r3 = round(exact, 3)
    pct = round(exact * 100.0, 2)

    steps = [
        f"Công thức (tr. 69-70): E = m * (1 - p)^n / n với m = {m} bit, n = {n} bit, p = {p:g}.",
        f"Xác suất truyền khung không lỗi (1 - p)^n = (1 - {p:g})^{n} = {frame_success_prob:.6f}.",
        f"Hiệu suất lý tưởng m/n = {frame_eff_ideal:.6f}.",
        f"E = {exact:.6f} (làm tròn 2 chữ số: {r2:.2f}, 3 chữ số: {r3:.3f}, tức {pct:.2f}%).",
    ]
    return build_result(
        value=exact,
        unit="ratio",
        summary=f"Hiệu suất dữ liệu hiệu dụng E = {exact:.6f} (≈ {r3:.3f} / {r2:.2f}, {pct:.2f}%)",
        steps=steps,
        source_page="69-70",
        value_exact=exact,
        value_round_2=r2,
        value_round_3=r3,
        percent=pct,
        frame_efficiency_ideal=frame_eff_ideal,
        frame_success_prob=frame_success_prob,
        m=m,
        n=n,
        p=p,
    )


def calc_mtbf(
    n: int,
    v_bps: float | str,
    r_ber: float,
    *,
    v_unit: str | None = None,
) -> dict[str, Any]:
    """Mean Time Between Failures T_MTBF = n / (v * R) in s/h/days/years (p. 68)."""
    if isinstance(n, bool) or isinstance(r_ber, bool):
        raise ValueError("n and r_ber must be numeric, not bool.")
    if n <= 0:
        raise ValueError(f"Frame length n must be > 0, got {n}.")
    v_norm = normalize_bitrate_bps(v_bps, v_unit)
    if v_norm <= 0.0:
        raise ValueError(f"Transmission rate v must be > 0, got {v_norm}.")
    if r_ber <= 0.0 or r_ber > 1.0:
        raise ValueError(f"Residual error rate R must be in (0, 1], got {r_ber}.")

    seconds = n / (v_norm * r_ber)
    minutes = seconds / 60.0
    hours = seconds / 3600.0
    days = seconds / 86400.0
    years = seconds / 31_536_000.0

    if years >= 1.0:
        best_human = f"{years:,.2f} năm"
    elif days >= 1.0:
        best_human = f"{days:,.2f} ngày"
    elif hours >= 1.0:
        best_human = f"{hours:,.2f} giờ"
    else:
        best_human = f"{seconds:,.4f} giây"

    time_bundle = {
        "seconds": seconds,
        "hours": hours,
        "days": days,
        "years": years,
    }
    steps = [
        f"Công thức (tr. 68): T_MTBF = n / (v * R) với n = {n} bit, v = {v_norm:g} bit/s, R = {r_ber:g}.",
        f"T_MTBF = {seconds:.6g} giây = {hours:.6g} giờ = {days:.6g} ngày = {years:.6g} năm.",
    ]
    return build_result(
        value=time_bundle,
        unit="seconds|hours|days|years",
        summary=f"T_MTBF = {best_human} ({seconds:.4g} s | {days:.4g} ngày | {years:.4g} năm)",
        steps=steps,
        source_page="68",
        seconds=seconds,
        minutes=minutes,
        hours=hours,
        days=days,
        years=years,
        best_human_vi=best_human,
        n=n,
        v_bps=v_norm,
        r_ber=r_ber,
    )


def calc_parity_and_hamming(
    scheme: str,
    data_bits: int | None = None,
    rows: int = 7,
    cols: int = 7,
    hamming_distance: int | None = None,
    *,
    bitstring: str | None = None,
    parity_type: str = "even",
    max_detectable_errors: int | None = None,
) -> dict[str, Any]:
    """1D Parity (HD=2), 2D Parity (HD=4, p. 72 caveat), and HD = k + 1 relation."""
    if not isinstance(scheme, str) or not scheme.strip():
        raise ValueError("scheme must be a non-empty string ('1d', '2d', or 'hamming').")
    key = scheme.strip().lower()
    p_type = parity_type.strip().lower()
    if p_type not in ("even", "odd"):
        raise ValueError(f"parity_type must be 'even' or 'odd', got {parity_type!r}.")

    if key in ("1d", "1d_parity", "parity_1d", "parity"):
        hd = 2
        extra: dict[str, Any] = {
            "scheme": "1d_parity",
            "hamming_distance": hd,
            "max_detectable_errors": 1,
            "max_correctable_errors": 0,
            "can_locate_single_error": False,
            "can_auto_correct": False,
            "detects_odd_bit_errors": True,
        }
        steps = [
            "Mã chẵn lẻ 1 chiều (1D Parity, tr. 71): thêm 1 bit chẵn lẻ cho mỗi từ/ký tự.",
            "Khoảng cách Hamming HD = 2 -> phát hiện chắc chắn k = HD - 1 = 1 lỗi (và mọi lỗi số lẻ bit), không định vị/sửa lỗi.",
        ]
        if bitstring is not None:
            clean = _validate_bitstring(bitstring, "bitstring")
            ones = clean.count("1")
            p_bit = "0" if (ones % 2 == 0) == (p_type == "even") else "1"
            encoded = clean + p_bit
            extra.update(
                {
                    "bitstring": clean,
                    "parity_type": p_type,
                    "parity_bit": p_bit,
                    "encoded_bits": encoded,
                    "data_bits": len(clean),
                    "total_bits": len(encoded),
                    "overhead_bits": 1,
                    "efficiency": len(clean) / len(encoded),
                }
            )
            steps.append(
                f"Chuỗi {clean} có {ones} bit '1' -> bit chẵn lẻ ({p_type}) = {p_bit}, từ mã = {encoded}."
            )
        elif data_bits is not None:
            if data_bits <= 0:
                raise ValueError("data_bits must be > 0.")
            total = data_bits + 1
            extra.update(
                {
                    "data_bits": data_bits,
                    "total_bits": total,
                    "overhead_bits": 1,
                    "efficiency": data_bits / total,
                }
            )
            steps.append(f"Với {data_bits} bit dữ liệu + 1 bit parity = {total} bit (hiệu suất {data_bits/total:.4f}).")

        return build_result(
            value=hd,
            unit="hamming_distance",
            summary="Parity 1D: HD = 2, phát hiện chắc chắn 1 bit lỗi (và mọi lỗi lẻ bit).",
            steps=steps,
            source_page="71",
            **extra,
        )

    if key in ("2d", "2d_parity", "parity_2d", "block_parity"):
        if rows <= 0 or cols <= 0:
            raise ValueError("rows and cols must be strictly positive integers.")
        hd = 4
        data_count = rows * cols
        parity_count = rows + cols + 1
        total_bits = (rows + 1) * (cols + 1)
        efficiency = data_count / total_bits
        warning_vi = (
            "Cảnh báo (Hoàng Minh Sơn, tr. 72): Parity 2 chiều có thể định vị 1 bit lỗi đơn lẻ "
            "nhờ giao điểm hàng-cột, nhưng KHÔNG thể tự động sửa lỗi một cách tin cậy vì tổ hợp "
            "lỗi 3 bit có thể tạo dấu hiệu giống lỗi 1 bit và gây sửa sai."
        )
        steps = [
            f"Ma trận Parity 2 chiều ({rows}+1)x({cols}+1) = {rows+1}x{cols+1} = {total_bits} bit "
            f"({data_count} bit dữ liệu + {parity_count} bit kiểm tra).",
            f"Khoảng cách Hamming HD = 4 -> phát hiện chắc chắn k = HD - 1 = 3 bit lỗi bất kỳ "
            f"(lỗi 4 bit tạo hình chữ nhật có thể không bị phát hiện).",
            warning_vi,
        ]
        return build_result(
            value=hd,
            unit="hamming_distance",
            summary=(
                f"Parity 2D ({rows}+1)x({cols}+1): HD = 4, phát hiện tối đa 3 lỗi chắc chắn, "
                "định vị được 1 lỗi nhưng không tự động sửa lỗi tin cậy (tr. 72)."
            ),
            steps=steps,
            source_page="71-72",
            scheme="2d_parity",
            rows=rows,
            cols=cols,
            matrix_shape=f"{rows + 1}x{cols + 1}",
            data_bits=data_count,
            parity_bits=parity_count,
            total_bits=total_bits,
            efficiency=efficiency,
            hamming_distance=hd,
            max_detectable_errors=3,
            can_locate_single_error=True,
            can_auto_correct=False,
            warning_vi=warning_vi,
        )

    if key in ("hamming", "hd", "hamming_distance"):
        if hamming_distance is not None:
            if isinstance(hamming_distance, bool) or hamming_distance < 1:
                raise ValueError("hamming_distance must be an integer >= 1.")
            k_det = hamming_distance - 1
            t_corr = (hamming_distance - 1) // 2
            steps = [
                f"Quan hệ khoảng cách Hamming (tr. 71): HD = k + 1 => k = HD - 1 = {hamming_distance} - 1 = {k_det}.",
                f"Số bit lỗi tối đa phát hiện chắc chắn: k = {k_det}; số bit lỗi tối đa sửa được: t = floor((HD - 1)/2) = {t_corr}.",
            ]
            return build_result(
                value=k_det,
                unit="bits",
                summary=f"HD = {hamming_distance} => phát hiện chắc chắn k = {k_det} bit lỗi (sửa tối đa {t_corr} bit).",
                steps=steps,
                source_page="71",
                scheme="hamming",
                hamming_distance=hamming_distance,
                max_detectable_errors=k_det,
                max_correctable_errors=t_corr,
            )
        if max_detectable_errors is not None:
            if isinstance(max_detectable_errors, bool) or max_detectable_errors < 0:
                raise ValueError("max_detectable_errors must be an integer >= 0.")
            hd = max_detectable_errors + 1
            t_corr = max_detectable_errors // 2
            steps = [
                f"Quan hệ khoảng cách Hamming (tr. 71): để phát hiện chắc chắn k = {max_detectable_errors} bit lỗi cần HD = k + 1 = {hd}.",
            ]
            return build_result(
                value=hd,
                unit="hamming_distance",
                summary=f"Phát hiện chắc chắn k = {max_detectable_errors} bit lỗi yêu cầu HD = {hd}.",
                steps=steps,
                source_page="71",
                scheme="hamming",
                hamming_distance=hd,
                max_detectable_errors=max_detectable_errors,
                max_correctable_errors=t_corr,
            )
        raise ValueError("scheme='hamming' requires either hamming_distance or max_detectable_errors.")

    raise ValueError(f"Unsupported parity/hamming scheme: {scheme!r}. Use '1d', '2d', or 'hamming'.")


def calc_bit_stuffing(
    bits: str,
    standard: str = "HDLC",
    decode: bool = False,
) -> dict[str, Any]:
    """HDLC (p. 75) and CAN ISO 11898 (p. 170) bit stuffing & destuffing."""
    clean = _validate_bitstring(bits, "bits")
    if not isinstance(standard, str) or not standard.strip():
        raise ValueError("standard must be 'HDLC' or 'CAN'.")
    std = standard.strip().upper()

    if std == "HDLC":
        source_page = "75"
        if not decode:
            out: list[str] = []
            positions: list[int] = []
            ones = 0
            for ch in clean:
                out.append(ch)
                if ch == "1":
                    ones += 1
                    if ones == 5:
                        positions.append(len(out))
                        out.append("0")
                        ones = 0
                else:
                    ones = 0
            res = "".join(out)
            steps = [
                f"Chuẩn HDLC (tr. 75): chèn bit '0' sau mỗi 5 bit '1' liên tiếp.",
                f"Đầu vào: {clean} -> Đầu ra sau nhồi bit: {res} (đã chèn {len(positions)} bit '0' tại vị trí {positions}).",
            ]
            return build_result(
                value=res,
                unit="bits",
                summary=f"HDLC bit stuffing: {clean} -> {res} (+{len(positions)} bit '0')",
                steps=steps,
                source_page=source_page,
                standard="HDLC",
                operation="encode",
                input_bits=clean,
                output_bits=res,
                stuffed_count=len(positions),
                stuffed_positions=positions,
                overhead_bits=len(positions),
            )
        else:
            out = []
            positions = []
            ones = 0
            i = 0
            while i < len(clean):
                ch = clean[i]
                out.append(ch)
                if ch == "1":
                    ones += 1
                    if ones == 5:
                        if i + 1 >= len(clean):
                            raise ValueError(
                                "Invalid HDLC stuffed stream: trailing 5 consecutive '1's without stuffed '0'."
                            )
                        next_bit = clean[i + 1]
                        if next_bit != "0":
                            raise ValueError(
                                f"Invalid HDLC stuffed stream at index {i + 1}: expected stuffed '0' after five '1's, got '1'."
                            )
                        positions.append(i + 1)
                        i += 1  # skip stuffed '0'
                        ones = 0
                else:
                    ones = 0
                i += 1
            res = "".join(out)
            steps = [
                f"Gỡ nhồi bit HDLC (tr. 75): loại bỏ bit '0' ngay sau mỗi 5 bit '1' liên tiếp.",
                f"Đầu vào: {clean} -> Đầu ra gốc: {res} (đã gỡ {len(positions)} bit tại vị trí {positions}).",
            ]
            return build_result(
                value=res,
                unit="bits",
                summary=f"HDLC bit destuffing: {clean} -> {res} (-{len(positions)} bit)",
                steps=steps,
                source_page=source_page,
                standard="HDLC",
                operation="decode",
                input_bits=clean,
                output_bits=res,
                stuffed_count=len(positions),
                stuffed_positions=positions,
                overhead_bits=-len(positions),
            )

    if std == "CAN":
        source_page = "170"
        if not decode:
            out = []
            positions = []
            run_bit = ""
            run_len = 0
            for ch in clean:
                out.append(ch)
                if ch == run_bit:
                    run_len += 1
                else:
                    run_bit = ch
                    run_len = 1
                if run_len == 5:
                    stuffed = "0" if ch == "1" else "1"
                    positions.append(len(out))
                    out.append(stuffed)
                    # ISO 11898 CAN: the stuffed bit counts as the 1st bit of the new run
                    run_bit = stuffed
                    run_len = 1
            res = "".join(out)
            steps = [
                "Chuẩn CAN (ISO 11898, tr. 170): chèn 1 bit đảo cực sau mỗi 5 bit giống nhau liên tiếp (bit chèn được tính vào chuỗi mới).",
                f"Đầu vào: {clean} -> Đầu ra sau nhồi bit: {res} (đã chèn {len(positions)} bit tại vị trí {positions}).",
            ]
            return build_result(
                value=res,
                unit="bits",
                summary=f"CAN bit stuffing: {clean} -> {res} (+{len(positions)} bit)",
                steps=steps,
                source_page=source_page,
                standard="CAN",
                operation="encode",
                input_bits=clean,
                output_bits=res,
                stuffed_count=len(positions),
                stuffed_positions=positions,
                overhead_bits=len(positions),
            )
        else:
            out = []
            positions = []
            run_bit = ""
            run_len = 0
            i = 0
            while i < len(clean):
                ch = clean[i]
                out.append(ch)
                if ch == run_bit:
                    run_len += 1
                else:
                    run_bit = ch
                    run_len = 1
                if run_len == 5:
                    if i + 1 >= len(clean):
                        raise ValueError(
                            "Invalid CAN stuffed stream: trailing 5 identical bits without stuffed complement bit."
                        )
                    next_bit = clean[i + 1]
                    expected_stuff = "0" if ch == "1" else "1"
                    if next_bit != expected_stuff:
                        raise ValueError(
                            f"CAN bit-stuffing error at index {i + 1}: 6 consecutive '{ch}' bits detected."
                        )
                    positions.append(i + 1)
                    # Stuffed bit is removed from data but starts the wire run of length 1
                    run_bit = next_bit
                    run_len = 1
                    i += 1
                i += 1
            res = "".join(out)
            steps = [
                "Gỡ nhồi bit CAN (tr. 170): loại bỏ bit đảo cực ngay sau mỗi 5 bit giống nhau liên tiếp trên bus.",
                f"Đầu vào: {clean} -> Đầu ra gốc: {res} (đã gỡ {len(positions)} bit tại vị trí {positions}).",
            ]
            return build_result(
                value=res,
                unit="bits",
                summary=f"CAN bit destuffing: {clean} -> {res} (-{len(positions)} bit)",
                steps=steps,
                source_page=source_page,
                standard="CAN",
                operation="decode",
                input_bits=clean,
                output_bits=res,
                stuffed_count=len(positions),
                stuffed_positions=positions,
                overhead_bits=-len(positions),
            )

    raise ValueError(f"Unsupported bit stuffing standard: {standard!r}. Use 'HDLC' or 'CAN'.")
