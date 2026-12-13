"""Grounded, ordered multi-output proofs using existing P0 operations."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any
from unicodedata import normalize

from src.contracts.models import AnswerLabel, QuestionInput, QuestionType, ToolCall, ToolResult
from src.orchestrator.verified_calculation import VerifiedPlan, scalar_plan

# Reject negated tasks and changes to the assumed operating conditions.
_NEGATED = re.compile(
    r"\b(?:ngoại trừ|except|không (?:đúng|phải|hợp lệ|chính xác|bằng)|"
    r"(?:chọn|nào|đâu) .{0,40}\bsai|giảm đi|tăng thêm|gấp đôi|xấp xỉ|làm tròn|thay vì|"
    r"không tính (?:ô|bit(?! nhồi)|phần|trường)|loại trừ|ngoại lệ nào)\b",
    re.I,
)


def compound_intent(text: str) -> str | None:
    """Require a concrete operand and an operation, not a protocol name alone."""
    stem = normalize("NFC", text).lower()
    if (
        "hdlc" in stem
        and re.search(r"\b[01]{8}\b", stem)
        and "n(s)" in stem
        and "n(r)" in stem
        and "điều khiển" in stem
        or re.search(r"\b[0-9a-f]{2,8}h\b", stem)
        and re.search(r"giải mã|thứ tự truyền|đặt bit|tách trường", stem)
        or len(re.findall(r"\b\w+\s*=\s*[01]{3,29}\b", stem)) >= 2
        and re.search(r"trội|lấn át", stem)
        and re.search(r"giành|thắng|loại", stem)
    ):
        return "binary_modbus_decode"
    if (
        re.search(r"\bcần\s+(?:lắp|dùng|bố trí)\s+(?:ít nhất|tối thiểu)\s+bao nhiêu", stem)
        and "bộ lặp" in stem
        and len(re.findall(r"\d\s*(?:m|km|trạm)\b", stem)) >= 2
    ):
        return "numeric_unit_calculation"
    return None


class _Unclear(ValueError):
    """A role, physical assumption, or answer component could not be verified."""


def _require(ok: object) -> None:
    if not ok:
        raise _Unclear


def _one(pattern: str, text: str) -> re.Match[str]:
    matches = list(re.finditer(pattern, text))
    _require(len(matches) == 1)
    return matches[0]


def _integer(pattern: str, text: str) -> int:
    return int(_one(pattern, text)[1])


def _clean(text: str) -> str:
    return " ".join(normalize("NFC", text).lower().replace("μ", "µ").split())


@dataclass(frozen=True)
class CompoundPlan:
    kind: str
    labels: tuple[AnswerLabel, ...]
    checks: dict[AnswerLabel, bool]
    rationale: str
    proofs: tuple[VerifiedPlan, ...]

    def verify(self, history: Sequence[tuple[ToolCall, ToolResult]]) -> list[str]:
        """No scalar votes. Bind every independent output to a different successful call."""
        ids: list[str] = []
        for proof in self.proofs:
            match = next(
                (
                    call.call_id
                    for call, result in history
                    if call.call_id and call.call_id not in ids and proof.verifies(call, result)
                ),
                None,
            )
            if match is None:
                return []
            ids.append(match)
        return ids


def _assemble(
    q: QuestionInput,
    kind: str,
    check: Callable[[str], bool],
    rationale: str,
    *proofs: VerifiedPlan,
) -> CompoundPlan:
    checks = {o.label: check(_clean(o.text).removesuffix(".")) for o in q.options}
    labels = tuple(sorted(k for k, v in checks.items() if v))
    _require(labels and (len(labels) == 1 or q.question_type == QuestionType.MULTI_CHOICE))
    steps = tuple(
        replace(p, labels=labels, checks=checks, rationale=rationale, kind=kind) for p in proofs
    )
    _require(steps and all(p.covers(q) for p in steps))
    return CompoundPlan(kind, labels, checks, rationale, steps)


def _calc(expression: str, value: int | float | Decimal) -> VerifiedPlan:
    return scalar_plan("component", expression, float(value), (), "")


def _bits(value: int, **args: Any) -> VerifiedPlan:
    return VerifiedPlan("component", "bitwise_calculator", args, {"result_dec": value}, (), "")


def _field(word: str, high: int, low: int, width: int = 16) -> VerifiedPlan:
    _require(0 <= low <= high < width and 0 <= int(word, 0) < 1 << width)
    result = (int(word, 0) >> low) & ((1 << (high - low + 1)) - 1)
    return _bits(
        result,
        operation="EXTRACT_FIELD",
        operand_a=word,
        bit_width=width,
        high_bit=high,
        low_bit=low,
    )


def _can_frame(q: QuestionInput, stem: str) -> CompoundPlan:
    _require(re.search(r"(?:bỏ qua|không (?:tính|kể)) (?:các )?bit nhồi", stem))
    _require(
        not re.search(
            r"khung yêu cầu|khoảng nghỉ|liên khung|can.fd|truyền lại|phụ trội|thêm \d+ bit",
            stem,
        )
    )
    start = _integer(r"(?:khởi đầu khung|sof) (\d{1,2}) bit", stem)
    arbitration = re.findall(r"(\d{1,2}) bit cho can 2\.0([ab])\b", stem)
    sizes = {fmt: int(bits) for bits, fmt in arbitration}
    _require(len(arbitration) == 2 and set(sizes) == {"a", "b"})
    control = _integer(r"(?:ô )?điều khiển (\d{1,2}) bit", stem)
    crc = _one(r"crc (\d{1,2}) bit \+ (\d{1,2}) bit phân cách", stem)
    ack = _integer(r"ack (\d{1,2}) bit", stem)
    end = _integer(r"(?:kết thúc khung|eof) (\d{1,2}) bit", stem)
    payload = _integer(r"(?:mang|chứa) (?:đúng )?(\d{1,2}) byte", stem)
    _require(0 <= payload <= 8 and sizes["a"] != sizes["b"])
    parts = [start, control, int(crc[1]), int(crc[2]), ack, end]
    _require(all(parts) and all(sizes.values()))
    common = sum(parts) + payload * 8
    expr = "+".join(map(str, parts)) + f"+{payload}*8"
    expected = {fmt: common + n for fmt, n in sizes.items()}

    def check(opt: str) -> bool:
        part = r"(\d{1,4}) bit \(can 2\.0([ab])\)"
        m = re.fullmatch(part + r"(?: và |; |, )" + part, opt)
        if not m or m[2] == m[4]:
            raise _Unclear
        return {m[2]: int(m[1]), m[4]: int(m[3])} == expected

    return _assemble(
        q,
        "can_frame_lengths",
        check,
        f"Phần chung {expr} = {common} bit. CAN 2.0A thêm {sizes['a']} bit, "
        f"tổng {expected['a']} bit. CAN 2.0B thêm {sizes['b']} bit, tổng {expected['b']} bit.",
        *(_calc(f"{expr}+{sizes[f]}", expected[f]) for f in ("a", "b")),
    )


def _modbus_lengths(q: QuestionInput, stem: str) -> CompoundPlan:
    _require(re.search(r"(?:không tính|bỏ qua) (?:các )?khoảng", stem))
    _require(
        not re.search(
            r"đã (?:tính|gồm)|bao gồm cả|đã kèm|(?:không (?:kể|tính)|bỏ(?: qua)?) "
            r"(?:crc|lrc|mã kiểm|ký tự)|không có (?:crc|lrc)|thêm \d+ (?:byte|bit)",
            stem,
        )
    )
    count = _integer(r"(?:nội dung logic|bản tin) (?:gồm|dài|chứa) (\d{1,3}) byte", stem)
    _require(2 <= count <= 254)
    fields = re.findall(r"(\d{1,3}) byte (?:địa chỉ|mã hàm|dữ liệu)", stem)
    if fields:
        _require(len(fields) == 3 and sum(map(int, fields)) == count)
        _require("1 byte địa chỉ" in stem and "1 byte mã hàm" in stem)
    rtu = _integer(r"ký tự (?:khung )?rtu dài (\d{1,2}) bit", stem)
    ascii_bits = _integer(r"ký tự (?:khung )?ascii dài (\d{1,2}) bit", stem)
    _require(9 <= rtu <= 12 and 8 <= ascii_bits <= 12)
    expected = {"rtu": (count + 2) * rtu, "ascii": (1 + 2 * (count + 1) + 2) * ascii_bits}

    def check(opt: str) -> bool:
        part = r"(ascii|rtu)\s*[:=]\s*(\d{1,5}) bit"
        m = re.fullmatch(part + r"\s*(?:[—–,;/\-]|và)\s*" + part, opt)
        if not m or m[1] == m[3]:
            raise _Unclear
        return {m[1]: int(m[2]), m[3]: int(m[4])} == expected

    return _assemble(
        q,
        "modbus_wire_lengths",
        check,
        f"RTU thêm 2 byte CRC, ({count}+2)×{rtu} = {expected['rtu']} bit. "
        f"ASCII có dấu mở đầu, 2 ký tự/byte kể cả LRC và CRLF, "
        f"[1+2×({count}+1)+2]×{ascii_bits} = {expected['ascii']} bit.",
        _calc(f"({count}+2)*{rtu}", expected["rtu"]),
        _calc(f"(1+2*({count}+1)+2)*{ascii_bits}", expected["ascii"]),
    )


def _cycle(q: QuestionInput, stem: str) -> CompoundPlan:
    _require("cùng một chu kỳ" in stem and "không có lỗi" in stem)
    nodes = _integer(r"(\d{1,3}) trạm tớ\b", stem)
    extra = _integer(r"trạm tớ (?:cộng thêm|cộng|\+) (\d{1,3}) bức điện", stem)
    bits = _integer(r"bức điện (?:chiếm|dài) (\d{1,4}) bit", stem)
    retry = _integer(r"(\d{1,3}) bức điện (?:bị )?lỗi (?:phải )?(?:gửi|truyền) lại", stem)
    period = Decimal(
        _one(r"1 bit (?:=|là) (\d{1,4}(?:[.,]\d{1,5})?) µs", stem)[1].replace(",", ".")
    )
    _require(nodes and bits and period > 0 and 0 < retry <= nodes + extra)
    _require(not re.search(r"hai lần|nhiều lần|lần thứ|\d+ lần|cộng thêm trễ", stem))

    def duration(n: int) -> Decimal:
        return (nodes + extra + n) * bits * period / 1000

    normal, repeated = duration(0), duration(retry)

    def check(opt: str) -> bool:
        part = r"(\d{1,8}(?:[.,]\d{1,8})?) (ms|µs) \((không lỗi|\d{1,3} lỗi)\)"
        m = re.fullmatch(part + r"(?: và |; |, )" + part, opt)
        if not m:
            raise _Unclear
        values = {
            m[k + 2]: Decimal(m[k].replace(",", ".")) / (1000 if m[k + 1] == "µs" else 1)
            for k in (1, 4)
        }
        _require(set(values) == {"không lỗi", f"{retry} lỗi"})
        return values["không lỗi"] == normal and values[f"{retry} lỗi"] == repeated

    return _assemble(
        q,
        "retry_cycle",
        check,
        f"Mỗi bức điện mất {bits}×{period} µs. Không lỗi có {nodes}+{extra} bức, "
        f"mất {normal} ms. Gửi lại {retry} bức mất tổng cộng {repeated} ms.",
        _calc(f"({nodes}+{extra})*{bits}*{period}/1000", normal),
        _calc(f"({nodes}+{extra}+{retry})*{bits}*{period}/1000", repeated),
    )


def _hdlc(q: QuestionInput, stem: str) -> CompoundPlan:
    _require("8 bit" in stem and re.search(r"từ bit 1 (?:đến|tới) bit 8", stem))
    _require(re.search(r"bit 1 [^.;]{0,24}i-format [^.;]{0,12}bằng 0", stem))
    _require(not re.search(r"đảo|lsb|thấp trước|bit 8 đến bit 1", stem))
    word = _one(r"\b([01]{8})\b", stem)[1]
    _require(word.startswith("0"))
    proofs = []
    values = []
    for field, limits in (("s", (2, 4)), ("r", (6, 8))):
        span = _one(rf"bit (\d)\s*[-–]\s*(\d) (?:là|=) n\({field}\)", stem)
        lo, hi = int(span[1]), int(span[2])
        _require((lo, hi) == limits)
        proofs.append(_field("0b" + word, 8 - lo, 8 - hi, 8))
        values.append(int(word[lo - 1 : hi], 2))

    def check(opt: str) -> bool:
        m = re.fullmatch(
            r"(?:khung (giám sát|thông tin|không đánh số) )?\(?([isu])-format\)?, "
            r"n\(s\) *= *(\d{1,3}), n\(r\) *= *(\d{1,3})",
            opt,
        )
        if not m:
            raise _Unclear
        return m[1] in (None, "thông tin") and m[2] == "i" and [int(m[3]), int(m[4])] == values

    return _assemble(
        q,
        "hdlc_control",
        check,
        f"Bit đầu bằng 0 nên là I-Format. "
        f"N(S) = {word[1:4]}₂ = {values[0]}, N(R) = {word[5:8]}₂ = {values[1]}.",
        *proofs,
    )


def _arbitration(q: QuestionInput, stem: str) -> CompoundPlan:
    _require(re.search(r"bit 0 (?:là mức (?:tín hiệu )?)?(?:lấn át|trội)", stem))
    _require(not re.search(r"lsb|bit 1 trội|đảo chiều|không đồng thời|bắt đầu sau", stem))
    _require(re.search(r"bit (?:thứ )?1 là msb", stem) and "bit thứ" in stem)
    width = _integer(r"mã (?:ưu tiên|định danh) (\d{1,2}) bit", stem)
    pairs = re.findall(r"\b([a-z]\w{0,5}) *= *([01]{3,29})\b", stem)
    _require(2 <= len(pairs) <= 4 and len(dict(pairs)) == len(pairs))
    _require(3 <= width <= 29 and all(len(v) == width for _, v in pairs))
    _require(len(set(v for _, v in pairs)) == len(pairs))
    _require(len(re.findall(r"\b[01]{3,}\b", stem)) == len(pairs))
    winner, value = min(pairs, key=lambda item: item[1])
    losses = {}
    proofs = []
    for name, other in pairs:
        if name == winner:
            continue
        delta = int(value, 2) ^ int(other, 2)
        losses[name] = width - delta.bit_length() + 1
        proofs.append(
            _bits(
                delta, operation="XOR", operand_a="0b" + value, operand_b="0b" + other, bit_width=32
            )
        )

    def check(opt: str) -> bool:
        m = re.fullmatch(r"trạm (\w+) thắng(?: cuộc)?[;,] (.+)", opt)
        if not m or m[1] not in dict(pairs):
            raise _Unclear
        if m[1] != winner:
            return False
        detail = m[2]
        end = re.fullmatch(r"phân xử kết thúc (?:ngay )?tại bit thứ (\d{1,2})", detail)
        if end:
            return int(end[1]) == max(losses.values())
        both = re.fullmatch(
            r"cả (\w+) và (\w+) đều bị loại (?:ngay )?tại bit thứ (\d{1,2})",
            detail,
        )
        if both:
            return set(losses) == {both[1], both[2]} and set(losses.values()) == {int(both[3])}
        claims = {}
        for clause in re.split(r" và |, ", detail):
            loss = re.fullmatch(r"(\w+) (?:dừng|bị loại) (?:ở|tại) bit thứ (\d{1,2})", clause)
            if not loss or loss[1] in claims:
                raise _Unclear
            claims[loss[1]] = int(loss[2])
        return claims == losses

    detail = ", ".join(f"{name.upper()} dừng ở bit {pos}" for name, pos in losses.items())
    return _assemble(
        q,
        "dominant_bit_arbitration",
        check,
        f"Bit 0 trội, so từ MSB. {winner.upper()} ({value}) thắng. {detail}.",
        *proofs,
    )


def _device_id(q: QuestionInput, stem: str) -> CompoundPlan:
    _require("11 bit" in stem and "bit 10 = 0" in stem and "mac-id nguồn" in stem)
    _require("mac-id đích" not in stem and "đảo" not in stem)
    _require(re.search(r"bit 9(?:\.\.|–|-)6", stem) and re.search(r"bit 5(?:\.\.|–|-)0", stem))
    raw = _one(r"\b([0-9a-f]{1,3})h\b", stem)[1]
    word = int(raw, 16)
    _require(word < 1 << 10)
    identifier, source = word >> 6, word & 63
    mapping = _one(rf"\b{identifier:04b} là ([^,;.]+)", stem)[1]
    meanings = {
        "strobe": r"quét bit|bit-strobe",
        "poll": r"hỏi tuần tự|polling",
        "cos": r"\bcos\b|tuần hoàn|thay đổi trạng thái",
    }
    kinds = [k for k, p in meanings.items() if re.search(p, mapping)]
    _require(len(kinds) == 1 and re.search(r"slave|trạm tớ", mapping))

    def check(opt: str) -> bool:
        addr = _integer(r"mac-id nguồn *= *(\d{1,3})$", opt)
        names = [k for k, p in meanings.items() if re.search(p, opt)]
        _require(len(names) == 1 and re.search(r"trạm (?:chủ|tớ)", opt))
        return names == kinds and "trạm tớ" in opt and "trạm chủ" not in opt and source == addr

    return _assemble(
        q,
        "device_identifier",
        check,
        f"{raw.upper()}H = 0 | {identifier:04b} | {source:06b}. {mapping}, MAC-ID nguồn {source}.",
        _field("0x" + raw, 9, 6),
        _field("0x" + raw, 5, 0),
    )


def _exception_crc(q: QuestionInput, stem: str) -> CompoundPlan:
    _require("rtu" in stem and "mã hàm" in stem and "báo lỗi" in stem and "msb" in stem)
    _require("thứ tự" in stem and "truyền" in stem and "lên 1" in stem)
    _require(not re.search(r"byte cao trước|đảo byte|không phải rtu|crc-32", stem))
    code = _one(r"mã hàm (?:(\d{1,3}) thập phân, tức )?([0-9a-f]{2})h\b", stem)
    func = int(code[2], 16)
    _require(0 < func < 128 and (code[1] is None or int(code[1]) == func))
    crc = _one(r"\b([a-f0-9]{4})h\b", stem)[1]
    low, high = int(crc[2:], 16), int(crc[:2], 16)
    exception = func | 128

    def check(opt: str) -> bool:
        m = re.fullmatch(
            r"mã hàm (?:báo )?lỗi ([0-9a-f]{2})h(?: \((\d{1,3}) thập phân\))?; "
            r"truyền byte (cao|thấp) ([0-9a-f]{2})h trước, byte (cao|thấp) ([0-9a-f]{2})h sau",
            opt,
        )
        if not m:
            raise _Unclear
        return (
            int(m[1], 16) == exception
            and (m[2] is None or int(m[2]) == exception)
            and m[3] == "thấp"
            and m[5] == "cao"
            and (int(m[4], 16), int(m[6], 16)) == (low, high)
        )

    return _assemble(
        q,
        "exception_crc_order",
        check,
        f"Đặt MSB của {func:02X}H thành 1 được {exception:02X}H. "
        f"CRC truyền byte thấp {low:02X}H trước, byte cao {high:02X}H sau.",
        _bits(exception, operation="OR", operand_a=hex(func), operand_b="0x80", bit_width=8),
        _field("0x" + crc, 7, 0),
        _field("0x" + crc, 15, 8),
    )


def _table_segments(q: QuestionInput, stem: str) -> CompoundPlan:
    _require(re.search(r"(?:tối thiểu|ít nhất) bao nhiêu bộ lặp", stem))
    _require(not re.search(r"nhánh|hình sao|dự phòng|đã lắp|mỗi bộ lặp chiếm", stem))
    nodes = _integer(r"(\d{1,5}) trạm (?:trải|trên|dọc)", stem)
    max_nodes = _integer(r"mỗi đoạn tối đa (\d{1,5}) trạm", stem)
    max_repeaters = _integer(r"tối đa (\d{1,3}) bộ lặp", stem)
    metres = r"(\d{1,3}(?:[. ]\d{3}){1,2}|\d{1,7})"
    route = _one(rf"(?:cáp|dài) {metres} m ở tốc độ (?:truyền )?(\d+(?:,\d+)?) kbit/s", stem)
    length = int(re.sub(r"[. ]", "", route[1]))
    _require("." not in route[1] or re.search(r"\d,\d", stem) or "hàng nghìn" in stem)
    rate = Decimal(route[2].replace(",", "."))
    caps = [
        int(re.sub(r"[. ]", "", n))
        for n, f in re.findall(rf"(?<![\d.,]){metres} m \((\d{{1,6}}(?:,\d+)?) kbit/s\)", stem)
        if Decimal(f.replace(",", ".")) == rate
    ]
    _require(len(caps) == 1 and min(length, nodes, max_nodes, caps[0], rate) > 0)
    cap = caps[0]
    count = max(math.ceil(length / cap), math.ceil(nodes / max_nodes))
    _require(count - 1 <= max_repeaters)

    def check(opt: str) -> bool:
        return _integer(r"^(\d{1,4}) bộ lặp$", opt) == count - 1

    return _assemble(
        q,
        "span_and_station_limits",
        check,
        f"Ở {rate} kbit/s, mỗi đoạn dài tối đa {cap} m. "
        f"max(ceil({length}/{cap}), ceil({nodes}/{max_nodes})) = {count} đoạn, "
        f"cần {count - 1} bộ lặp.",
        _calc(f"max(ceil({length}/{cap}),ceil({nodes}/{max_nodes}))-1", count - 1),
    )


def compound_question_intent(text: str) -> str:
    # Illegal addresses describe the Modbus exception condition. Preserve the
    # guard on explicit requests such as "chọn địa chỉ không hợp lệ".
    if re.search(r"\bmodbus\b", text, re.I) and re.search(r"báo lỗi", text, re.I):
        return re.sub(
            r"\b(?:nhận|do|vì|khi) địa chỉ (?:thanh ghi )?không hợp lệ",
            "địa chỉ lỗi",
            text,
            flags=re.I,
        )
    return text


def build_compound_plan(q: QuestionInput) -> CompoundPlan | None:
    stem = _clean(q.question_text)
    intent = compound_question_intent(stem)
    if q.question_type == QuestionType.TRUE_FALSE or _NEGATED.search(intent):
        return None
    rules = (
        ("can 2.0a" in stem and "can 2.0b" in stem and "phân xử" in stem, _can_frame),
        (
            "modbus" in stem and "rtu" in stem and "ascii" in stem and "tổng số bit" in stem,
            _modbus_lengths,
        ),
        ("chu kỳ" in stem and "bức điện" in stem and "trạm tớ" in stem, _cycle),
        ("hdlc" in stem and "n(s)" in stem and "n(r)" in stem, _hdlc),
        ("mã ưu tiên" in stem and "msb" in stem, _arbitration),
        ("devicenet" in stem and "giải mã" in stem, _device_id),
        ("modbus" in stem and "crc" in stem and "báo lỗi" in stem, _exception_crc),
        ("mỗi đoạn tối đa" in stem and "bộ lặp" in stem, _table_segments),
    )
    builders = [fn for ok, fn in rules if ok]
    if len(builders) != 1:
        return None
    try:
        return builders[0](q, stem)
    except (ValueError, ArithmeticError):
        return None
