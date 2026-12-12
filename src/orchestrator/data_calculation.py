"""Checked interpretations of binary records and protocol fields for E06.

Keep row boundaries and leading zeros. A plan is only a proposed result until the
orchestrator has executed and checked the indicated P0 operation.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from decimal import Decimal
from unicodedata import normalize

from src.contracts.models import AnswerLabel, QuestionInput, QuestionType
from src.orchestrator.verified_calculation import VerifiedPlan, scalar_plan
from src.tools.base import ToolExecutionError
from src.tools.industrial import gf2_polynomial_remainder, resolve_crc_generator

_HEX_BYTE = r"(?:0x)?[0-9a-f]{2}"
_DECIMAL = r"\d{1,9}(?:[.,]\d{1,8})?"


def _record(text: str, pattern: str) -> str | None:
    """A standalone row, or a punctuated record when a transport collapsed newlines."""
    rows = re.findall(rf"^{pattern}$", text, re.M)
    if not rows and "\n" not in text:
        rows = re.findall(
            rf"(?:^|[.:;] )({pattern})(?=$|[.;,]| [^\W\d_][^\W\d_]{{2,}}\b)", text
        )
    return rows[0] if len(rows) == 1 else None


def _choice(
    question: QuestionInput, pattern: str, matches: Callable[[re.Match[str]], bool]
) -> tuple[AnswerLabel, ...]:
    """Require a single solution and reject unparsed options, including extra conditions."""
    labels = []
    for opt in question.options:
        value = " ".join(opt.text.lower().replace("−", "-").split())
        parsed = re.fullmatch(pattern, value)
        if parsed is None:
            return ()
        if matches(parsed):
            labels.append(opt.label)
    return tuple(labels) if len(labels) == 1 else ()


def _missing_lrc_byte(q: QuestionInput, text: str) -> VerifiedPlan | None:
    if not (
        re.search(r"byte (?:bị mất|thiếu|chưa biết)", text)
        and re.search(r"(?:chia hết cho|mod(?:ulo)?) 256\b", text)
        and re.search(r"(?:kể cả|(?:bao )?gồm(?: cả)?|tính cả) (?:byte )?lrc", text)
    ):
        return None
    token = rf"(?:{_HEX_BYTE}|\?\?)"
    record = _record(text, rf"{token}(?: {token}){{1,255}}")
    if record is None:
        return None
    row = record.split()
    if row.count("??") != 1 or row[-1] == "??":
        return None
    known = bytes(int(value, 16) for value in row if value != "??")
    declared = re.findall(rf"byte cuối ({_HEX_BYTE})\b", text)
    if any(int(value, 16) != known[-1] for value in declared):
        return None
    total = sum(known)
    missing = -total % 256
    labels = _choice(q, _HEX_BYTE, lambda m: int(m[0], 16) == missing)
    if not labels:
        return None
    return VerifiedPlan(
        "missing_lrc_byte", "bitwise_calculator",
        {"operation": "LRC_MODBUS", "hex_bytes": known.hex(" ").upper()},
        {"result_dec": missing, "result_hex": f"0x{missing:02X}"}, labels,
        f"Tổng các byte đã biết kể cả LRC là {total}. Byte thiếu bằng "
        f"(−{total}) mod 256 = {missing} = 0x{missing:02X}.",
    )


def _crc_codewords(q: QuestionInput, text: str) -> VerifiedPlan | None:
    """Divide complete words directly; independently regenerate one valid systematic word."""
    text = re.sub(r"\bkhông (?:(?:nối|thêm|bổ sung)(?: thêm)? bit 0|đảo bit)\b", "", text)
    target = re.findall(r"số dư (?:bằng |là )?([01]+)\b", text)
    if not (
        re.search(r"từ mã (?:\d+ bit )?(?:đã )?(?:gồm|chứa|có|bao gồm) (?:cả )?crc", text)
        and re.search(r"bit cao nhất (?:đứng |đi )?trước|msb[- ]first", text)
        and re.search(r"chia (?:trực tiếp )?(?:cả|toàn bộ|từng|mỗi) từ mã", text)
        and re.search(r"(?:chọn|tìm|xác định) (?:tất cả )?(?:các )?từ mã "
                      r"(?:cho|có) số dư (?:bằng |là )?0+\b", text)
        and len(target) == 1
    ) or re.search(
        r"\b(?:đảo|phản xạ|phản chiếu|xor|lsb|thấp nhất|nối|thêm|bổ sung|khởi tạo|bù|"
        r"reflect(?:ed|ion)?|invert(?:ed)?|reverse[ds]?|không)\b", text
    ):
        return None
    generators = set(re.findall(r"(?:chuỗi|từ mã cho|đa thức sinh) ([01]+)\b", text))
    polys = re.findall(r"g\s*\(x\)\s*=\s*([^,;\n.]+)", text)
    if len(polys) > 1:
        return None
    if polys and re.fullmatch("[01]+", polys[0].strip()):
        generators.add(polys.pop().strip())
    if len(generators) > 1:
        return None
    try:
        generator = resolve_crc_generator(next(iter(generators), None), next(iter(polys), None))
    except ToolExecutionError:
        return None
    degree = len(generator) - 1
    if len(target[0]) not in (1, degree) or any(
        int(n) != degree for n in re.findall(r"(?:bậc|độ dài crc) (\d{1,4})\b", text)
    ):
        return None
    widths = {int(n) for n in re.findall(r"từ mã (\d{1,4}) bit", text)}
    words = {opt.label: "".join(opt.text.split()) for opt in q.options}
    widths.update(map(len, words.values()))
    if len(widths) != 1 or not degree < widths.pop() <= 256:
        return None
    if any(re.fullmatch("[01]+", word) is None for word in words.values()):
        return None
    remainders = {
        label: gf2_polynomial_remainder(int(word, 2), int(generator, 2))
        for label, word in words.items()
    }
    checks = {label: remainder == 0 for label, remainder in remainders.items()}
    labels = tuple(sorted(label for label, passed in checks.items() if passed))
    if not labels or (q.question_type == QuestionType.SINGLE_CHOICE and len(labels) != 1):
        return None
    valid = words[labels[0]]
    detail = ", ".join(f"{k.value}={v:0{degree}b}" for k, v in remainders.items())
    return VerifiedPlan(
        "crc_codewords", "bitwise_calculator",
        {"operation": "CRC_POLYNOMIAL", "data_bits": valid[:-degree],
         "generator_bits": generator},
        {"generator_bits": generator, "codeword": valid, "verification_passed": True,
         "remainder_bits": valid[-degree:], "verification_remainder": "0" * degree},
        labels, f"Chia trực tiếp từng từ mã cho {generator} theo modulo 2. "
        f"Số dư {detail}. Chọn các từ mã có dư 0.", checks,
    )


def _parity_matrix(q: QuestionInput, text: str) -> VerifiedPlan | None:
    if not (
        re.search(r"mỗi hàng và mỗi cột .*?số bit 1 chẵn", text)
        and re.search(r"đúng (?:1|một) bit dữ liệu bị đảo", text)
        and re.search(r"cột 1 là bit cao nhất", text)
        and "hàng k" in text and re.search(r"bỏ (?:bit )?p\b", text)
        and "vị trí lỗi" in text and "thập phân không dấu" in text
    ) or "lẻ" in text:
        return None
    if "\n" not in text:
        # Split only the delimited matrix. Every vertical bar must belong to a parsed row.
        block = re.search(r"\b1(?: \d{1,2}){0,31} *\| *p h1 .+? k [01 ]+\| *[01]\b", text)
        if not block or block[0].count("|") != text.count("|"):
            return None
        table = re.split(r" (?=(?:h\d{1,2}|k) )", block[0])
    else:
        table = [line for line in text.splitlines() if "|" in line]
    if not 4 <= len(table) <= 66:
        return None
    header = table[0].split("|")
    cols = header[0].split()
    width = len(cols)
    if (
        len(header) != 2 or header[1].strip() != "p" or not 1 <= width <= 32
        or cols != [str(i) for i in range(1, width + 1)]
    ):
        return None
    data = []
    for index, line in enumerate(table[1:], 1):
        name = "k" if index == len(table) - 1 else f"h{index}"
        row = re.fullmatch(rf"{name} ([01 ]+) *\| *([01])", line)
        if row is None:
            return None
        bits = row[1].replace(" ", "") + row[2]
        if len(bits) != width + 1:
            return None
        data.append(bits)
    rows = [i for i, bits in enumerate(data) if bits.count("1") % 2]
    columns = [j for j, bits in enumerate(zip(*data, strict=True)) if bits.count("1") % 2]
    if len(rows) != 1 or len(columns) != 1 or rows[0] == len(data) - 1 or columns[0] == width:
        return None
    i, j = rows[0], columns[0]
    payload = data[i][:-1]
    mask = 1 << (width - 1 - j)
    corrected = int(payload, 2) ^ mask
    labels = _choice(
        q, r"h(\d{1,2}), cột (\d{1,2}), giá trị (\d{1,10})",
        lambda m: tuple(map(int, m.groups())) == (i + 1, j + 1, corrected),
    )
    if not labels:
        return None
    return VerifiedPlan(
        "parity_matrix", "bitwise_calculator",
        {"operation": "XOR", "operand_a": "0b" + payload, "operand_b": hex(mask),
         "bit_width": 32},
        {"result_dec": corrected, "result_bin": f"{corrected:032b}"}, labels,
        f"Hàng H{i+1} và cột {j+1} có số bit 1 lẻ. Đảo bit giao nhau, bỏ P, "
        f"thu được {corrected:0{width}b}₂ = {corrected}.",
    )


def _hdlc_destuff(q: QuestionInput, text: str) -> VerifiedPlan | None:
    if not (
        re.search(r"(?:đã )?(?:bỏ|loại bỏ) (?:hai|2|các) cờ", text)
        and re.search(r"(?:chèn|nhồi) (?:đúng )?(?:một |1 )?bit 0 (?:ngay )?sau "
                      r"(?:mỗi )?(?:chuỗi )?(?:năm|5) bit 1 liên tiếp", text)
        and re.search(r"chuỗi (?:bit )?gốc", text)
    ):
        return None
    record = _record(text, r"[01]+(?: [01]+)*")
    if record is None:
        return None
    wire = record.replace(" ", "")
    # Re-stuffing must reproduce the entire stream, including consecutive payload zeros.
    payload = wire.replace("111110", "11111")
    if not 1 <= len(payload) <= 64 or payload.replace("11111", "111110") != wire:
        return None
    labels = _choice(q, r"[01 ]+", lambda m: m[0].replace(" ", "") == payload)
    if not labels:
        return None
    return VerifiedPlan(
        "hdlc_destuff", "convert_number_base", {"value": payload, "from_base": 2},
        {"dec_unsigned": int(payload, 2), "bin": payload.lstrip("0") or "0"}, labels,
        f"Bỏ đúng một bit 0 sau mỗi dãy năm bit 1. Bỏ {len(wire)-len(payload)} bit "
        f"đệm, còn {payload} ({len(payload)} bit). Nhồi lại khớp chuỗi nhận.",
    )


def _signed_register_scale(q: QuestionInput, text: str) -> VerifiedPlan | None:
    """Resolve word order and byte order separately, then apply the affine transform."""
    if not (
        re.search(r"(?:hai|2) thanh ghi 16 bit", text)
        and re.search(r"32 bit có dấu theo mã bù (?:hai|2)", text)
        and "nhiệt độ" in text and "°c" in text
    ) or re.search(r"không dấu|làm tròn|°f", text):
        return None
    words = re.findall(r"từ (cao|thấp) (?:đứng )?trước,? (?:từ )?(cao|thấp) sau", text)
    orders = re.findall(r"byte (cao|thấp) (?:đứng )?trước", text)
    record_text = _record(text, rf"{_HEX_BYTE}(?: {_HEX_BYTE}){{3}}")
    formulas = re.findall(
        rf"\bt\s*=\s*([+-]?{_DECIMAL})\s*[×*]\s*n\s*([+-])\s*({_DECIMAL})"
        r"\s*(?:theo )?°c\b", text,
    )
    if (
        len(words) != 1 or words[0][0] == words[0][1] or len(orders) != 1
        or record_text is None or len(formulas) != 1
    ):
        return None
    record = bytes(int(b, 16) for b in record_text.split())
    halves = [record[:2], record[2:]]
    if words[0][0] == "thấp":
        halves.reverse()
    packed = b"".join(part if orders[0] == "cao" else part[::-1] for part in halves)
    raw = int.from_bytes(packed, "big", signed=True)
    scale, sign, offset = formulas[0]
    value = Decimal(scale.replace(",", ".")) * raw + Decimal(sign + offset.replace(",", "."))
    labels = _choice(
        q, rf"([+-]?{_DECIMAL}) *°c", lambda m: Decimal(m[1].replace(",", ".")) == value
    )
    if not labels:
        return None
    word = "0x" + packed.hex().upper()
    result = format(value, "f").replace(".", ",")
    return VerifiedPlan(
        "signed_register_scale", "convert_number_base",
        {"value": word, "from_base": 16, "bit_width": 32, "signed": True},
        {"dec_signed": raw, "hex": word}, labels,
        f"Ghép theo thứ tự từ và byte được {word}, bù hai 32 bit cho N = {raw}. "
        f"T = {scale} × ({raw}) {sign} {offset} = {result} °C.",
    )


def _can_arbitration(q: QuestionInput, text: str) -> VerifiedPlan | None:
    if not (
        "cùng định dạng" in text and "từ trái sang phải" in text
        and re.search(r"bus (?:mang giá trị|là) 0", text)
        and "từ 1 ở bên trái" in text and "trạm nào thắng" in text and "bit thứ" in text
    ):
        return None
    widths = re.findall(r"mã định danh (\d{1,2}) bit", text)
    if len(widths) != 1 or int(widths[0]) not in (11, 29):
        return None
    width = int(widths[0])
    records = list(re.finditer(r"\b([a-z]\w{0,7}) ([01]{11,29})\b", text))
    entries = [(row[1], row[2]) for row in records]
    if (
        len(entries) < 2 or len(dict(entries)) != len(entries)
        or any(len(word) != width for _, word in entries)
        or any(text[left.end():right.start()].strip()
               for left, right in zip(records, records[1:], strict=False))
        or len(re.findall(r"\b[0-9]{4,}\b", text)) != len(entries)
        or len(re.findall(r"\b[a-z]\w{0,7} \w*[01]\w{4,}\b", text)) != len(entries)
        or ("\n" in text and any(
            not re.fullmatch(r"[a-z]\w{0,7} [01]{11,29}", line)
            for line in text.splitlines() if re.match(r"^[a-z]\w{0,7} \d", line)
        ))
    ):
        return None
    # With dominant 0, the second smallest ID is the last rival to withdraw.
    (winner, first), (_, second) = sorted(entries, key=lambda item: item[1])[:2]
    diff = int(first, 2) ^ int(second, 2)
    if not diff:
        return None
    position = width - diff.bit_length() + 1
    labels = _choice(
        q, r"([a-z]\w{0,7}), sau bit thứ (\d{1,2})",
        lambda m: m[1] == winner and int(m[2]) == position,
    )
    if not labels:
        return None
    return VerifiedPlan(
        "can_arbitration", "bitwise_calculator",
        {"operation": "XOR", "bit_width": 32,
         "operand_a": "0b" + first, "operand_b": "0b" + second},
        {"result_dec": diff}, labels,
        f"Bit 0 trội nên trạm {winner.upper()} có mã nhỏ nhất thắng. Mã {first} và "
        f"{second} khác nhau lần đầu tại bit {position}, khi đó chỉ còn {winner.upper()}.",
    )


def _modbus_read_range(q: QuestionInput, text: str) -> VerifiedPlan | None:
    if not (
        re.search(r"mã hàm modbus (?:0x)?0[34]\b", text)
        and "tính cả hai đầu" in text and "byte cao trước" in text
        and re.search(r"địa chỉ bắt đầu rồi (?:hai|2) byte số lượng", text)
        and re.search(r"(?:bốn|4) byte hex (?:ngay )?sau mã hàm", text)
    ) or "byte thấp trước" in text:
        return None
    bounds = re.findall(r"từ thanh ghi (\d{1,6}) đến (\d{1,6})\b", text)
    origins = re.findall(r"thanh ghi (\d{1,6}) có địa chỉ giao thức bằng 0\b", text)
    if len(bounds) != 1 or len(origins) != 1:
        return None
    start, end = map(int, bounds[0])
    origin = int(origins[0])
    address, count = start - origin, end - start + 1
    if address < 0 or end - origin > 0xFFFF or not 1 <= count <= 125:
        return None
    encoded = address.to_bytes(2, "big") + count.to_bytes(2, "big")
    labels = _choice(
        q, r"(?:[0-9a-f]{2} *){4}", lambda m: bytes.fromhex(m[0]) == encoded
    )
    if not labels:
        return None
    return scalar_plan(
        "modbus_read_range", f"({start}-{origin})*65536+({end}-{start}+1)",
        int.from_bytes(encoded, "big"), labels,
        f"Địa chỉ {start} − {origin} = {address}. Số thanh ghi {end} − {start} + 1 "
        f"= {count}. Gửi byte cao của mỗi trường trước được {encoded.hex(' ').upper()}.",
        precision=0,
    )


def build_data_plan(question: QuestionInput) -> VerifiedPlan | None:
    """Accept only one unambiguous protocol interpretation, never a theory/negation prompt."""
    if question.question_type == QuestionType.TRUE_FALSE:
        return None
    source = normalize("NFC", question.question_text).lower().replace("−", "-")
    text = "\n".join(" ".join(line.split()) for line in source.splitlines() if line.strip())
    if re.search(r"\b(?:sai|ngoại trừ|ngoại lệ|trừ khi|hoặc|except|not)\b", text):
        return None
    if "crc" in text and "từ mã" in text:
        return _crc_codewords(question, text)
    if question.question_type != QuestionType.SINGLE_CHOICE or re.search(r"\bkhông(?! dấu)", text):
        return None
    if "lrc" in text and "??" in text:
        return _missing_lrc_byte(question, text)
    if "kiểm tra cột" in text and "|" in text:
        return _parity_matrix(question, text)
    if "hdlc" in text:
        return _hdlc_destuff(question, text)
    if "thanh ghi" in text and "bù" in text:
        return _signed_register_scale(question, text)
    if re.search(r"\bcan\b", text) and "phân xử" in text:
        return _can_arbitration(question, text)
    if "modbus" in text and "thanh ghi" in text:
        return _modbus_read_range(question, text)
    return None
