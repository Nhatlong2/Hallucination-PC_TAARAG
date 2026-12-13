"""Check named quantities independently for engineering calculations after Step 0."""

from __future__ import annotations

import math
import re
from fractions import Fraction
from unicodedata import normalize

from src.contracts.models import AnswerLabel, QuestionInput, QuestionType, format_answer_labels
from src.orchestrator.verified_calculation import VerifiedPlan, scalar_plan
from src.tools.safe_math import MAX_EXPRESSION_LENGTH

_NUMBER = r"(?:\d{1,3}(?: \d{3}){1,3}|\d{1,12})(?:[.,]\d{1,9})?"
_OPTION_NUMBER = r"(?:\d{1,3}(?: \d{3}){1,4}|\d{1,15})(?:[.,]\d{1,12})?(?:[eE][+-]?\d{1,2})?"
_VALUE = rf"(?<![\w.,+\-])({_NUMBER}) *"
_LENGTH = rf"{_VALUE}(?-i:km|m)(?![\w/])"
_TIME = rf"{_VALUE}((?-i:µs|ms|s)|giây)\b"
_RATE = rf"{_VALUE}((?-i:bit/µs|bit/ms|bit/s|kbit/s|Mbit/s))\b"
_MICROSECONDS = {"µs": 1, "ms": 1_000, "s": 1_000_000, "giây": 1_000_000}
_BITS_PER_SECOND = {
    "bit/s": 1, "bit/ms": 1_000, "kbit/s": 1_000, "bit/µs": 1_000_000, "Mbit/s": 1_000_000,
}
_AMBIGUOUS = re.compile(
    r"\b(?:ngoại trừ|sai|không (?:đúng|chính xác|đạt|phải|thỏa|độc lập|bằng)|"
    r"làm tròn|xấp xỉ|gần nhất|dung sai|sai số|truyền lại|tái truyền|"
    r"đồng thời|cộng thêm|dự phòng nóng|vòng kín|rẽ nhánh|hình sao|"
    r"không (?:thành công|đạt được|trùng|cùng)|loại trừ|gấp đôi|giảm một nửa)\b|[<>≤≥≠]", re.I,
)


class _Unsupported(ValueError):
    """A required relation is missing, ambiguous or contradicted."""


def _require(valid: bool) -> None:
    if not valid:
        raise _Unsupported


def _has(text: str, pattern: str) -> bool:
    return re.search(pattern, text, re.I) is not None


def _requested(stem: str) -> str:
    """An intermediate quantity in the givens is not the requested scalar."""
    return re.split(r"\b(?:tính|tìm|xác định|hỏi)\b", stem, flags=re.I)[-1]


def _unique(text: str, pattern: str) -> re.Match[str]:
    found = list(re.finditer(pattern, text, re.I))
    _require(len(found) == 1)
    return found[0]


def _clean(text: str) -> str:
    return " ".join(normalize("NFC", text).replace("μ", "µ").replace("−", "-").split())


def _num(text: str) -> Fraction:
    return Fraction(text.replace(" ", "").replace(",", "."))


def _fmt(number: Fraction | int) -> str:
    return f"{float(number):.10g}".replace(".", ",")


def _duration(match: re.Match[str]) -> Fraction:
    return _num(match[1]) * _MICROSECONDS[match[2]]


def _quantity_matches(value: Fraction, expected: Fraction | int) -> bool:
    # Only exact values or the six-place display of a repeating decimal are admissible.
    if value == expected:
        return True
    if not isinstance(expected, Fraction) or not value:
        return False
    denominator = expected.denominator
    for factor in (2, 5):
        while denominator % factor == 0:
            denominator //= factor
    return denominator != 1 and value == round(expected, 6)


def _check(
    q: QuestionInput,
    kind: str,
    expression: str,
    result: Fraction | int,
    explanation: str,
    fields: dict[str, tuple[Fraction | int, str]],
) -> VerifiedPlan:
    """Match complete statements. Bare values are allowed only for a single target."""
    checks: dict[AnswerLabel, bool] = {}
    _require(len(expression) <= MAX_EXPRESSION_LENGTH)
    multi = q.question_type == QuestionType.MULTI_CHOICE
    for option in q.options:
        text = _clean(option.text).removesuffix(".")
        matches = []
        for title, (expected, unit) in fields.items():
            prefix = rf"(?i:{title}) *(?::|=|là|bằng) *" if multi else ""
            match = re.fullmatch(rf"{prefix}({_OPTION_NUMBER}) *(?:{unit})", text)
            if match:
                matches.append(_quantity_matches(_num(match[1]), expected))
            if not multi:
                # The first field describes the single requested quantity.
                break
        _require(len(matches) == 1)
        checks[option.label] = matches[0]
    labels = sorted(label for label, correct in checks.items() if correct)
    _require(bool(labels) and (multi or len(labels) == 1))
    return scalar_plan(
        kind, expression, float(result), labels,
        f"{explanation} Chọn {format_answer_labels(labels, delimiter=', ')}.", checks=checks,
    )


def _segments(q: QuestionInput, stem: str) -> VerifiedPlan:
    """The last span is full for an exact multiple. Spare range is then zero."""
    _require(not _has(stem, r"\b(?:đã lắp (?!số)|đã có|có sẵn|tối đa bao nhiêu bộ|chia đều)\b"))
    lengths = list(re.finditer(_VALUE + r"(?-i:km|m)\b", stem, re.I))
    _require(len(lengths) == 2 and len(re.findall(_NUMBER, stem)) == 2)
    caps = []
    for match in lengths:
        before = stem[:match.start()]
        after = stem[match.end():]
        # A speed limit in m/s is not a maximum span in metres.
        _require(not re.match(r"^ */(?! *(?:đoạn|nhịp|chặng)\b)", after, re.I))
        if _has(
            before,
            r"(?:tối đa|giới hạn(?: mỗi đoạn)?|mức cho phép|dài đến|ngân sách|không dài quá|"
            r"từng (?:chặng|nhịp)|dùng đủ|nhịp chuẩn|sau mỗi|cực đại|"
            r"giới hạn chạy giữa hai nút kề nhau|mỗi đoạn(?: dài)?) *[:=]? *$",
        ) or _has(after, r"^ *(?:/|mỗi )(?:đoạn|nhịp|chặng)\b"):
            caps.append(match)
    _require(len(caps) == 1)
    limit = caps[0]
    total = next(match for match in lengths if match is not limit)
    _require(not stem[total.end():].startswith("/"))
    length = _num(total[1]) * (1000 if total[0].endswith("km") else 1)
    cap = _num(limit[1]) * (1000 if limit[0].endswith("km") else 1)
    _require(length > 0 and cap > 0)
    count = math.ceil(length / cap)
    repeaters = count - 1
    segments = r"số (?:nhịp|đoạn|chặng)|đoạn"
    devices = (
        r"(?:số )?(?:bộ lặp|điểm lặp|bộ tái tạo|thiết bị nối|chỗ nối cần bộ lặp|"
        r"bộ cần triển khai)|lắp tối thiểu"
    )
    fields: dict[str, tuple[Fraction | int, str]] = {
        devices: (repeaters, r"(?:bộ(?: lặp)?)?"), segments: (count, r"(?:đoạn|nhịp|chặng)?"),
    }
    explanation = (
        f"ceil({_fmt(length)}/{_fmt(cap)}) = {count} đoạn. "
        f"Số bộ lặp = {count} − 1 = {repeaters}."
    )
    if q.question_type == QuestionType.SINGLE_CHOICE:
        _require(_has(stem, r"(?:số|mấy|bao nhiêu) (?:bộ lặp|điểm lặp|bộ tái tạo)"))
        _require(not _has(stem, r"bớt|thiếu|đã dùng|số đoạn|còn lại|lắp thêm"))
    elif _has(stem, r"còn dư|dự trữ|mức dư|kéo dài thêm|phần dư|độ dài dư"):
        spare = count * cap - length
        fields[r"cáp dự trữ theo trần|mức dư|chiều dài dư"] = (spare, "m")
        explanation += f" Dư {_fmt(spare)} m."
    elif _has(stem, r"bớt|thiếu một|giảm một"):
        _require(repeaters > 0)
        fields[r"tầm thiếu một bộ|tầm phủ khi bớt một bộ"] = (repeaters * cap, "m")
        explanation += f" Bớt một bộ còn phủ {_fmt(repeaters * cap)} m."
    elif _has(stem, r"dùng đủ|nhịp chuẩn|cắt ngắn|sau mỗi"):
        last = length - repeaters * cap
        fields[r"(?:nhịp|đoạn|chặng) (?:cuối|chót)"] = (last, "m")
        explanation += f" Đoạn cuối dài {_fmt(last)} m."
    return _check(
        q, "segment_limits", f"ceil(({length})/({cap}))-1", repeaters, explanation, fields,
    )


def _echo(q: QuestionInput, stem: str) -> VerifiedPlan:
    _require(len(re.findall(_NUMBER, stem)) == 2)
    velocity = _unique(stem, _VALUE + r"(?-i:m(?:/| mỗi )(µs|ms|s))\b")
    cable = _unique(stem[:velocity.start()] + " " + stem[velocity.end():], _LENGTH)
    length = _num(cable[1]) * (1000 if cable[0].endswith("km") else 1)
    speed = _num(velocity[1]) / _MICROSECONDS[velocity[2]]
    _require(0 < speed <= 300 and length > 0)
    _require(_has(stem, r"tức thì|ngay|bỏ (?:qua )?trễ phản xạ|khứ hồi"))
    _require(not _has(stem, r"trễ xử lý|qua bộ lặp|tốc độ khác|giữ lại|tỷ số|tỉ số"))
    if q.question_type == QuestionType.SINGLE_CHOICE:
        _require(_has(_requested(stem), r"từ phát đến nhận vọng|khứ hồi|đi và về"))
        _require(not _has(stem, r"\b(?:một|1) (?:chiều|lượt)\b|từ nguồn (?:tới|đến) đích"))
    one_way = length / speed
    return _check(
        q, "echo_delay", f"2*({length})/({speed})", 2 * one_way,
        f"Một chiều {_fmt(one_way)} µs. Khứ hồi gấp đôi, {_fmt(2 * one_way)} µs.",
        {
            r"khứ hồi|hai chiều|đi và về": (2 * one_way, "µs"),
            r"một lượt|một chiều": (one_way, "µs"),
        },
    )


def _end_to_end(q: QuestionInput, stem: str) -> VerifiedPlan:
    _require(len(re.findall(_NUMBER, stem)) == 4 and "khứ hồi" not in stem.lower())
    bits = _num(_unique(stem, _VALUE + r"bit(?![\w/])")[1])
    rate = _unique(stem, _RATE)
    bps = _num(rate[1]) * _BITS_PER_SECOND[rate[2]]
    propagation = _duration(_unique(
        stem, r"(?:lan truyền|sóng đi|trễ (?:trên|đường) dây) " + _TIME,
    ))
    processing = _duration(_unique(
        stem, r"(?:xử lý(?: sau nhận)?|trễ ứng dụng bên nhận|máy nhận cần) " + _TIME,
    ))
    _require(bits > 0 and bps > 0)
    if q.question_type == QuestionType.SINGLE_CHOICE:
        _require(_has(stem, r"tổng (?:thời gian|độ trễ)|từ phát đến xử lý xong"))
    serial = bits * 1_000_000 / bps
    total = serial + propagation + processing
    return _check(
        q, "end_to_end_delay", f"{bits}*1000000/({bps})+{propagation}+{processing}", total,
        f"Phát + lan truyền + xử lý = {_fmt(serial)} + {_fmt(propagation)} + "
        f"{_fmt(processing)} = {_fmt(total)} µs.",
        {
            r"từ phát đến xử lý xong|tổng (?:thời gian|độ trễ)": (total, "µs"),
            r"đẩy khung lên dây|thời gian phát": (serial, "µs"),
        },
    )


def _baud(q: QuestionInput, stem: str) -> VerifiedPlan:
    _require(len(re.findall(_NUMBER, stem)) == 2)
    _require(_has(stem, r"ký hiệu|symbol|phần tử tín hiệu"))
    _require(not _has(stem, r"mã hóa kênh|dư thừa|tải hữu ích|băng thông"))
    speed = _num(_unique(
        stem, _VALUE + r"(?:(?-i:kBd)|nghìn (?:ký hiệu|symbol)/s|ký hiệu/ms)\b",
    )[1])
    bits = _num(_unique(stem, _VALUE + r"bit\b")[1])
    _require(speed > 0 and bits > 0 and bits.denominator == 1)
    if q.question_type == QuestionType.SINGLE_CHOICE:
        _require(_has(stem, r"tốc độ bit"))
    return _check(
        q, "baud_bitrate", f"({speed})*{bits}", speed * bits,
        f"{_fmt(speed)} kBd × {bits} bit/ký hiệu = {_fmt(speed * bits)} kbit/s.",
        {
            r"dữ liệu nhị phân|tốc độ bit": (speed * bits, "kbit/s"),
            r"(?:tốc độ )?ký hiệu|tốc độ điều chế": (speed, "kBd"),
        },
    )


def _goodput(q: QuestionInput, stem: str) -> VerifiedPlan:
    _require(len(re.findall(_NUMBER, stem)) == 3)
    rate_match = _unique(
        stem, rf"(?:mỗi giây +{_VALUE}(?:khung|frame)|"
        rf"{_VALUE}(?:khung|frame)(?:/s| mỗi giây))\b",
    )
    rate = _num(rate_match[1] or rate_match[2])
    useful = _num(_unique(stem, _VALUE + r"byte(?: tải| ứng dụng| hữu ích|/khung)\b")[1])
    extra = _unique(stem, _VALUE + r"byte (?:phụ|tiêu đề|điều khiển)\b|gắn thêm " + _VALUE + "byte")
    overhead = _num(extra[1] or extra[2])
    _require(rate > 0 and useful > 0 and not _has(stem, r"nhị phân|đệm|byte kiểm tra"))
    if q.question_type == QuestionType.SINGLE_CHOICE:
        _require(_has(stem, r"thông lượng hữu ích"))
    payload = rate * useful * 8 / 1_000
    total = rate * (useful + overhead) * 8 / 1_000
    return _check(
        q, "frame_goodput", f"{rate}*{useful}*8/1000", payload,
        f"Mỗi byte có 8 bit. Lưu lượng hữu ích {_fmt(payload)} kbit/s, "
        f"kể cả {overhead} byte phụ mỗi khung là {_fmt(total)} kbit/s.",
        {
            r"(?:thông lượng )?hữu ích": (payload, "kbit/s"),
            r"kể cả byte phụ|tổng lưu lượng": (total, "kbit/s"),
        },
    )


def _cycle(q: QuestionInput, stem: str) -> VerifiedPlan:
    _require(len(re.findall(_NUMBER, stem)) == 4)
    _require(_has(stem, r"chu kỳ") and not _has(stem, r"bỏ qua|không tính|khứ hồi"))
    if q.question_type == QuestionType.SINGLE_CHOICE:
        request = _requested(stem)
        _require(_has(request, "chu kỳ") and not _has(request, r"(?:riêng|chỉ) thời gian"))
    rate = _unique(stem, _RATE)
    bps = _num(rate[1]) * _BITS_PER_SECOND[rate[2]]
    gap = _duration(_unique(
        stem, r"(?:nghỉ|giữ im lặng) " + _TIME,
    ))
    combined = re.search(rf"\b({_NUMBER}) *\+ *({_NUMBER}) byte\b", stem)
    if combined:
        data, header = _num(combined[1]), _num(combined[2])
    else:
        data = _num(_unique(stem, _VALUE + r"byte (?:hữu ích|tải|dữ liệu)\b")[1])
        header = _num(_unique(stem, _VALUE + r"byte (?:phụ|đầu khung|tiêu đề)\b")[1])
    _require(data > 0 and bps > 0)
    sent = (data + header) * 8_000_000 / bps
    return _check(
        q, "frame_cycle", f"({data}+{header})*8000000/({bps})+{gap}", sent + gap,
        f"Phát {data + header} byte mất {_fmt(sent)} µs. "
        f"Cộng {_fmt(gap)} µs nghỉ, chu kỳ {_fmt(sent + gap)} µs.",
        {
            r"chu kỳ(?: phát| kể cả khoảng nghỉ)?": (sent + gap, "µs"),
            r"(?:chỉ )?thời gian phát": (sent, "µs"),
        },
    )


def _response(q: QuestionInput, stem: str) -> VerifiedPlan:
    _require(len(re.findall(_NUMBER, stem)) == 3 and _has(stem, r"t[ỉỷ] lệ"))
    _require(not _has(stem, r"thất bại|không phản hồi|tỷ lệ lỗi"))
    timeout = _duration(_unique(stem, _TIME))
    pair = re.search(r"(\d+) */ *(\d+) lần phản hồi", stem)
    if pair:
        count, total = int(pair[1]), int(pair[2])
    else:
        replies = _unique(
            stem, r"phản hồi (\d+) lần|(\d+) lượt (?:thành công|nhận được phản hồi)",
        )
        count = int(replies[1] or replies[2])
        total = int(_unique(stem, r"(?:trên|trong|thử) (\d+) lượt\b")[1])
    _require(total > 0 and 0 <= count <= total and timeout > 0)
    fraction = Fraction(100 * count, total)
    return _check(
        q, "response_rate", f"100*{count}/{total}", fraction,
        f"{count}/{total} lượt có phản hồi, đạt {_fmt(fraction)}%. "
        f"Hạn chờ {_fmt(timeout / 1000)} ms.",
        {
            r"t[ỉỷ] lệ (?:có )?(?:phản hồi|đáp ứng)": (fraction, "%"),
            r"hạn chờ|timeout": (timeout / 1000, "ms"),
        },
    )


def _backoff(q: QuestionInput, stem: str) -> VerifiedPlan:
    two = _has(stem, r"hai (?:trạm|nút)") or all(
        _has(option.text, r"hai trạm trùng khe|chờ cực đại") for option in q.options
    ) and any(_has(option.text, r"hai trạm trùng khe") for option in q.options)
    _require(two and _has(stem, r"\b(?:đồng xác suất|đều)\b"))
    _require(_has(stem, r"trùng khe") and not _has(stem, r"không trùng|ba (?:trạm|nút)"))
    window = _unique(stem, r"\b2 *(?:\^|\*\*) *(\d{1,2}) *- *1\b")
    k = int(window[1])
    _require(0 < k <= 30)
    _require(_has(stem[:window.start()], r"(?:0 *[.,]+|0 đến|chỉ số lớn nhất) *$"))
    collisions = re.findall(r"xung đột (?:lần )?thứ (\d+)", stem, re.I)
    _require(all(int(index) == k for index in collisions))
    delay = _duration(_unique(stem, r"(?:khe(?: dài)?|ứng với) " + _TIME)) / 1000
    rest = re.sub(r"xung đột (?:lần )?thứ \d+|\b0 *(?:[.,]+|đến)", "", stem, flags=re.I)
    _require(len(re.findall(_NUMBER, rest)) == 4 and delay > 0)
    slots = 2**k
    chance = Fraction(100, slots)
    longest = delay * (slots - 1)
    return _check(
        q, "backoff_window", f"100/(2**{k})", chance,
        f"Có {slots} khe chọn đều, độc lập. Xác suất trùng 1/{slots} = {_fmt(chance)}%. "
        f"Chờ tối đa {slots - 1} khe = {_fmt(longest)} ms.",
        {
            r"(?:hai trạm |xác suất )?trùng khe": (chance, "%"),
            r"(?:thời gian )?chờ (?:cực đại|tối đa)": (longest, "ms"),
        },
    )


def _independent(q: QuestionInput, stem: str) -> VerifiedPlan:
    _require(_has(stem, r"cả hai|hai (?:chặng|trạm|phép truyền)"))
    _require(_has(stem, r"thành công|đạt cả hai"))
    _require(not _has(stem, r"lỗi|thất bại|hoặc|không qua|mất gói"))
    if q.question_type == QuestionType.SINGLE_CHOICE:
        request = _requested(stem)
        _require(_has(request, r"thành công qua cả hai|đạt cả hai chặng"))
        _require(not _has(request, r"trượt|ít nhất một|chỉ một|bất kỳ"))
    rates = re.findall(_VALUE + "%", stem)
    _require(len(rates) == 2 and len(re.findall(_NUMBER, stem)) == 2)
    a, b = map(_num, rates)
    _require(0 <= a <= 100 and 0 <= b <= 100)
    success = a * b / 100
    return _check(
        q, "independent_steps", f"({a})*({b})/100", success,
        f"Độc lập nên xác suất cả hai thành công = {_fmt(a)}% × {_fmt(b)}% "
        f"= {_fmt(success)}%. Có ít nhất một lỗi: {_fmt(100 - success)}%.",
        {
            r"(?:thành công|đạt) cả hai(?: chặng)?": (success, "%"),
            r"(?:thất bại|trượt) ít nhất một(?: chặng)?": (100 - success, "%"),
        },
    )


def _availability(q: QuestionInput, stem: str) -> VerifiedPlan:
    _require(_has(stem, r"độ sẵn sàng"))
    _require(not _has(stem, r"không hoạt động|chỉ một|thất bại|cùng hỏng|phụ thuộc"))
    times = re.findall(_NUMBER, stem)
    _require(len(times) == 4)
    if _has(stem, r"MTBF */ *MTTR"):
        _require(len(re.findall(rf"({_NUMBER}) */ *({_NUMBER}) *(?:h|giờ)\b", stem)) == 2)
    else:
        _require(_has(stem, r"giờ giữa lỗi và để sửa|chạy trung bình|khả dụng trung bình"))
        _require(not _has(stem, r"phút|giây|ngày|tuần|tháng"))
    up1, repair1, up2, repair2 = map(_num, times)
    _require(up1 > 0 and up2 > 0)
    a = up1 / (up1 + repair1)
    b = up2 / (up2 + repair2)
    series = 100 * a * b
    parallel = 100 * (1 - (1 - a) * (1 - b))
    first = f"({up1})/({up1}+{repair1})"
    second = f"({up2})/({up2}+{repair2})"
    fields = {
        r"(?:độ sẵn sàng )?nối tiếp": (series, "%"),
        r"(?:dự phòng )?song song": (parallel, "%"),
    }
    expression, target = f"100*({first})*({second})", series
    if q.question_type == QuestionType.SINGLE_CHOICE:
        either = _has(stem, r"ít nhất một|song song")
        both = _has(stem, r"cả hai hoạt động|nối tiếp")
        _require(either != both)
        if either:
            fields = dict(reversed(list(fields.items())))
            expression = f"100*(1-(1-{first})*(1-{second}))"
            target = parallel
    else:
        _require(_has(stem, r"nối tiếp") and _has(stem, r"dự phòng|song song"))
    return _check(
        q, "module_availability", expression, target,
        f"A = MTBF/(MTBF+MTTR). Nối tiếp A₁×A₂ = {_fmt(series)}%. "
        f"Song song 1−(1−A₁)(1−A₂) = {_fmt(parallel)}%.", fields,
    )


def _legacy_bytes(q: QuestionInput, stem: str) -> VerifiedPlan:
    _require(_has(stem, r"nhị phân cũ|1024|1 024"))
    _require(not _has(stem, r"thập phân|hệ SI|không dùng|IEC|đổi sang bit"))
    _require(_has(stem, r"tương đương|theo KB/s|quy đổi|đổi sang KB/s"))
    source = _unique(stem, _VALUE + r"(?-i:MB/s)\b")
    value = _num(source[1])
    rest = stem[:source.start()] + stem[source.end():]
    rest = re.sub(
        r"(?:1 )?MB *(?:=|gấp) *1 ?024 KB|(?:1 )?KB *(?:=|gấp) *1 ?024 B|"
        r"(?i:hệ số 1 ?024 cho tiền tố byte)", "", rest,
    )
    _require(not re.search(r"\d", rest) and value > 0)
    scales = {"MB/s": 1, "kB/s": 1024, "KB/s": 1024, "B/s": 1024**2}
    checks = {}
    conversions = {}
    for option in q.options:
        match = re.fullmatch(
            rf"({_OPTION_NUMBER}) *(MB/s|kB/s|KB/s|B/s)\.?", _clean(option.text),
        )
        if not match:
            raise _Unsupported
        unit = match[2]
        expected = value * scales[unit]
        checks[option.label] = expected == _num(match[1])
        conversions[unit] = float(expected)
    labels = sorted(label for label, correct in checks.items() if correct)
    primary, *others = conversions
    plan = VerifiedPlan(
        kind="legacy_byte_rate",
        tool_name="unit_converter",
        arguments={
            "value": float(value), "from_unit": "MB/s", "to_unit": primary,
            "additional_to_units": others, "prefix_standard": "binary_legacy",
        },
        expected={"conversions": conversions, "prefix_standard": "binary_legacy"},
        labels=tuple(labels),
        checks=checks,
        rationale=(
            f"Hệ số 1024 mỗi bậc. {_fmt(value)} MB/s = {_fmt(value * 1024)} KB/s "
            f"= {_fmt(value * 1024**2)} B/s."
        ),
    )
    _require(plan.covers(q))
    return plan


def build_engineering_plan(question: QuestionInput) -> VerifiedPlan | None:
    """Require exactly one identifiable relation and a ruling on every option."""
    stem = _clean(question.question_text)
    if question.question_type == QuestionType.TRUE_FALSE or _AMBIGUOUS.search(stem):
        return None
    if not _has(stem, r"chọn|tính|đánh dấu|xác định|đếm|tìm|kiểm tra|bao nhiêu|mấy|\?"):
        return None
    rules = (
        (r"bộ lặp|điểm lặp|bộ tái tạo|số chặng|nhịp chót|vị trí nối|mối nối|số bộ nối|"
         r"nhịp cuối|ít chặng|ít bộ|chỗ nối|nối nhịp|trần từng đoạn|bớt một bộ|"
         r"thiếu một (?:điểm|bộ)|tổng mức trần|lượng thiết bị|điểm tái tạo", _segments),
        (r"nhận vọng|phản xạ|khứ hồi|vọng lại|quay đầu ngay", _echo),
        (r"trễ ứng dụng|xử lý sau nhận|đầu thu xử lý|máy nhận cần|độ trễ đúng", _end_to_end),
        (r"\bkBd\b|ký hiệu/ms|nghìn (?:ký hiệu|symbol)/s", _baud),
        (r"(?:frame|khung)(?:/s| mỗi giây)|mỗi giây \d+ (?:khung|frame)", _goodput),
        (r"chu kỳ.*(?:nghỉ|im lặng)|(?:nghỉ|im lặng).*chu kỳ", _cycle),
        (r"hạn chờ|timeout", _response),
        (r"trùng khe", _backoff),
        (r"độ sẵn sàng", _availability),
        (r"thành công qua cả hai|đạt cả hai chặng", _independent),
        (r"(?-i:MB/s).*(?:1024|1 024|nhị phân cũ)|(?:1024|1 024|nhị phân cũ).*(?-i:MB/s)",
         _legacy_bytes),
    )
    selected = [solver for pattern, solver in rules if _has(stem, pattern)]
    if len(selected) != 1:
        return None
    solver = selected[0]
    if solver in {_backoff, _availability, _independent} and not _has(stem, r"độc lập"):
        return None
    try:
        return solver(question, stem)
    except (_Unsupported, ArithmeticError):
        return None
