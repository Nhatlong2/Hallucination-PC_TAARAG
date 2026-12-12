"""Check quantitative choices by exact arithmetic before trusting a calculator result."""

from __future__ import annotations

import math
import re
from fractions import Fraction
from unicodedata import normalize

from src.contracts.models import (
    AnswerLabel,
    QuestionInput,
    QuestionType,
    canonicalize_answer_labels,
    format_answer_labels,
)
from src.orchestrator.verified_calculation import VerifiedPlan, scalar_plan
from src.tools.safe_math import MAX_EXPRESSION_LENGTH

_NUM = r"(?:[0-9]{1,3}(?: [0-9]{3}){1,3}|[0-9]{1,12})(?:[.,][0-9]{1,8})?"
_WORDS = "không một hai ba bốn năm sáu bảy tám chín mười".split()
_COUNT = rf"(?:{'|'.join(_WORDS)}|[0-9]{{1,3}})"
_Choices = dict[AnswerLabel, str]
_NEGATIVE = re.compile(
    r"\b(?:ngoại trừ|không (?:đúng|phải|đạt|thỏa|nằm|kịp|chính xác)|sai|trừ khi|"
    r"xấp xỉ|làm tròn|dung sai|gần đúng|gần nhất|bất đẳng thức|không được tính|"
    r"không tính là|không hợp lệ|không thể|không thuộc|không thỏa mãn)\b", re.I,
)


def _clean(text: str) -> str:
    return " ".join(normalize("NFC", text).split()).replace("−", "-")


def _count(value: str) -> int:
    if value.isdecimal():
        return int(value)
    return _WORDS.index(value.lower())


def _value(text: str) -> Fraction:
    return Fraction(text.replace(" ", "").replace(",", "."))


def _display(number: Fraction) -> str:
    return f"{float(number):.10g}".replace(".", ",")


def _plan(
    kind: str,
    expression: str,
    result: Fraction | int,
    checks: dict[AnswerLabel, bool],
    explanation: str,
) -> VerifiedPlan | None:
    labels = canonicalize_answer_labels([label for label, valid in checks.items() if valid])
    if not labels or len(expression) > MAX_EXPRESSION_LENGTH:
        return None
    return scalar_plan(
        kind, expression, float(result), labels,
        f"{explanation} Chọn {format_answer_labels(labels, delimiter=', ')}.",
        checks=checks,
    )


_PAIR = re.compile(
    rf"(?<![\w.,+-])(-?{_NUM}) *(bar|kPa|MPa|Pa) (?:ứng với|tương ứng|→) "
    rf"(-?{_NUM}) *(mA|A|mV|V)(?![\w/])",
)


def _calibration(stem: str, choices: _Choices) -> VerifiedPlan | None:
    if not (
        re.search(r"\btuyến tính\b", stem, re.I)
        and re.search(r"\b(?:nằm|thuộc) (?:đúng )?trên đường (?:hiệu )?chuẩn\b", stem, re.I)
    ):
        return None
    points = _PAIR.findall(stem)
    if len(points) != 2 or re.search(r"\d|phi tuyến|không tuyến", _PAIR.sub("", stem), re.I):
        return None
    (x0, x_unit, y0, y_unit), (x1, u, y1, v) = points
    x, y = _value(x0), _value(y0)
    dx, dy = _value(x1) - x, _value(y1) - y
    if not dx or (u, v) != (x_unit, y_unit):
        return None
    checks = {}
    for label, text in choices.items():
        pair = _PAIR.fullmatch(text)
        if not pair or (pair[2], pair[4]) != (x_unit, y_unit):
            return None
        checks[label] = (_value(pair[3]) - y) * dx == (_value(pair[1]) - x) * dy
    slope = dy / dx
    return _plan(
        "linear_calibration", f"({dy})/({dx})", slope, checks,
        f"Hệ số góc {_display(slope)} {y_unit}/{x_unit}. "
        f"Kiểm tra từng cặp theo y = {_display(y)} + {_display(slope)} × (x − {_display(x)}).",
    )


def _queue(stem: str, choices: _Choices) -> VerifiedPlan | None:
    capacity = re.findall(
        r"hàng đợi (?:chứa(?: được)? tối đa|có sức chứa|dung lượng) (\d{1,6}) bản tin",
        stem, re.I,
    )
    start = re.findall(r"ban đầu (?:có|chứa) (\d{1,6}) bản tin", stem, re.I)
    service = re.findall(
        r"mỗi nhịp,? [^.;]{0,60}?(?:lấy ra|rút|phục vụ|xử lý) (?:tối đa|nhiều nhất) "
        r"(\d{1,6}) bản tin trước,? (?:sau đó|rồi) (?:mới )?(?:nhận|thêm)",
        stem, re.I,
    )
    rows = re.findall(
        r"\bnhịp:? ([0-9 ]+?) (?:số )?bản tin đến:? ([0-9 ]+?)\.? chọn\b", stem, re.I,
    )
    if (
        any(len(group) != 1 for group in (capacity, start, service, rows))
        or not re.search(r"đầy (?:sẽ )?bị (?:loại|bỏ)", stem, re.I)
        or not re.search(r"chọn (?:tất cả )?(?:nhận xét|kết luận|phát biểu) đúng", stem, re.I)
        or re.search(r"\b(?:trừ|tăng|giảm|ưu tiên|ghi đè|tái truyền|ngoại lệ)\b", stem, re.I)
    ):
        return None
    ticks, entries = (row.split() for row in rows[0])
    limit, initial = int(capacity[0]), int(start[0])
    if (
        initial > limit or not 1 <= len(entries) <= 16
        or ticks != [str(i + 1) for i in range(len(entries))]
        or any(len(num) > 6 for num in entries)
    ):
        return None
    duration = re.findall(rf"(?:sau|mô phỏng) ({_COUNT}) nhịp\b", stem, re.I)
    n_fields = 3 + len(ticks) + len(entries) + sum(t.isdecimal() for t in duration)
    if (
        any(_count(t) != len(entries) for t in duration)
        or len(re.findall(r"\d+", stem)) != n_fields
    ):
        return None
    arrivals = list(map(int, entries))
    service_limit = int(service[0])
    dropped, stored, removed = [], [], []
    size = initial
    for arriving in arrivals:
        removed.append(min(size, service_limit))
        size += arriving - removed[-1]
        dropped.append(max(size - limit, 0))
        size = min(size, limit)
        stored.append(size)
    checks = {}
    for label, text in choices.items():
        total = re.fullmatch(
            r"tổng(?: cộng)? (?:có )?(\d{1,8}) bản tin (?:bị loại|bị mất)", text, re.I,
        )
        if total:
            checks[label] = int(total[1]) == sum(dropped)
            continue
        loss = re.fullmatch(
            r"(?:riêng )?nhịp (\d{1,2}) (?:làm mất|mất) (?:đúng )?(\d{1,7}) bản tin", text, re.I,
        ) or re.fullmatch(
            r"(?:riêng )?nhịp (\d{1,2}) có (?:đúng )?(\d{1,7}) bản tin bị (?:loại|mất)", text, re.I,
        )
        end = re.fullmatch(
            r"cuối nhịp (\d{1,2}) (?:có|còn) (\d{1,6}) bản tin trong hàng đợi", text, re.I,
        )
        observation = loss or end
        if not observation or not 1 <= int(observation[1]) <= len(entries):
            return None
        series = dropped if loss else stored
        checks[label] = series[int(observation[1]) - 1] == int(observation[2])
    # Independently verify conservation of messages across the whole run.
    return _plan(
        "bounded_queue", f"{initial} + {sum(arrivals)} - {sum(removed)} - {size}",
        sum(dropped), checks,
        f"Lấy ra trước khi nhận. Số bị loại từng nhịp {dropped}, tổng {sum(dropped)}. "
        f"Số còn lại từng nhịp {stored}.",
    )


_JOB = re.compile(
    rf"\b([A-Za-z]\d?):? (?:truyền|phát) ({_NUM}) *(ms|s),? hạn(?: chót)? ({_NUM}) *(ms|s)\b"
)


def _deadlines(stem: str, choices: _Choices) -> VerifiedPlan | None:
    if not (
        re.search(r"không (?:bị )?(?:ngắt ngang|gián đoạn)", stem, re.I)
        and re.search(r"không (?:có )?(?:khoảng nghỉ|nghỉ giữa các bản tin)", stem, re.I)
        and re.search(r"không (?:có )?chi phí (?:chuyển tiếp|chuyển đổi)", stem, re.I)
        and re.search(r"hạn chót (?:đều )?(?:được )?tính từ t *= *0\b", stem, re.I)
        and re.search(r"đúng hạn chót (?:vẫn )?(?:được )?(?:tính là )?đạt", stem, re.I)
        and re.search(r"chọn (?:tất cả )?thứ tự (?:phát|truyền).*(?:kịp|đúng) hạn", stem, re.I)
        and re.search(r"t *= *0\b[^.;]{0,40}có sẵn", stem, re.I)
    ):
        return None
    rows = _JOB.findall(stem)
    count_pattern = rf"có sẵn ({_COUNT}) bản tin\b"
    declared = re.findall(count_pattern, stem, re.I)
    remainder = re.sub(count_pattern, "", _JOB.sub("", stem), flags=re.I)
    if (
        not 2 <= len(rows) <= 8 or len(declared) != 1 or _count(declared[0]) != len(rows)
        or re.search(r"\d", re.sub(r"t *= *0\b", "", remainder, flags=re.I))
    ):
        return None
    jobs = {}
    for name, cost, unit, deadline, deadline_unit in rows:
        if name in jobs or unit != deadline_unit or unit != rows[0][2] or not _value(cost):
            return None
        jobs[name] = (_value(cost), _value(deadline))
    checks = {}
    margins = []
    bounds = []
    for label, text in choices.items():
        sequence = re.split(r" *(?:→|->) *", text)
        if len(sequence) != len(jobs) or set(sequence) != jobs.keys():
            return None
        elapsed = Fraction()
        slacks = []
        for name in sequence:
            duration, deadline = jobs[name]
            elapsed += duration
            slacks.append((deadline - elapsed, deadline, elapsed))
        margin, deadline, elapsed = min(slacks)
        checks[label] = margin >= 0
        margins.append(f"{label.value} {_display(margin)}")
        bounds.append((margin, f"({deadline}) - ({elapsed})"))
    return _plan(
        "deadline_schedule", "max(" + ", ".join(expr for _, expr in bounds) + ")",
        max(value for value, _ in bounds), checks,
        f"Trừ thời điểm hoàn tất cộng dồn khỏi hạn từng bản tin. "
        f"Dư nhỏ nhất ({rows[0][2]}) theo thứ tự: {', '.join(margins)}. Đạt khi dư ≥ 0.",
    )


def _collision(stem: str, choices: _Choices) -> VerifiedPlan | None:
    rows = re.findall(
        rf"\b({_COUNT}) (?:trạm|nút) chọn độc lập và (?:đồng xác suất|đều) "
        rf"một trong ({_COUNT}) khe\b", stem, re.I,
    )
    if (
        len(rows) != 1
        or not re.search(r"xác suất (?:có )?ít nhất (?:hai|2) (?:trạm|nút) chọn (?:cùng|trùng) khe",
                         stem, re.I)
        or re.search(r"đúng hai|không tính|không kể|loại trừ|ngoại trừ|với điều kiện", stem, re.I)
    ):
        return None
    stations, slots = map(_count, rows[0])
    if not 2 <= stations <= 10 or slots < stations:
        return None
    ranges = re.findall(r"đánh số từ (\d{1,4}) đến (\d{1,4})", stem, re.I)
    if any(int(end) - int(start) + 1 != slots for start, end in ranges):
        return None
    # Complement: the first station may take any slot, all later ones must avoid prior slots.
    probability = 1 - Fraction(math.perm(slots, stations), slots**stations)
    checks = {}
    for label, text in choices.items():
        fraction = re.fullmatch(r"(\d{1,12}) */ *([1-9]\d{0,11})", text)
        scalar = re.fullmatch(rf"({_NUM}) *(%?)", text)
        if fraction:
            value = Fraction(int(fraction[1]), int(fraction[2]))
        elif scalar:
            value = _value(scalar[1]) / (100 if scalar[2] else 1)
        else:
            return None
        checks[label] = value == probability
    if sum(checks.values()) != 1:
        return None
    product = " * ".join(str(slots - index) for index in range(stations))
    return _plan(
        "slot_collision", f"1 - ({product}) / {slots}**{stations}", probability, checks,
        f"Lấy biến cố bù là {stations} trạm chọn các khe khác nhau. "
        f"Xác suất trùng khe = 1 − ({product})/{slots}**{stations} = {probability}.",
    )


_BER_ROW = re.compile(rf"\blần ([ivx]+|\d{{1,2}}) +({_NUM}) bit đã kiểm, ({_NUM}) bit lỗi\b", re.I)
_SUPERSCRIPTS = str.maketrans("⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "+-0123456789")


def _ber_value(text: str) -> Fraction | None:
    text = re.sub(
        r"10([⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "10^" + m[1].translate(_SUPERSCRIPTS), text,
    )
    match = re.fullmatch(rf"({_NUM})(?:(?: *[×*] *10\^|[eE])([+-]?\d{{1,2}}))?", text)
    if match:
        return _value(match[1]) * Fraction(10) ** int(match[2] or 0)
    return None


def _ber(stem: str, choices: _Choices) -> VerifiedPlan | None:
    rows = _BER_ROW.findall(stem)
    if (
        not 2 <= len(rows) <= 12 or re.search(r"\d", _BER_ROW.sub("", stem))
        or not re.search(r"chọn (?:tất cả )?(?:kết luận|nhận xét) đúng", stem, re.I)
        or not re.search(r"BER là số bit lỗi chia cho tổng số bit đã kiểm\b", stem, re.I)
    ):
        return None
    trials = {}
    for name, count, errors in rows:
        total, bad = _value(count), _value(errors)
        if (
            name.lower() in trials or total.denominator != 1 or bad.denominator != 1
            or not 0 <= bad <= total or total == 0
        ):
            return None
        trials[name.lower()] = (bad / total, int(bad), int(total))
    total_errors = sum(item[1] for item in trials.values())
    total_bits = sum(item[2] for item in trials.values())
    pooled = Fraction(total_errors, total_bits)
    checks = {}
    for label, text in choices.items():
        pool = re.fullmatch(r"BER gộp (?:bằng|=) (.+)", text, re.I)
        ratio = re.fullmatch(
            rf"BER lần (\w+) gấp ({_NUM}) lần BER lần (\w+)", text, re.I,
        )
        share = re.fullmatch(
            rf"Lần (\w+) chiếm ({_NUM}) *% tổng số bit lỗi", text, re.I,
        )
        if pool and (val := _ber_value(pool[1])) is not None:
            checks[label] = pooled == val
        elif ratio and ratio[1].lower() in trials and ratio[3].lower() in trials:
            base = trials[ratio[3].lower()][0]
            if not base:
                return None
            checks[label] = trials[ratio[1].lower()][0] == _value(ratio[2]) * base
        elif share and share[1].lower() in trials and total_errors:
            checks[label] = trials[share[1].lower()][1] * 100 == _value(share[2]) * total_errors
        else:
            return None
    details = ", ".join(f"{key.upper()} = {err}/{n}" for key, (_, err, n) in trials.items())
    return _plan(
        "measured_ber", f"{total_errors} / {total_bits}", pooled, checks,
        f"BER từng lần: {details}. BER gộp = {total_errors}/{total_bits} = {_display(pooled)}.",
    )


def _sampling(stem: str, choices: _Choices) -> VerifiedPlan | None:
    # Strip only exact SI identities. Contradictory definitions leave unbound numbers.
    stem = re.sub(r"\b1 kbit *= *(?:1000|1 000) bit\b|\b1 byte *= *8 bit\b", "", stem)
    channels = re.findall(r"lấy mẫu (?:đồng thời|cùng lúc) (\d{1,4}) kênh\b", stem, re.I)
    data = re.findall(
        r"mỗi kênh (?:tạo|sinh) một (?:giá trị|mẫu) (\d{1,4}) bit [^.;]{0,64}"
        r"(?:trong|bằng) một từ (\d{1,4}) bit riêng",
        stem, re.I,
    )
    stamp = re.findall(r"(?:dùng|sử dụng) chung một dấu thời gian (\d{1,5}) byte\b", stem, re.I)
    peak = re.findall(rf"tần số tín hiệu (?:cao nhất|tối đa) là ({_NUM}) *(?-i:Hz)\b", stem, re.I)
    minimum = re.findall(rf"tần số (?:ít nhất|tối thiểu) bằng ({_NUM}) lần", stem, re.I)
    bandwidth = re.findall(
        rf"đường truyền [^.;]{{0,24}}tối đa ({_NUM}) *(?-i:(bit/s|kbit/s|Mbit/s))\b",
        stem, re.I,
    )
    if (
        any(len(matches) != 1 for matches in (channels, data, stamp, peak, minimum, bandwidth))
        or not re.search(r"(?:không có|bỏ qua) (?:mọi )?chi phí khác", stem, re.I)
        or not re.search(r"chọn .*?(?:mức|tần số) lấy mẫu .*?(?:thỏa|đáp ứng)", stem, re.I)
        or re.search(r"\b(?:nhị phân|nén|thêm|trừ|nếu|phụ phí)\b", stem, re.I)
        or len(re.findall(_NUM, stem)) != 7
    ):
        return None
    count, bits, width, overhead = map(int, (channels[0], *data[0], stamp[0]))
    if not count or not 0 < bits <= width:
        return None
    low = _value(peak[0]) * _value(minimum[0])
    rate, unit = bandwidth[0]
    scale = {"bit/s": 1, "kbit/s": 1000, "Mbit/s": 1000000}[unit]
    rate_bps = _value(rate) * scale
    high = rate_bps / (count * width + overhead * 8)
    if low <= 0 or high < low:
        return None
    checks = {}
    for label, text in choices.items():
        sample = re.fullmatch(rf"({_NUM}) *(?:mẫu/s|Hz)", text)
        if not sample:
            return None
        checks[label] = low <= _value(sample[1]) <= high
    return _plan(
        "sampling_bandwidth", f"({rate_bps})/({count}*{width} + {overhead}*8)", high, checks,
        f"Mỗi chu kỳ cần {count} × {width} + {overhead} × 8 bit. "
        f"Đồng thời {_display(low)} ≤ f ≤ {_display(high)} mẫu/s mỗi kênh.",
    )


def build_constraint_plan(question: QuestionInput) -> VerifiedPlan | None:
    """Decline unsupported constraints or any option that cannot be checked completely."""
    stem = _clean(question.question_text)
    if question.question_type == QuestionType.TRUE_FALSE or _NEGATIVE.search(stem):
        return None
    choices = {opt.label: _clean(opt.text).removesuffix(".") for opt in question.options}
    if question.question_type == QuestionType.SINGLE_CHOICE:
        return _collision(stem, choices)
    topics = (
        ("đường hiệu chuẩn", _calibration), ("đường chuẩn", _calibration),
        ("hàng đợi", _queue), ("hạn chót", _deadlines),
        ("ber", _ber), ("lấy mẫu", _sampling),
    )
    handlers = {handler for cue, handler in topics if cue in stem.lower()}
    if len(handlers) != 1:
        return None
    return handlers.pop()(stem, choices)
