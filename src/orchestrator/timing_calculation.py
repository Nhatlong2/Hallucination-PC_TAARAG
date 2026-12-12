"""Exact timing checks for numeric options with explicit engineering assumptions."""

from __future__ import annotations

import math
import re
from fractions import Fraction
from unicodedata import normalize

from src.contracts.models import AnswerLabel, QuestionInput, QuestionType
from src.orchestrator.verified_calculation import VerifiedPlan, scalar_plan
from src.tools.safe_math import MAX_EXPRESSION_LENGTH

_INT = r"(?:\d{1,3}(?: \d{3}){1,3}|\d{1,12})"
_NUM = rf"{_INT}(?:[.,]\d{{1,9}})?"
_US = {"s": 1_000_000, "ms": 1_000, "µs": 1, "us": 1}
_TIME = rf"(?<![\w.,])({_NUM}) *((?-i:ms|µs|us|s))(?![\w/])"
_BITS_MS = {"Mbit/s": 1_000, "kbit/s": 1, "bit/s": Fraction(1, 1_000)}
_RATE = rf"({_NUM}) *((?-i:Mbit/s|kbit/s|bit/s))\b"
_COUNT_WORDS = "không một hai ba bốn năm sáu bảy tám chín mười".split()
_COUNT = rf"({'|'.join(_COUNT_WORDS)}|\d{{1,3}})"
_CLOCK = r"\b([01]?\d|2[0-3]):([0-5]\d)\b"


class _UnsupportedTiming(Exception):
    """A required datum is missing, contradictory or ambiguous."""


def _require(valid: bool) -> None:
    if not valid:
        raise _UnsupportedTiming


def _only(pattern: str, stem: str) -> re.Match[str]:
    matches = list(re.finditer(pattern, stem, re.I))
    _require(len(matches) == 1)
    return matches[0]


def _clean(text: str) -> str:
    return " ".join(normalize("NFC", text).replace("μ", "µ").split())


def _num(text: str) -> Fraction:
    return Fraction(text.replace(" ", "").replace(",", "."))


def _count(text: str) -> int:
    return int(text) if text.isdecimal() else _COUNT_WORDS.index(text.lower())


def _duration(match: re.Match[str], offset: int = 1) -> Fraction:
    return _num(match[offset]) * _US[match[offset + 1]]


def _show(value: Fraction) -> str:
    return format(float(value), ".10g").replace(".", ",")


def _plan(
    kind: str, expression: str, expected: Fraction, checks: dict[AnswerLabel, bool],
    rationale: str, *, multiple: bool = False,
) -> VerifiedPlan:
    labels = sorted(label for label, valid in checks.items() if valid)
    _require(bool(labels) and (multiple or len(labels) == 1))
    _require(len(expression) <= MAX_EXPRESSION_LENGTH)
    return scalar_plan(
        kind, expression, float(expected), labels, rationale, checks=checks,
    )


def _single(
    q: QuestionInput, kind: str, expression: str, expected: Fraction,
    units: dict[str, int], rationale: str, *, rounded: Fraction | None = None,
) -> VerifiedPlan:
    _require(q.question_type == QuestionType.SINGLE_CHOICE)
    pattern = re.compile(rf"({_NUM}) *({'|'.join(map(re.escape, units))})\.?")
    checks = {}
    for option in q.options:
        match = pattern.fullmatch(_clean(option.text))
        if not match:
            raise _UnsupportedTiming
        checks[option.label] = _num(match[1]) * units[match[2]] == (
            expected if rounded is None else rounded
        )
    return _plan(kind, expression, expected, checks, rationale)


def _round_trip(q: QuestionInput, stem: str) -> VerifiedPlan:
    _only(r"(?:cáp dài|chiều dài (?:tuyến )?cáp)(?: là)? bao nhiêu", stem)
    _only(r"cùng (?:một )?đồng hồ", stem)
    _only(r"(?:đi và về|hai chiều) trên cùng (?:tuyến|cáp)", stem)
    _require(len(re.findall(_TIME, stem)) == 3)
    sent = _duration(_only(_TIME + r"[ ·:–-]*(?:phát|gửi) xong bit cuối", stem))
    received = _duration(_only(_TIME + r"[ ·:–-]*nhận (?:được )?bit đầu", stem))
    delay = _duration(_only(
        r"(?:phản hồi|trả lời)(?: đúng)? " + _TIME + r" sau khi nhận bit cuối", stem,
    ))
    velocity = _only(
        rf"(?:vận tốc|tốc độ)(?: là)? ({_NUM})"
        r"(?: *[×*x] *10(?:\^(\d{1,2})|([⁰¹²³⁴⁵⁶⁷⁸⁹]{1,2})))? *m/s\b", stem,
    )
    exponent = int(normalize("NFKC", velocity[2] or velocity[3] or "0"))
    speed = _num(velocity[1]) * 10**exponent
    flight = received - sent - delay
    _require(flight > 0 and 0 < speed <= 300_000_000)
    length = flight * speed / 2_000_000
    return _single(
        q, "round_trip_length", f"({received}-{sent}-{delay})*{speed}/2000000",
        length, {"m": 1, "km": 1_000},
        f"Trừ {_show(delay)} µs xử lý còn {_show(flight)} µs đi và về. "
        f"Một chiều {_show(flight / 2)} µs, chiều dài {_show(length)} m.",
    )


def _clock_drift(q: QuestionInput, stem: str) -> VerifiedPlan:
    _require(q.question_type == QuestionType.MULTI_CHOICE)
    _only(r"(?:chu kỳ|khoảng) đồng bộ (?:bảo đảm|đảm bảo|sao cho)", stem)
    _only(r"sau (?:mỗi (?:lần )?)?đồng bộ", stem)
    initial = _duration(_only(
        r"độ lệch tuyệt đối [^.!?]{0,50}?(?:lên tới|tối đa|là) " + _TIME, stem,
    ))
    limit = _duration(_only(r"(?:không vượt quá|không lớn hơn) " + _TIME, stem))
    rates = re.findall(rf"đồng hồ (\w+) (?:chạy )?(nhanh|chậm) ({_NUM}) ppm\b", stem, re.I)
    _require(len(rates) == 2 and rates[0][0].lower() != rates[1][0].lower())
    _require(len(re.findall(r"\d *ppm\b", stem, re.I)) == 2)
    if "mỗi ppm" in stem.lower():
        _only(r"mỗi ppm tương ứng 1 (?:µs|us) sai lệch mỗi giây", stem)
    _require(len(re.findall(_TIME, stem)) == 2 + int("mỗi ppm" in stem.lower()))
    a, b = (_num(ppm) * (1 if sign.lower() == "nhanh" else -1) for _, sign, ppm in rates)
    drift = abs(a - b)
    _require(drift > 0 and limit > initial)
    max_seconds = (limit - initial) / drift
    checks = {}
    for option in q.options:
        match = re.fullmatch(_TIME + r"\.?", _clean(option.text))
        if not match or _duration(match) <= 0:
            raise _UnsupportedTiming
        checks[option.label] = _duration(match) <= max_seconds * 1_000_000
    return _plan(
        "clock_drift", f"({limit}-{initial})/abs(({a})-({b}))", max_seconds, checks,
        f"Lệch ban đầu tối đa {_show(initial)} µs, trôi tương đối {_show(drift)} µs/s. "
        f"Chu kỳ phải ≤ {_show(max_seconds)} s để không vượt {_show(limit)} µs.",
        multiple=True,
    )


def _scan(q: QuestionInput, stem: str) -> VerifiedPlan:
    _only(r"từ khi tạo mẫu[^?]{0,45}lần đầu (?:PLC )?đọc được[^?]{0,24}bao lâu", stem)
    _only(r"(?:gửi|phát) (?:vào|tại) đầu (?:một )?khe truyền", stem)
    _only(r"đọc (?:mẫu )?(?:vào|tại) đầu (?:một )?vòng quét sau khi nhận đủ", stem)
    _require(len(re.findall(_TIME, stem)) == 6)
    start = _duration(_only(r"tạo mẫu (?:tại |lúc )?t *= *" + _TIME, stem))
    delay = _duration(_only(r"đầu khe đến khi nhận đủ (?:mẫu|dữ liệu) là " + _TIME, stem))
    period = (
        r"(?: PLC)? bắt đầu (?:tại|lúc) " + _TIME
        + r",? (?:rồi lặp lại mỗi|chu kỳ|lặp mỗi) " + _TIME
    )
    slot = _only("khe truyền" + period, stem)
    scan = _only("vòng quét" + period, stem)
    s, p = _duration(slot), _duration(slot, 3)
    r, t = _duration(scan), _duration(scan, 3)
    _require(p > 0 and t > 0 and start >= s and (start - s) % p != 0)
    sent = s + math.ceil((start - s) / p) * p
    ready = sent + delay
    _require(ready >= r and (ready - r) % t != 0)  # No implied policy for simultaneous events.
    read = r + math.ceil((ready - r) / t) * t
    sent_expr = f"{s}+ceil(({start}-{s})/({p}))*{p}"
    return _single(
        q, "sampling_latency", f"{r}+ceil(({sent_expr}+{delay}-{r})/({t}))*{t}-{start}",
        read - start, _US,
        f"Gửi lúc {_show(sent / 1000)} ms, nhận đủ lúc {_show(ready / 1000)} ms. "
        f"PLC đọc lúc {_show(read / 1000)} ms, trễ {_show((read - start) / 1000)} ms.",
    )


def _poll(q: QuestionInput, stem: str) -> VerifiedPlan:
    _require(q.question_type == QuestionType.MULTI_CHOICE)
    _only(r"thăm dò (?:lần lượt|tuần tự) (?:tất cả )?các trạm", stem)
    request = _num(_only(rf"mỗi lượt (?:gồm|có) ({_INT}) bit yêu cầu", stem)[1])
    reply = _num(_only(rf"({_INT}) bit (?:phản hồi|trả lời)", stem)[1])
    processing = _duration(_only(_TIME + r" xử lý", stem)) / 1000
    fixed = _duration(_only(_TIME + r" chi phí cố định", stem)) / 1000
    limit = _duration(_only(
        r"vòng quét (?:trong tối đa|không quá|không vượt quá) " + _TIME, stem,
    )) / 1000
    retries = _count(_only(
        rf"(?:cả|toàn) vòng (?:phát sinh|có) đúng {_COUNT} lượt (?:thăm dò )?lặp lại"
        r",? (?:có )?chi phí (?:bằng|như) (?:một )?lượt (?:bình )?thường", stem,
    )[1])
    _require(request > 0 and reply > 0 and len(re.findall(_TIME, stem)) == 3)
    _require(len(re.findall(r"\d *bit(?![\w/])", stem)) == 2)
    _require(not re.search(r"mỗi trạm|cho từng trạm|chi phí khác|thêm \d+ bit", stem, re.I))
    if "quy ước" in stem.lower():
        _only(r"quy ước 1 (?-i:Mbit/s *= *1 ?000 kbit/s *= *1 ?000 bit/ms)\.?$", stem)
    checks = {}
    times = []
    residuals = []
    errors = []
    for option in q.options:
        match = re.fullmatch(
            rf"({_INT}) trạm (?:ở|với) {_RATE}\.?", _clean(option.text),
        )
        if not match:
            raise _UnsupportedTiming
        stations = int(match[1].replace(" ", ""))
        rate = _num(match[2]) * _BITS_MS[match[3]]
        _require(stations > 0 and rate > 0)
        duration = fixed + (stations + retries) * ((request + reply) / rate + processing)
        checks[option.label] = duration <= limit
        errors.append(-abs(duration - limit))
        times.append(f"{option.label.value} {_show(duration)}")
        # Check the worst signed error across *all* classifications, in one tool call.
        expr = f"({stations}+{retries})*(({request}+{reply})/({rate})+{processing})"
        residuals.append(f"{expr}-{limit-fixed}" if duration <= limit else f"{limit-fixed}-{expr}")
    return _plan(
        "polling_deadline", f"max({','.join(residuals)})", max(errors),
        checks, f"Cộng {retries} lượt lặp cho toàn vòng và {_show(fixed)} ms cố định. "
        f"Thời gian (ms): {', '.join(times)}. Chọn các cấu hình ≤ {_show(limit)} ms.",
        multiple=True,
    )


def _counter(q: QuestionInput, stem: str) -> VerifiedPlan:
    _only(r"tốc độ trung bình[^?]{0,45}(?:vòng/phút|rpm)", stem)
    _only(r"(?:không bị đặt lại|không đặt lại)", stem)
    _only(r"quay (?:một|1) chiều", stem)
    _require(len(re.findall(_TIME, stem)) == 1)
    bits = int(_only(r"bộ đếm (\d{1,2}) bit không dấu", stem)[1])
    _require(0 < bits <= 52)
    modulus = 1 << bits
    _require(_num(_only(rf"quay về 0 ngay sau ({_INT})\b", stem)[1]) == modulus - 1)
    _only(r"tăng (?:1|một) đơn vị cho mỗi xung", stem)
    pulses = _num(_only(rf"({_INT}) xung mỗi vòng", stem)[1])
    elapsed = _duration(_only(r"cách nhau " + _TIME, stem)) / 1_000_000
    before = _num(_only(rf"lần đầu *:? *({_INT})\b", stem)[1])
    after = _num(_only(rf"lần sau *:? *({_INT})\b", stem)[1])
    wraps = _count(_only(rf"tràn đúng {_COUNT} lần", stem)[1])
    _require(before < modulus and after < modulus and elapsed > 0 and pulses > 0)
    count = wraps * modulus + after - before
    _require(count > 0)
    rpm = count * 60 / elapsed / pulses
    return _single(
        q, "counter_wrap", f"({wraps}*2**{bits}+{after}-{before})*60/({elapsed})/{pulses}",
        rpm, {"vòng/phút": 1, "rpm": 1},
        f"Bù {wraps} lần tràn theo môđun {modulus} được {count} xung. "
        f"{count} × 60 / ({pulses} × {_show(elapsed)}) = {_show(rpm)} vòng/phút.",
    )


def _window(q: QuestionInput, stem: str) -> VerifiedPlan:
    _only(r"cửa sổ (?:nhỏ nhất|tối thiểu) để (?:phát|truyền) liên tục", stem)
    _only(r"song công", stem)
    _only(r"mỗi khung chiếm (?:một|1) vị trí(?: cửa sổ)? (?:ngay khi|từ lúc) bắt đầu", stem)
    _only(r"mỗi ack (?:giải phóng ngay|trả ngay) (?:một|1) vị trí", stem)
    _only(r"không (?:có )?mất khung", stem)
    _only(r"không (?:có )?(?:khoảng nghỉ|khoảng cách giữa các khung)", stem)
    frame = _only(rf"khung dài ({_INT}) byte (?:ở|với) {_RATE}", stem)
    size, rate = _num(frame[1]), _num(frame[2]) * _BITS_MS[frame[3]]
    ack = _duration(_only(
        r"(?:riêng )?cho (?:từng|mỗi) khung [^.!?]{0,30}?(?:đúng )?" + _TIME
        + r" sau khi (?:bên gửi )?(?:phát|gửi) xong bit cuối", stem,
    )) / 1000
    _require(size > 0 and rate > 0 and len(re.findall(_TIME, stem)) == 1)
    _require(not re.search(r"tiêu đề|chi phí|thêm|1024|1 024|bán song công", stem, re.I))
    if re.search(r"byte *=", stem, re.I):
        _only(r"\b1 byte *= *8 bit\b", stem)
    if re.search(r"bit/s *=", stem, re.I):
        _only(r"\b1 (?-i:Mbit/s) *= *(?:10⁶|10\^6|1 ?000 ?000) (?-i:bit/s)\b", stem)
    frame_ms = size * 8 / rate
    slots = math.ceil(1 + ack / frame_ms)
    return _single(
        q, "sliding_window", f"ceil(1+{ack}*{rate}/({size}*8))", Fraction(slots),
        {"khung": 1}, f"Một khung mất {_show(frame_ms)} ms. Từ đầu khung đến ACK "
        f"mất {_show(frame_ms + ack)} ms nên cửa sổ tối thiểu {slots} khung.",
    )


def _minutes(hour: str, minute: str) -> int:
    return int(hour) * 60 + int(minute)


def _availability(q: QuestionInput, stem: str) -> VerifiedPlan:
    _only(r"(?:ngừng|gián đoạn) khi (?:có )?(?:ít nhất (?:một|1)|bất kỳ) sự cố", stem)
    _only(r"độ sẵn sàng", stem)
    _only(r"(?:thời gian hoạt động|uptime) *(?:chia cho|/) *(?:thời gian )?(?:cả |toàn )?ca", stem)
    digits = int(_only(r"(?:phần trăm|%),? làm tròn (?:đến )?(\d) chữ số thập phân", stem)[1])
    shift = _only(rf"từ {_CLOCK} đến {_CLOCK} (?:trong )?cùng ngày", stem)
    start, end = _minutes(shift[1], shift[2]), _minutes(shift[3], shift[4])
    intervals = sorted(
        (_minutes(a, b), _minutes(c, d))
        for a, b, c, d in re.findall(rf"{_CLOCK} *(?:[-–—]|đến) *{_CLOCK}", stem[shift.end():])
    )
    _require(bool(intervals) and len(re.findall(r"\d+:\d+", stem)) == 2 * len(intervals) + 2)
    merged: list[tuple[int, int]] = []
    for left, right in intervals:
        _require(start <= left < right <= end)
        if merged and left <= merged[-1][1]:
            first, last = merged.pop()
            merged.append((first, max(last, right)))
        else:
            merged.append((left, right))
    _require(len(merged) <= 8)
    downtime = sum(b - a for a, b in merged)
    duration = end - start
    pct = Fraction(100 * (duration - downtime), duration)
    _require((pct * 10**digits).denominator != 2)  # Unknown rounding policy at a tie.
    rounded = round(pct, digits)
    losses = "+".join(f"({b}-{a})" for a, b in merged)
    display = f"{float(rounded):.{digits}f}".replace(".", ",")
    return _single(
        q, "availability_intervals", f"100*({duration}-({losses}))/{duration}",
        pct, {"%": 1}, f"Gộp các khoảng ngừng trùng nhau được {downtime} phút. "
        f"Độ sẵn sàng = {duration - downtime}/{duration} × 100% = {display}%.",
        rounded=rounded,
    )


def build_timing_plan(question: QuestionInput) -> VerifiedPlan | None:
    """Decline unsupported assumptions instead of guessing or matching partial options."""
    stem = _clean(question.question_text)
    if re.search(
        r"ngoại trừ|không (?:đúng|phải|đạt|thỏa|bảo đảm|hoàn thành|kịp)|"
        r"chọn[^.?]{0,30}\bsai\b|\b(?:xấp xỉ|âm|giả sử thêm)\b|[-−] *\d+(?![\d:])",
        stem, re.I,
    ):
        return None
    lower = stem.lower()
    for cue, solve in (
        ("bit đầu", _round_trip),
        ("ppm", _clock_drift),
        ("khe truyền", _scan),
        ("thăm dò", _poll),
        ("bộ đếm", _counter),
        ("cửa sổ", _window),
        ("độ sẵn sàng", _availability),
    ):
        if cue in lower:
            try:
                return solve(question, stem)
            except _UnsupportedTiming:
                return None
    return None
