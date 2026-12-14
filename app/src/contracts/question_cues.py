"""Shared question cues for prompts and deterministic answer guards."""
from __future__ import annotations

import re
from unicodedata import normalize


OPTION_NEGATION_QUESTION_RE = re.compile(
    r"\b(?:ngoại\s+trừ|ngoai\s+tru|loại\s+trừ|loai\s+tru|except|incorrect|false)\b"
    r"|\btrừ\b(?=\s*[:?]|\s+(?:phương\s+án|đáp\s+án|trường\s+hợp)\b)"
    r"|,\s*trừ\b"
    r"|\b(?:không\s+(?:đúng|phải|chính\s+xác|hợp\s+lệ|thuộc|hỗ\s+trợ|được\s+(?:phép|hỗ\s+trợ))"
    r"|khong\s+(?:dung|phai|chinh\s+xac|hop\s+le|thuoc)"
    r"|not\s+(?:true|correct|valid|accurate|allowed|supported|applicable))\b"
    r"|(?<!\bvi\s)\bsai\b(?!\s+(?:số|so|lệch|lech|pha|bit|hỏng)\b)",
    re.IGNORECASE,
)
_DESTUFF_RE = re.compile(
    r"\b(?:(?:gỡ|giải|bỏ|tách|xóa|xoá|loại\s+bỏ)\s+(?:các\s+)?(?:bit\s+)?nhồi"
    r"|(?:de-?stuff|unstuff)(?:ing)?|go_nhoi_bit"
    r"|trước\s+khi\s+nhồi|(?:chuỗi|dãy)(?:\s+bit)?\s+(?:gốc|ban\s+đầu)"
    r"(?!\s*(?:là|[:=])?\s*[\x60'\"]?(?:0b)?[01]{2,}))\b",
    re.IGNORECASE,
)


def has_option_negation_question_cue(question_text: str) -> bool:
    """Match reversed choice questions without treating 'không đồng bộ' as negation."""
    return bool(OPTION_NEGATION_QUESTION_RE.search(" ".join(normalize("NFC", question_text).split())))


def asks_for_destuffing(question_text: str) -> bool:
    """Identify questions asking to recover the original HDLC bit sequence."""
    return bool(
        _DESTUFF_RE.search(question_text)
        or (re.search(r"\bdecod(?:e|ing)\b", question_text, re.I)
            and re.search(r"\b(?:hdlc|bit[ _]stuffing|nhồi\s+bit)\b", question_text, re.I))
    )
