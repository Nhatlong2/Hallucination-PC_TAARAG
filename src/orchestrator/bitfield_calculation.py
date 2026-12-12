"""Verified extraction of a contiguous field from an explicitly stated register."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from unicodedata import normalize

from src.contracts.models import AnswerLabel, QuestionInput, QuestionType

_REGISTER = r"(?:thanh ghi|register)"
_REGISTER_CUE = re.compile(rf"\b{_REGISTER}\b", re.I)
_REGISTER_WIDTH = r"(?<![\w.,+-])(8|16|32) *[-‐‑–]? *bits?\b"
_REGISTER_NAME = r"(?: +[^\W\d_]\w{0,15}){0,3}"
_WORD = r"(?:0x[0-9a-f]{1,8}|0b[01]{1,32}|0|[1-9][0-9]{0,9})"
_REGISTER_DECL = re.compile(
    rf"\b(?P<register>{_REGISTER}\b{_REGISTER_NAME} +{_REGISTER_WIDTH}|"
    rf"{_REGISTER_WIDTH} +(?:PLC +)?register\b)"
    r"(?: *(?:chứa|có giá trị(?: là)?|lưu|bằng|là|contains?|holds?|with value|=|:))?"
    rf" *(?P<word>{_WORD})(?!\w|[.,][0-9])",
    re.I,
)
_WIDTH = re.compile(_REGISTER_WIDTH, re.I)
_WORD_RE = re.compile(_WORD, re.I)
_ZERO_INDEX = r"(?:b *0|bit +0|(?:đánh số bits?|number(?:ing)? bits?) (?:từ|from) (?:b *)?0)"
_LOWEST = (
    r"(?:lsb|(?:bit |phía |bên )?(?:có )?trọng số (?:thấp|nhỏ) nhất|"
    r"(?:bit )?(?:thấp nhất|ít quan trọng nhất)|(?:the )?least significant bit|"
    r"(?:bên|mép|phía) phải|(?:the )?rightmost bit)"
)
_LSB = re.compile(
    rf"\b(?:{_ZERO_INDEX} *(?:là |ở |is |= *)?\(?{_LOWEST}\)?|"
    rf"{_LOWEST} *(?:là |is |= *)?\(?{_ZERO_INDEX}\)?)\b",
    re.I,
)
_BIT = r"\b(?:b *|bits? +)[0-9]{1,2}\b"
_BIT_INDEX = re.compile(_BIT, re.I)
_RANGE = r"(?: *[-‐‑–—:] *| *\.{2,3} *| +(?:đến|tới|to|through) +)"
_DELIMITER = r"(?: *, *(?:(?:và|and) +)?| +(?:và|and) +)"
_SLICE = re.compile(
    rf"{_BIT}(?:(?P<range>{_RANGE}){_BIT}|(?:{_DELIMITER}{_BIT})+)", re.I
)
_FIELD_CUE = re.compile(
    r"\b(?:tách|trích xuất|trường(?! hợp)|mã trạng thái|extract|field|slice)\b",
    re.I,
)
_DECIMAL = re.compile(r"\b(?:thập phân|hệ 10|cơ số 10|decimal|base[- ]10)\b", re.I)
_UNSIGNED = re.compile(r"\b(?:không dấu|unsigned)\b", re.I)
_ASK = re.compile(
    r"\b(?:bao nhiêu|bằng mấy|là gì|tính|xác định|what|find|compute|calculate)\b",
    re.I,
)
_UNSUPPORTED = re.compile(
    r"\b(?:sai|không|ngoại trừ|đảo|bù hai|có dấu|âm|xoay|hoán đổi|đặt bit|xóa bit|"
    r"ghi đè|ghép|endian|byte order|signed|two.s complement|msb|"
    r"trọng số (?:cao|lớn) nhất|"
    r"(?:từ )?thấp (?:đến|lên) cao|low[- ]to[- ]high|lsb[- ]first|"
    r"dịch (?:sang )?(?:trái|phải)|dời (?:sang )?(?:trái|phải)|"
    r"(?:left|right)[- ]shift|shift (?:it )?(?:left|right)|"
    r"cộng|trừ|nhân|chia|thêm|bớt|multiply|divide|subtract|add|plus|minus|"
    r"bao nhiêu (?:bit|byte)|(?<!đánh )số bit (?:của|trong)|"
    r"độ (?:dài|rộng) (?:của )?trường|số lượng bits?|chẵn lẻ|"
    r"how many (?:bits?|bytes?)|bit (?:count|length)|field (?:width|length)|parity|"
    r"not|except|false|reverse|rotate|xor|invert|or|if|nếu|hoặc|hay)\b",
    re.I,
)
_SMALL_NUMBERS = {
    name: n
    for n, name in enumerate(
        ("một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười"), 1
    )
}
_COUNTS = re.compile(rf"\b([0-9]{{1,2}}|{'|'.join(_SMALL_NUMBERS)}) +bits?\b", re.I)
_CHOICE = re.compile(r"-?[0-9]{1,10}")
_RESULT_HEX = re.compile(r"0x[0-9a-f]{1,8}", re.I)
_OPTIONAL_NULLS = frozenset(
    {"operand_b", "hex_bytes", "data_bits", "generator_bits", "generator_polynomial"}
)


def _stem(text: str) -> str:
    return " ".join(normalize("NFKC", text).replace("\x60", "").split())


def asks_bitfield_extraction(question: QuestionInput) -> bool:
    """Recognize field requests even when they do not supply verifiable operands."""
    text = _stem(question.question_text)
    indices = _BIT_INDEX.findall(_LSB.sub(" ", text))
    return bool(_REGISTER_CUE.search(text) and _FIELD_CUE.search(text) and len(indices) >= 2)


@dataclass(frozen=True)
class BitfieldPlan:
    register_literal: str
    register_value: int
    bit_width: int
    high_bit: int
    low_bit: int
    options: tuple[tuple[AnswerLabel, int], ...]

    @property
    def arguments(self) -> dict[str, Any]:
        return {
            "operation": "EXTRACT_FIELD",
            "operand_a": self.register_literal,
            "bit_width": self.bit_width,
            "high_bit": self.high_bit,
            "low_bit": self.low_bit,
        }

    @property
    def field_width(self) -> int:
        return self.high_bit - self.low_bit + 1

    @property
    def expected_value(self) -> int:
        return (self.register_value >> self.low_bit) & ((1 << self.field_width) - 1)

    @property
    def expected_bin(self) -> str:
        return f"{self.expected_value:0{self.field_width}b}"

    def matches_arguments(self, args: Mapping[str, Any]) -> bool:
        expected = self.arguments
        operand = args.get("operand_a")
        if (
            args.get("operation") != expected["operation"]
            or not isinstance(operand, str)
            or not _WORD_RE.fullmatch(operand.strip())
            or int(operand.strip(), 0) != self.register_value
        ):
            return False
        for key in ("bit_width", "high_bit", "low_bit"):
            if type(args.get(key)) is not int or args[key] != expected[key]:
                return False
        return all(
            key in expected or (key in _OPTIONAL_NULLS and value is None)
            for key, value in args.items()
        )

    def matching_label(self) -> AnswerLabel | None:
        labels = [label for label, value in self.options if value == self.expected_value]
        return labels[0] if len(labels) == 1 else None

    def has_unique_match(self) -> bool:
        return self.matching_label() is not None

    def rationale(self, label: AnswerLabel) -> str:
        indices = range(self.high_bit, self.low_bit - 1, -1)
        field = " ".join(f"b{index}" for index in indices)
        return (
            f"Thanh ghi {self.register_literal} cho "
            f"{field} = {self.expected_bin}₂ = {self.expected_value}. Chọn {label.value}."
        )

    def resolve(self, data: Mapping[str, Any]) -> tuple[AnswerLabel, str] | None:
        label = self.matching_label()
        value = data.get("result_dec")
        if (
            label is None
            or type(value) is not int
            or value != self.expected_value
            or data.get("result_bin") != self.expected_bin
        ):
            return None
        if "result_hex" in data:
            result_hex = data["result_hex"]
            if (
                not isinstance(result_hex, str)
                or not _RESULT_HEX.fullmatch(result_hex)
                or int(result_hex, 16) != value
            ):
                return None
        return label, self.rationale(label)


def build_bitfield_plan(question: QuestionInput) -> BitfieldPlan | None:
    """Parse only a single specified field with known register width and bit numbering."""
    if question.question_type != QuestionType.SINGLE_CHOICE:
        return None
    text = _stem(question.question_text)
    if not (
        _DECIMAL.search(text)
        and _UNSIGNED.search(text)
        and _ASK.search(text)
        and _FIELD_CUE.search(text)
        and _LSB.search(text)
    ) or _UNSUPPORTED.search(_UNSIGNED.sub(" ", text)):
        return None

    registers = list(_REGISTER_DECL.finditer(text))
    if len(registers) != 1:
        return None
    reg = registers[0]
    width = int(_WIDTH.findall(reg["register"])[0])
    word = reg["word"]
    value = int(word, 0)
    if value >= 1 << width:
        return None
    text = _LSB.sub(" ", text[: reg.start()] + " " + text[reg.end() :])
    text = _DECIMAL.sub(" ", text)

    slices = list(_SLICE.finditer(text))
    if len(slices) != 1:
        return None
    bit_slice = slices[0]
    indices = tuple(int(index) for index in re.findall(r"[0-9]+", bit_slice[0]))
    high, low = indices[0], indices[-1]
    if not 0 <= low < high < width:
        return None
    if bit_slice["range"] is None and indices != tuple(range(high, low - 1, -1)):
        return None

    remainder = text[: bit_slice.start()] + " " + text[bit_slice.end() :]
    for raw in _COUNTS.findall(remainder):
        count = int(raw) if raw.isdigit() else _SMALL_NUMBERS[raw.lower()]
        if count != high - low + 1:
            return None
    if re.search(r"\d", _COUNTS.sub(" ", remainder)):
        return None

    options = []
    for option in question.options:
        value_text = normalize("NFKC", option.text).strip().replace("−", "-")
        if not _CHOICE.fullmatch(value_text):
            return None
        options.append((option.label, int(value_text)))
    return BitfieldPlan(word, value, width, high, low, tuple(options))
