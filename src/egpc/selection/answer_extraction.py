"""Final-answer extraction and normalization for numeric (GSM8K-style) answers."""

from __future__ import annotations

import re
from fractions import Fraction

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def _last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, handling nested braces."""
    start = text.rfind("\\boxed")
    if start == -1:
        return None
    i = text.find("{", start)
    if i == -1:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None


def normalize_number(raw: str) -> str:
    """Canonical string for a numeric answer: '1,000.00' -> '1000', '$5' -> '5', '\\frac{1}{2}' -> '0.5'."""
    s = raw.strip()
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "").replace("\\!", "")
    frac = re.fullmatch(r"\s*(-?)\\d?frac\{(-?\d+)\}\{(\d+)\}\s*", s)
    if frac:
        value = Fraction(int(frac.group(2)), int(frac.group(3)))
        if frac.group(1):
            value = -value
        return _fmt(value)
    nums = _NUMBER.findall(s)
    if not nums:
        return s.strip().rstrip(".")
    return _fmt(Fraction(nums[-1].replace(",", "")))


def _fmt(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return format(float(value), ".10g")


def extract_answer(text: str | None) -> str | None:
    """Prefer the last \\boxed{} answer; fall back to the last number in the text."""
    if not text:
        return None
    boxed = _last_boxed(text)
    if boxed is not None and boxed.strip():
        return normalize_number(boxed)
    nums = _NUMBER.findall(text)
    return normalize_number(nums[-1]) if nums else None


def is_correct(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    try:
        return Fraction(pred) == Fraction(gold)
    except (ValueError, ZeroDivisionError):
        return pred.strip() == gold.strip()
