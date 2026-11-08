import pytest

from egpc.data.gsm8k import parse_gold
from egpc.selection.answer_extraction import extract_answer, is_correct, normalize_number


@pytest.mark.parametrize("text,expected", [
    ("so the answer is \\boxed{18}.", "18"),
    ("\\boxed{1,000}", "1000"),
    ("\\boxed{\\$12.50}", "12.5"),
    ("\\boxed{5.00}", "5"),
    ("first \\boxed{3} then \\boxed{7}", "7"),
    ("\\boxed{\\frac{1}{2}}", "0.5"),
    ("\\boxed{42 \\text{ dollars}}", "42"),
    ("\\boxed{-4}", "-4"),
    ("no box, total is 64 apples", "64"),
    ("", None),
    ("no numbers here", None),
])
def test_extract_answer(text, expected):
    assert extract_answer(text) == expected


def test_normalize_number():
    assert normalize_number(" $1,234 ") == "1234"
    assert normalize_number("70%") == "70"


def test_parse_gold():
    assert parse_gold("Some steps <<2*3=6>>6\n#### 1,080") == "1080"


def test_is_correct():
    assert is_correct("18", "18")
    assert is_correct("18.0", "18")
    assert not is_correct(None, "18")
    assert not is_correct("17", "18")
