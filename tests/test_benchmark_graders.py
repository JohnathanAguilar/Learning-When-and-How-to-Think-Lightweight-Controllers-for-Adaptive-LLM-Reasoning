import pytest

from egpc.data.benchmarks import game24_question, load_game24
from egpc.selection.math_grader import ChoiceGrader, Game24Grader, game24_check, grader_for


@pytest.mark.parametrize("expr,nums,ok", [
    ("(10-4)*(5-1)", "1 4 5 10", True),
    ("6/(1-3/4)", "1 3 4 6", True),
    ("\\frac{6}{1-\\frac{3}{4}}", "1 3 4 6", True),
    ("(4 \\times 6) = 24", "4 6", True),
    ("8 \\div (3 - 8/3)", "3 3 8 8", True),
    ("(1+2)(8)", "1 2 8", False),        # implicit multiplication not allowed
    ("8*3", "1 3 8", False),             # unused number
    ("(5+5)*2", "2 5 5 6", False),
    ("4/(2-2)", "2 2 4", False),         # division by zero
    (None, "1 2 3 4", False),
])
def test_game24_check(expr, nums, ok):
    assert game24_check(expr, nums)[0] is ok


def test_game24_grader_and_equivalence():
    g = Game24Grader()
    assert g.extract("so \\boxed{(10-4)*(5-1)}") == "(10-4)*(5-1)"
    assert g.grade("(10-4)*(5-1)", "1 4 5 10") == (True, "game24:ok")
    assert g.equivalent("(10-4)*(5-1)", "(5-1)*(10-4)")
    assert not g.equivalent("(10-4)*(5-1)", "10+4+5+1")


@pytest.mark.parametrize("text,letter", [("\\boxed{B}", "B"), ("\\boxed{\\text{(C)}}", "C"),
                                         ("\\boxed{(D) 3.2 eV}", "D"), ("\\boxed{A or B}", None), ("none", None)])
def test_choice_grader(text, letter):
    g = ChoiceGrader()
    assert g.extract(text) == letter
    assert g.grade(letter, "B")[0] is (letter == "B")


def test_grader_for_new_kinds_and_game24_loader():
    assert type(grader_for("aime2024")).__name__ == "GSM8KGrader"
    assert isinstance(grader_for("game24"), Game24Grader) and isinstance(grader_for("gpqa_diamond"), ChoiceGrader)
    probs = load_game24()
    assert len(probs) == 1362 and probs[900].id == "game24_0900"
    assert probs[900].question == game24_question(probs[900].gold)
    assert probs[900].gold in probs[900].question
