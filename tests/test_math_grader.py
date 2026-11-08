import pytest

from egpc.evaluation.stats import wilson_interval
from egpc.selection.math_grader import GSM8KGrader, MathGrader, grader_for, normalize_latex

G = MathGrader()


@pytest.mark.parametrize("gold,pred", [
    ("\\frac{1}{2}", "0.5"),
    ("\\frac12", "\\dfrac{1}{2}"),
    ("\\frac{\\sqrt{2}}{2}", "\\sqrt{2}/2"),
    ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\frac{\\pi}{2})"),
    ("[2,5)", "[2,5)"),
    ("10\\text{ inches}", "10"),
    ("\\text{(C)}", "C"),
    ("x^2+2x", "2x+x^2"),
    ("90^\\circ", "90"),
])
def test_equivalent_answers_accepted(gold, pred):
    ok, how = G.grade(pred, gold)
    assert ok, (gold, pred, how)


@pytest.mark.parametrize("gold,pred", [("3", "4"), ("[2,5)", "(2,5)"), ("\\frac{1}{2}", "\\frac{1}{3}"),
                                       ("2\\sqrt{3}", "3\\sqrt{2}")])
def test_wrong_answers_rejected(gold, pred):
    assert not G.grade(pred, gold)[0]


def test_extract_last_boxed_raw_latex():
    assert G.extract("so \\boxed{1} wait, actually \\boxed{\\frac{3}{4}}.") == "\\frac{3}{4}"
    assert G.extract("no box here, 42") is None
    assert G.extract(None) is None


def test_no_answer_and_fallback():
    assert G.grade(None, "3") == (False, "no_answer")
    assert normalize_latex("\\text{ Monday }.") == normalize_latex("monday")


def test_grader_for_and_gsm8k():
    assert isinstance(grader_for("gsm8k"), GSM8KGrader)
    assert isinstance(grader_for("math_train"), MathGrader)
    g = GSM8KGrader()
    assert g.grade(g.extract("total \\boxed{1,000}"), "1000") == (True, "numeric")
    with pytest.raises(ValueError):
        grader_for("nope")


def test_wilson_interval():
    lo, hi = wilson_interval(49, 50)
    assert 0.89 < lo < 0.9 and 0.99 < hi <= 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)
