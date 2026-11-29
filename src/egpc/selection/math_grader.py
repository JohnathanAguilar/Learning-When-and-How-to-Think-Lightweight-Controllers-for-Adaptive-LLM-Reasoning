"""Graders: one interface for GSM8K (numeric) and MATH (symbolic, via math-verify)."""

from __future__ import annotations

import re

from egpc.selection.answer_extraction import _last_boxed, extract_answer, is_correct


class GSM8KGrader:
    name = "gsm8k_numeric"
    answer_stem = "Therefore, the final answer is $\\boxed{"

    def extract(self, text: str | None) -> str | None:
        return extract_answer(text)

    def grade(self, pred: str | None, gold: str) -> tuple[bool, str]:
        return is_correct(pred, gold), "numeric"

    def equivalent(self, a: str | None, b: str | None) -> bool:
        return a is not None and b is not None and is_correct(a, b)


def normalize_latex(s: str) -> str:
    """Conservative string normalization used only when math-verify cannot parse an answer."""
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    for a, b in (("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\left", ""), ("\\right", ""),
                 ("\\!", ""), ("\\,", ""), ("\\;", ""), ("^\\circ", ""), ("^{\\circ}", ""),
                 ("\\%", ""), ("$", "")):
        s = s.replace(a, b)
    return re.sub(r"\s+", "", s).rstrip(".").lower()


class MathGrader:
    """Extract the last \\boxed{} (raw LaTeX); check equivalence with math-verify, else string match."""
    name = "math_verify"
    answer_stem = "Therefore, the final answer is $\\boxed{"

    def extract(self, text: str | None) -> str | None:
        if not text:
            return None
        boxed = _last_boxed(text)
        return boxed.strip() if boxed and boxed.strip() else None

    def grade(self, pred: str | None, gold: str) -> tuple[bool, str]:
        if pred is None:
            return False, "no_answer"
        from math_verify import parse, verify

        try:
            g = parse(f"${gold}$")
            p = parse(f"\\boxed{{{pred}}}")
            if g and p:
                return bool(verify(g, p)), "math_verify"
        except Exception:  # noqa: BLE001 - parse/verify failures fall back, and are labelled
            pass
        return normalize_latex(pred) == normalize_latex(gold), "string_fallback"

    def equivalent(self, a: str | None, b: str | None) -> bool:
        """Symmetric answer comparison between two predictions (never uses the gold answer)."""
        if a is None or b is None:
            return False
        return self.grade(a, b)[0] or self.grade(b, a)[0]


_FRAC = re.compile(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}")


def game24_normalize(expr: str, target: int = 24) -> str:
    s = expr
    for a, b in (("\\times", "*"), ("\\cdot", "*"), ("\\div", "/"), ("×", "*"), ("÷", "/"), ("−", "-"),
                 ("\\left", ""), ("\\right", ""), ("$", "")):
        s = s.replace(a, b)
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    prev = None
    while prev != s:                                   # \frac{a}{b} -> (a)/(b), innermost first
        prev, s = s, _FRAC.sub(r"(\1)/(\2)", s)
    s = s.replace("{", "(").replace("}", ")").replace("[", "(").replace("]", ")")
    if "=" in s:                                       # "expr = 24" or "24 = expr"
        sides = [x.strip() for x in s.split("=") if x.strip()]
        s = next((x for x in sides if x.replace(" ", "") != str(target)), sides[0] if sides else "")
    return s.strip()


def game24_check(expr: str | None, numbers: str | None = None, target: int = 24) -> tuple[bool, str]:
    """Valid iff only + - * / and parentheses over integers, uses exactly `numbers` (if given), equals `target`."""
    import ast
    from fractions import Fraction

    if not expr:
        return False, "no_answer"
    try:
        tree = ast.parse(game24_normalize(expr, target), mode="eval")
    except SyntaxError:
        return False, "unparseable"
    used: list[int] = []

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            used.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            return a / b
        raise ValueError(type(node).__name__)

    try:
        value = ev(tree)
    except ZeroDivisionError:
        return False, "division_by_zero"
    except ValueError as exc:
        return False, f"disallowed:{exc}"
    if numbers is not None and sorted(used) != sorted(int(x) for x in numbers.split()):
        return False, "wrong_numbers"
    return value == target, ("ok" if value == target else f"not_{target}")


class Game24Grader:
    name = "game24_check"
    answer_stem = "Therefore, the final expression is $\\boxed{"

    def extract(self, text: str | None) -> str | None:
        return MathGrader().extract(text)

    def grade(self, pred: str | None, gold: str) -> tuple[bool, str]:
        ok, why = game24_check(pred, gold)
        return ok, f"game24:{why}"

    def equivalent(self, a: str | None, b: str | None) -> bool:
        """Two answers agree if both are valid 24-expressions over the same multiset of numbers."""
        if a is None or b is None:
            return False
        if game24_normalize(a).replace(" ", "") == game24_normalize(b).replace(" ", ""):
            return True
        nums = [re.findall(r"\d+", game24_normalize(x)) for x in (a, b)]
        return (sorted(nums[0]) == sorted(nums[1]) and game24_check(a, " ".join(nums[0]))[0]
                and game24_check(b, " ".join(nums[1]))[0])


def countdown_gold(numbers: list[int], target: int) -> str:
    return f"{' '.join(map(str, numbers))} | {target}"


def parse_countdown_gold(gold: str) -> tuple[str, int]:
    nums, target = gold.split("|")
    return nums.strip(), int(target)


class CountdownGrader:
    """Countdown: gold is "n1 n2 n3[ n4] | target"; the expression must use each number once and equal target."""
    name = "countdown_check"
    answer_stem = "Therefore, the final expression is $\\boxed{"

    def extract(self, text: str | None) -> str | None:
        return MathGrader().extract(text)

    def grade(self, pred: str | None, gold: str) -> tuple[bool, str]:
        nums, target = parse_countdown_gold(gold)
        ok, why = game24_check(pred, nums, target)
        return ok, f"countdown:{why}"

    def equivalent(self, a: str | None, b: str | None) -> bool:
        if a is None or b is None:
            return False
        return game24_normalize(a, 0).replace(" ", "") == game24_normalize(b, 0).replace(" ", "")


class ChoiceGrader:
    """Multiple choice (GPQA): the boxed answer must name one letter A-D."""
    name = "choice_letter"
    answer_stem = "Therefore, the letter of the correct choice (A, B, C, or D) is $\\boxed{"

    def extract(self, text: str | None) -> str | None:
        boxed = MathGrader().extract(text)
        if boxed is None:
            return None
        inner = re.sub(r"\\text(bf)?\{([^}]*)\}", r"\2", boxed)
        m = re.findall(r"\b([ABCD])\b", inner.upper())
        return m[0] if len(set(m)) == 1 else (m[0] if m and len(inner.strip()) <= 4 else None)

    def grade(self, pred: str | None, gold: str) -> tuple[bool, str]:
        return (pred is not None and pred == gold.strip().upper()), "choice"

    def equivalent(self, a: str | None, b: str | None) -> bool:
        return a is not None and a == b


def grader_for(kind: str):
    if kind in ("gsm8k", "aime2024"):
        return GSM8KGrader()
    if kind in ("math_train", "math500", "math_test", "compmath", "olympiadbench"):
        return MathGrader()
    if kind == "countdown":
        return CountdownGrader()
    if kind == "game24":
        return Game24Grader()
    if kind in ("gpqa_diamond", "gpqa_dev", "gpqa_memory"):
        return ChoiceGrader()
    raise ValueError(f"no grader for dataset kind {kind!r}")
