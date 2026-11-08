"""Graders: one interface for GSM8K (numeric) and MATH (symbolic, via math-verify)."""

from __future__ import annotations

import re

from egpc.selection.answer_extraction import _last_boxed, extract_answer, is_correct


class GSM8KGrader:
    name = "gsm8k_numeric"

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


def grader_for(kind: str):
    if kind == "gsm8k":
        return GSM8KGrader()
    if kind in ("math_train", "math500"):
        return MathGrader()
    raise ValueError(f"no grader for dataset kind {kind!r}")
