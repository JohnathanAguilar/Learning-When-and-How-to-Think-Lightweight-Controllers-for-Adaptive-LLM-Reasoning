"""Terminal episode reward (revised direction §4): R = 1[correct] - lambda * C / B.

C = executor completion tokens of the whole episode from ReasoningState.totals() (call_log based: every path,
VERIFY, discarded BACKTRACK work, the answer wrap-up and the answer selector, each counted once). Controller
overhead is NOT in C during training (it is a fixed per-decision forward pass); it is reported in evaluation.
`gated`: the penalty applies only to correct episodes, so a wrong-but-cheap episode is never better than a
wrong-but-expensive one (use if the plain reward encourages premature incorrect answers).
"""

from __future__ import annotations

from typing import Any


def episode_cost(record: dict[str, Any]) -> int:
    return int(record.get("completion_tokens") or 0)


def reward(correct: bool, cost: int, *, lam: float, ref_budget: int, kind: str = "linear") -> float:
    pen = lam * cost / ref_budget
    if kind == "linear":
        return float(bool(correct)) - pen
    if kind == "gated":
        return (1.0 - pen) if correct else 0.0
    raise ValueError(f"unknown reward kind {kind!r}")


def reward_for(record: dict[str, Any], cfg: dict[str, Any]) -> float:
    """Reward of one run_stepwise record; errored episodes get the failure reward at the full budget cost."""
    lam, B, kind = float(cfg.get("lam", 0.2)), int(cfg.get("ref_budget", 2000)), cfg.get("kind", "linear")
    if record.get("error"):
        return reward(False, int(cfg.get("error_cost", B)), lam=lam, ref_budget=B, kind=kind)
    return reward(bool(record["correct"]), episode_cost(record), lam=lam, ref_budget=B, kind=kind)
