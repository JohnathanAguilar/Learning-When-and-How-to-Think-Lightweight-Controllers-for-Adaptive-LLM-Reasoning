"""Jev action vocabulary (research plan §2.2) and eligibility masks."""

from __future__ import annotations

from enum import Enum
from typing import Iterable


class Action(str, Enum):
    CONTINUE = "CONTINUE"
    VERIFY = "VERIFY"
    BACKTRACK = "BACKTRACK"
    BRANCH = "BRANCH"
    ANSWER = "ANSWER"


# Criteria descriptions sent to Jev's `choice` question (plan §2.5). Keep fixed across methods.
ACTION_CRITERIA: dict[Action, str] = {
    Action.CONTINUE: "Continue the current reasoning without redirection",
    Action.VERIFY: "Check a specific uncertain earlier step",
    Action.BACKTRACK: "Return to a saved checkpoint and revise",
    Action.BRANCH: "Create one alternative continuation from this state",
    Action.ANSWER: "Conclude the reasoning and give the final answer",
}

ALL_ACTIONS: tuple[Action, ...] = tuple(Action)

# Branch gate (method G): a separate binary Jev question asked only when BRANCH is eligible.
BRANCH_GATE_CRITERIA: dict[str, str] = {
    "BRANCH": "Start one additional independent reasoning path from this state now (extra compute; "
              "the two paths' answers are compared at the end)",
    "NO_BRANCH": "Keep a single reasoning path for now",
}
BRANCH_GATE_INSTRUCTIONS = ("Decide whether starting a second, independent reasoning path from this state now "
                            "is likely to raise the chance of a correct final answer enough to justify its extra "
                            "compute under the remaining budget.")


def criteria_for(eligible: Iterable[Action | str]) -> dict[str, str]:
    """Criteria dict for the eligible actions only, in canonical order (masked actions are omitted)."""
    wanted = {Action(a) for a in eligible}
    if not wanted:
        raise ValueError("at least one action must be eligible")
    return {a.value: ACTION_CRITERIA[a] for a in ALL_ACTIONS if a in wanted}
