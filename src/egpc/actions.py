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


def criteria_for(eligible: Iterable[Action | str]) -> dict[str, str]:
    """Criteria dict for the eligible actions only, in canonical order (masked actions are omitted)."""
    wanted = {Action(a) for a in eligible}
    if not wanted:
        raise ValueError("at least one action must be eligible")
    return {a.value: ACTION_CRITERIA[a] for a in ALL_ACTIONS if a in wanted}
