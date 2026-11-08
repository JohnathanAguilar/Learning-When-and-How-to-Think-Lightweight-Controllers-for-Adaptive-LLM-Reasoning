"""Token/decision budgets and action eligibility (research plan §2.4).

Eligibility masks are shared by every controller (Jev, bandit, router, fixed policy) so methods are
never compared with different available actions.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from egpc.actions import ALL_ACTIONS, Action
from egpc.state import ReasoningState


@dataclass
class Budget:
    max_completion_tokens: int = 4096        # total generated tokens across all paths and actions
    max_steps_per_path: int = 64             # safety cap
    max_decisions_per_path: int = 8          # controller calls per path; afterwards CONTINUE only
    max_paths: int = 2
    fork_budget: int = 1
    used_completion_tokens: int = 0
    forks_used: int = 0
    decisions: Counter = field(default_factory=Counter)

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any] | None) -> "Budget":
        return cls(**(cfg or {}))

    @property
    def remaining(self) -> int:
        return max(0, self.max_completion_tokens - self.used_completion_tokens)

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0

    def charge(self, completion_tokens: int) -> None:
        self.used_completion_tokens += completion_tokens

    def decisions_left(self, path_id: int) -> int:
        return max(0, self.max_decisions_per_path - self.decisions[path_id])

    def to_dict(self) -> dict[str, Any]:
        return {"max_completion_tokens": self.max_completion_tokens,
                "used_completion_tokens": self.used_completion_tokens,
                "forks_used": self.forks_used, "decisions": dict(self.decisions)}


def eligible_actions(state: ReasoningState, path_id: int, budget: Budget) -> list[Action]:
    """Actions allowed now, in canonical order. ANSWER is always allowed."""
    path = state.path(path_id)
    n = len(path.steps)
    if path.finished or budget.exhausted:
        return [Action.ANSWER]
    ok = {Action.ANSWER}
    if n < budget.max_steps_per_path:
        ok.add(Action.CONTINUE)
    if n >= 1:
        ok.add(Action.VERIFY)
    if n >= 2:                      # rollback target must be a checkpoint >= 1 (no full restart)
        ok.add(Action.BACKTRACK)
    if n >= 1 and budget.forks_used < budget.fork_budget and len(state.paths) < budget.max_paths:
        ok.add(Action.BRANCH)
    return [a for a in ALL_ACTIONS if a in ok]
