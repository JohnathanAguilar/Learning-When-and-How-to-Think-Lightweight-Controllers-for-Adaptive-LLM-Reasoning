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

# Stage A interface (plan §2.3). BACKTRACK is masked until Stage B is implemented and validated.
DEFAULT_ENABLED = ("CONTINUE", "VERIFY", "BRANCH", "ANSWER")


@dataclass
class Budget:
    max_completion_tokens: int = 4096        # total generated tokens across all paths and actions
    max_path_tokens: int | None = None       # optional per-path cap (B1: 4096 per path)
    max_steps_per_path: int = 64             # safety cap
    max_decisions_per_path: int = 8          # controller calls per path; afterwards CONTINUE only
    max_paths: int = 2
    fork_budget: int = 1
    answer_reserve_tokens: int = 64          # finalization allowance for budget-forced ANSWER (still costed)
    answer_min_steps: int = 0                # A2: voluntary ANSWER needs this many reasoning steps
    max_backtracks_per_path: int = 1         # Stage B: BACKTRACK attempts per path (doc: one or two)
    enabled_actions: list[str] = field(default_factory=lambda: list(DEFAULT_ENABLED))
    used_completion_tokens: int = 0
    reserve_used: int = 0
    forks_used: int = 0
    path_used: Counter = field(default_factory=Counter)
    decisions: Counter = field(default_factory=Counter)
    backtracks: Counter = field(default_factory=Counter)

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any] | None) -> "Budget":
        return cls(**(cfg or {}))

    @property
    def remaining(self) -> int:
        return max(0, self.max_completion_tokens - self.used_completion_tokens)

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0

    def remaining_for(self, path_id: int) -> int:
        r = self.remaining
        if self.max_path_tokens is not None:
            r = min(r, max(0, self.max_path_tokens - self.path_used[path_id]))
        return r

    def path_exhausted(self, path_id: int) -> bool:
        return self.remaining_for(path_id) <= 0

    def charge(self, completion_tokens: int, path_id: int = 0, *, reserve: bool = False) -> None:
        if reserve:
            self.reserve_used += completion_tokens
        else:
            self.used_completion_tokens += completion_tokens
            self.path_used[path_id] += completion_tokens

    def decisions_left(self, path_id: int) -> int:
        return max(0, self.max_decisions_per_path - self.decisions[path_id])

    def is_enabled(self, action: Action) -> bool:
        return action is Action.ANSWER or action.value in self.enabled_actions

    def to_dict(self) -> dict[str, Any]:
        return {"max_completion_tokens": self.max_completion_tokens, "max_path_tokens": self.max_path_tokens,
                "used_completion_tokens": self.used_completion_tokens, "reserve_used": self.reserve_used,
                "path_used": dict(self.path_used), "forks_used": self.forks_used,
                "decisions": dict(self.decisions), "enabled_actions": list(self.enabled_actions),
                "answer_min_steps": self.answer_min_steps,
                "max_backtracks_per_path": self.max_backtracks_per_path, "backtracks": dict(self.backtracks)}


def eligible_actions(state: ReasoningState, path_id: int, budget: Budget) -> list[Action]:
    """Actions allowed now, in canonical order. ANSWER is always allowed."""
    path = state.path(path_id)
    steps = path.steps
    if path.finished or budget.path_exhausted(path_id):
        return [Action.ANSWER]
    reasoning = [s for s in steps if s.origin == Action.CONTINUE.value]
    own_start = path.parent[1] if path.parent else 0              # a branch never rolls into its shared prefix
    own_reasoning = [s for s in steps[own_start:] if s.origin == Action.CONTINUE.value]
    ok = {Action.ANSWER}
    if len(steps) < budget.max_steps_per_path:
        ok.add(Action.CONTINUE)
    if steps and steps[-1].origin == Action.CONTINUE.value:   # something new to check since last VERIFY
        ok.add(Action.VERIFY)
    if len(own_reasoning) >= 2 and budget.backtracks[path_id] < budget.max_backtracks_per_path:
        ok.add(Action.BACKTRACK)                                # rollback keeps >= 1 own reasoning step (no restart)
    if steps and budget.forks_used < budget.fork_budget and len(state.paths) < budget.max_paths:
        ok.add(Action.BRANCH)
    if len(reasoning) < budget.answer_min_steps and Action.CONTINUE in ok:
        ok.discard(Action.ANSWER)                               # A2: no voluntary ANSWER before min progress
    return [a for a in ALL_ACTIONS if a in ok and budget.is_enabled(a)]
