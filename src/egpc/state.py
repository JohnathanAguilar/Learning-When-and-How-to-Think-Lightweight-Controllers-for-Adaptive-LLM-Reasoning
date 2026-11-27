"""Reasoning state: paths of steps, checkpoints, rollback/fork, and full call/action logs.

Checkpoint k of a path = the prefix made of its first k steps (k = 0 is the empty prefix).
Every executor call is logged in `call_log`; cost totals come from that log, never from the
(possibly truncated or forked) step lists, so rolled-back or shared work is counted exactly once.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Step:
    idx: int
    text: str
    origin: str = "CONTINUE"          # action that produced it
    end: str = "boundary"             # boundary | eos | forced | budget
    n_paragraphs: int = 0
    n_calls: int = 0
    completion_tokens: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReasoningPath:
    path_id: int
    steps: list[Step] = field(default_factory=list)
    parent: tuple[int, int] | None = None   # (parent path_id, checkpoint it was forked at)
    finished: bool = False
    finish_reason: str | None = None          # eos | budget | max_steps | answer

    def prefix(self, upto: int | None = None) -> str:
        return "".join(s.text for s in self.steps[:upto])

    def checkpoint_ids(self) -> list[int]:
        return list(range(len(self.steps) + 1))

    def truncate_to(self, k: int) -> list[Step]:
        """Roll back to checkpoint k; returns the removed steps."""
        if not 0 <= k <= len(self.steps):
            raise ValueError(f"checkpoint {k} out of range 0..{len(self.steps)}")
        removed, self.steps = self.steps[k:], self.steps[:k]
        self.finished, self.finish_reason = False, None
        return removed

    def fork(self, k: int, new_id: int) -> "ReasoningPath":
        """New path sharing this path's first k steps (an alternative continuation from checkpoint k)."""
        if not 0 <= k <= len(self.steps):
            raise ValueError(f"checkpoint {k} out of range 0..{len(self.steps)}")
        return ReasoningPath(path_id=new_id, steps=copy.deepcopy(self.steps[:k]), parent=(self.path_id, k))


@dataclass
class ReasoningState:
    problem_id: str
    question: str
    header: str                                # fully rendered chat header ending at the assistant turn
    paths: list[ReasoningPath] = field(default_factory=lambda: [ReasoningPath(0)])
    action_log: list[dict[str, Any]] = field(default_factory=list)
    call_log: list[dict[str, Any]] = field(default_factory=list)
    discarded: list[dict[str, Any]] = field(default_factory=list)
    controller_log: list[dict[str, Any]] = field(default_factory=list)   # one entry per controller decision
    jev_verify_log: list[dict[str, Any]] = field(default_factory=list)   # one entry per Jev VERIFY check
    backtrack_log: list[dict[str, Any]] = field(default_factory=list)    # one entry per BACKTRACK locator call
    branch_gate_log: list[dict[str, Any]] = field(default_factory=list)  # one entry per branch-gate Jev call (G)

    def path(self, path_id: int) -> ReasoningPath:
        for p in self.paths:
            if p.path_id == path_id:
                return p
        raise KeyError(path_id)

    def prompt_for(self, path_id: int, upto: int | None = None) -> str:
        return self.header + self.path(path_id).prefix(upto)

    def rollback(self, path_id: int, k: int, reason: str = "", **info: Any) -> list[Step]:
        removed = self.path(path_id).truncate_to(k)
        self.discarded.append({"path": path_id, "to_checkpoint": k, "reason": reason, **info,
                               "discarded_tokens": sum(s.completion_tokens for s in removed),
                               "steps": [asdict(s) for s in removed]})
        return removed

    def fork(self, path_id: int, k: int) -> ReasoningPath:
        new = self.path(path_id).fork(k, new_id=max(p.path_id for p in self.paths) + 1)
        self.paths.append(new)
        return new

    def log_action(self, path_id: int, action: str, **info: Any) -> None:
        self.action_log.append({"path": path_id, "at_step": len(self.path(path_id).steps),
                                "action": action, **info})

    def previous_actions(self, path_id: int) -> list[str]:
        return [a["action"] for a in self.action_log if a["path"] == path_id]

    def controller_view(self, path_id: int, remaining_budget_tokens: int, *, recent_chars: int = 1500,
                        memories: list[str] | None = None) -> dict[str, Any]:
        """Compact state for the controller (same shape as the Jev feasibility check)."""
        p = self.path(path_id)
        trace = "".join(f"[Step {s.idx}] {s.text}" for s in p.steps)
        return {
            "problem": self.question,
            "recent_trace": trace[-recent_chars:],
            "current_checkpoint_ids": p.checkpoint_ids(),
            "previous_actions": self.previous_actions(path_id),
            "remaining_budget_tokens": remaining_budget_tokens,
            "retrieved_experiences": memories or [],
        }

    def totals(self) -> dict[str, int]:
        prompt = sum(c["prompt_tokens"] for c in self.call_log)
        cached = sum(c["cached_tokens"] for c in self.call_log)
        jev = ([c for c in self.controller_log if c.get("called")] + self.jev_verify_log + self.backtrack_log
               + self.branch_gate_log)
        return {"n_calls": len(self.call_log),
                "completion_tokens": sum(c["completion_tokens"] for c in self.call_log),
                "prompt_tokens": prompt, "cached_prompt_tokens": cached,
                "uncached_prompt_tokens": prompt - cached,
                "jev_calls": len(jev),
                "jev_input_tokens": sum(c.get("input_tokens", 0) for c in jev),
                "jev_cost_usd": sum(c.get("cost_usd", 0.0) for c in jev),
                "jev_latency_s": round(sum(c.get("latency_s", 0.0) for c in jev), 4),
                "retrieval_calls": sum("memory" in c for c in self.controller_log + self.branch_gate_log),
                "retrieval_latency_s": round(sum(c["memory"]["latency_s"] for c in self.controller_log
                                                 + self.branch_gate_log if "memory" in c), 4),
                "branch_gate_calls": len(self.branch_gate_log),
                "branch_gate_branches": sum(bool(g.get("branch")) for g in self.branch_gate_log),
                "branch_gate_cost_usd": sum(g.get("cost_usd", 0.0) for g in self.branch_gate_log),
                "jev_verify_calls": len(self.jev_verify_log),
                "jev_verify_cost_usd": sum(c.get("cost_usd", 0.0) for c in self.jev_verify_log),
                "backtrack_jev_calls": len(self.backtrack_log),
                "backtrack_jev_cost_usd": sum(c.get("cost_usd", 0.0) for c in self.backtrack_log),
                # already inside completion_tokens (call_log); reported separately as discarded work
                "discarded_completion_tokens": sum(d.get("discarded_tokens", 0) for d in self.discarded)}

    # -------------------------------------------------------------- serialization
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ReasoningState":
        d = copy.deepcopy(d)
        paths = []
        for p in d.pop("paths"):
            steps = [Step(**s) for s in p.pop("steps")]
            parent = p.pop("parent", None)
            parent = tuple(parent) if parent is not None else None
            paths.append(ReasoningPath(steps=steps, parent=parent, **p))
        return cls(paths=paths, **d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "ReasoningState":
        return cls.from_dict(json.loads(s))
