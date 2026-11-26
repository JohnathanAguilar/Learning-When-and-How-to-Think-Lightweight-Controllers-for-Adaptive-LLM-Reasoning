"""Experience-memory transition record (research plan §3.2): one JSONL line per controller decision.

A record describes the state the controller saw (problem + the path's steps up to the decision), the
action taken there, and what happened downstream. Only training-pool problems are ever recorded.
`action_outcome_source` is "observed_single_rollout" (the on-policy run) or "paired_rollouts" once
counterfactual trials from the same saved prefix are merged in (scripts/run_branch_trials.py).
A successful final answer is NOT a label that the action was optimal (plan §3.2).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any

MEMORY_SCHEMA_VERSION = "mem-v1"


@dataclass
class MemoryRecord:
    # identity
    record_id: str                      # == state_id (one record per decision)
    state_id: str                       # <problem_id>/p<path>/d<decision ordinal on that path>/s<n steps>
    problem_id: str
    domain: str                         # math | gpqa | game24
    split: str = "train"
    # problem context
    problem_text: str = ""
    problem_meta: dict[str, Any] = field(default_factory=dict)     # level / subject / numbers ...
    # the state the controller saw
    path: int = 0
    decision_index: int = 0             # j-th controller decision on this path
    n_steps: int = 0                    # checkpoint id at the decision (= len(prefix_steps))
    prefix_steps: list[str] = field(default_factory=list)          # never includes steps after the decision
    recent_trace: str = ""              # exactly ReasoningState.controller_view()["recent_trace"]
    previous_actions: list[str] = field(default_factory=list)
    remaining_budget_tokens: int | None = None
    max_path_tokens: int | None = None
    eligible: list[str] = field(default_factory=list)
    after_backtrack: bool = False
    on_branch: bool = False             # decision made on a forked path
    # the decision
    action_taken: str = ""
    jev_fallback: bool = False          # Jev failed -> predeclared CONTINUE
    jev_probabilities: dict[str, float] = field(default_factory=dict)
    jev_confidence: float | None = None
    action_target_step: int | None = None     # BACKTRACK: rollback checkpoint
    action_detail: dict[str, Any] = field(default_factory=dict)
    # outcome (observed, single on-policy rollout)
    downstream_path_correct: bool | None = None
    downstream_final_answer_correct: bool = False
    path_pred: str | None = None
    final_pred: str | None = None
    path_finish_reason: str | None = None
    tokens_from_state: int = 0          # completion tokens generated after this decision on this path (+ its branch)
    action_outcome_source: str = "observed_single_rollout"
    counterfactual_trials: list[dict[str, Any]] = field(default_factory=list)
    # retrieval keys (fixed strings so every index embeds the same text)
    question_key_text: str = ""
    state_key_text: str = ""
    # provenance
    executor_model: str = ""
    jev_model: str | None = None
    actions_frozen_version: str | None = None
    method: str = ""
    source_run: str = ""
    seed: int | None = None
    schema_version: str = MEMORY_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MemoryRecord":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown memory fields {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_json(cls, s: str) -> "MemoryRecord":
        return cls.from_dict(json.loads(s))
