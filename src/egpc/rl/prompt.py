"""Controller prompt: the same compact state Jev saw (state.controller_view) plus explicit status lines.

Actions keep a FIXED number across every decision (CONTINUE=1 ... ANSWER=5); only eligible ones are listed, and
the policy scores the single digit token after "Action: " under a mask, so the controller never generates
free text and can never pick an ineligible action. The optional checkpoint head appends
"<digit>\\nCheckpoint:" and scores the letter tokens " A".." H" over the listed candidate checkpoints.
"""

from __future__ import annotations

from typing import Any

from egpc.actions import ACTION_CRITERIA, ALL_ACTIONS, Action
from egpc.budget import Budget
from egpc.state import ReasoningState

ACTION_LABELS: dict[Action, str] = {a: str(i + 1) for i, a in enumerate(ALL_ACTIONS)}   # "1".."5"
CKPT_LABELS = tuple("ABCDEFGH")
MAX_CKPT_CANDIDATES = len(CKPT_LABELS)
CHECKPOINT_ACTIONS = (Action.BACKTRACK, Action.BRANCH)

SYSTEM = (
    "You supervise a reasoning model that solves a problem in short steps. At each step boundary you choose "
    "one intervention. CONTINUE lets it keep going. VERIFY makes it check its latest step. BACKTRACK deletes "
    "the latest step(s) and regenerates from an earlier checkpoint (use it when a recent step looks wrong). "
    "BRANCH starts a second, independent solution path from a checkpoint (use it when the approach is "
    "uncertain); both paths are kept and an answer selector picks between them. ANSWER stops and finalizes. "
    "Every generated token costs compute: intervene only when it is likely to change the final answer."
)


def verify_lines(state: ReasoningState, path_id: int) -> list[str]:
    out = []
    for s in state.path(path_id).steps:
        if s.origin == Action.VERIFY.value and s.meta.get("verdict"):
            out.append(f"step {s.meta.get('target')}: {s.meta['verdict']}")
    return out[-3:]


def render_user(state: ReasoningState, path_id: int, budget: Budget, eligible: list[Action], *,
                recent_chars: int = 1500) -> str:
    view = state.controller_view(path_id, budget.remaining_for(path_id), recent_chars=recent_chars)
    path = state.path(path_id)
    prev = view["previous_actions"]
    lines = [
        f"PROBLEM:\n{view['problem'].strip()}",
        "",
        f"REASONING SO FAR (path {path_id}, last {recent_chars} characters, steps labelled [Step i]):",
        view["recent_trace"].strip() or "(empty)",
        "",
        "STATUS:",
        f"- steps on this path: {len(path.steps)}; checkpoints: 0..{len(path.steps)}",
        f"- previous actions on this path: {', '.join(prev[-12:]) if prev else 'none'}",
        f"- active paths: {len(state.paths)}; branches left: {max(0, budget.fork_budget - budget.forks_used)}",
        f"- backtracks left on this path: {max(0, budget.max_backtracks_per_path - budget.backtracks[path_id])}",
        f"- controller decisions left on this path: {budget.decisions_left(path_id)}",
        f"- remaining token budget: {view['remaining_budget_tokens']}",
    ]
    v = verify_lines(state, path_id)
    if v:
        lines.append(f"- verification results: {'; '.join(v)}")
    lines += ["", "AVAILABLE ACTIONS:"]
    lines += [f"{ACTION_LABELS[a]}. {a.value}: {ACTION_CRITERIA[a]}" for a in ALL_ACTIONS if a in eligible]
    lines += ["", "Reply with the number of the best action."]
    return "\n".join(lines)


def ckpt_suffix(action: Action, path, candidates: list[int]) -> str:
    """Text appended after the chosen action digit for the checkpoint head."""
    what = ("roll back to (steps from this checkpoint on are deleted)" if action is Action.BACKTRACK
            else "start the new path from (it keeps the steps before this checkpoint)")
    rows = []
    for lab, k in zip(CKPT_LABELS, candidates):
        last = path.steps[k - 1].text.strip().replace("\n", " ")[-80:] if k > 0 else ""
        rows.append(f"{lab} = checkpoint {k} (keep steps 0..{k - 1}; last kept: \"{last}\")")
    return f"\nCheckpoint to {what}:\n" + "\n".join(rows) + "\nCheckpoint:"


def render_prompt(tokenizer: Any, state: ReasoningState, path_id: int, budget: Budget, eligible: list[Action],
                  *, recent_chars: int = 1500) -> str:
    """Full chat prompt ending at 'Action: ' (Qwen3 chat template, thinking disabled)."""
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": render_user(state, path_id, budget, eligible, recent_chars=recent_chars)}]
    head = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return head + "Action: "


def action_mask(eligible: list[Action]) -> list[bool]:
    return [a in eligible for a in ALL_ACTIONS]


def ckpt_candidates(state: ReasoningState, path_id: int, action: Action) -> list[int]:
    """Latest MAX_CKPT_CANDIDATES checkpoints the action may use (same clamps as actions_exec)."""
    from egpc.actions_exec import backtrack_candidates, branch_candidates

    path = state.path(path_id)
    cands = backtrack_candidates(path) if action is Action.BACKTRACK else branch_candidates(path)
    return cands[-MAX_CKPT_CANDIDATES:]
