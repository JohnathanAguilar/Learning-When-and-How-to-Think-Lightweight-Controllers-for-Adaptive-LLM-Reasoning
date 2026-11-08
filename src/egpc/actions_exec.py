"""Execution of the non-CONTINUE actions (plan §2.2): VERIFY, BRANCH, ANSWER.

Every model call is logged on the state (kind = action) and charged to the shared budget.
Text injected into the trace is written in the reasoner's own voice, stored in a Step, and never
rewrites earlier steps.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from egpc.actions import Action
from egpc.budget import Budget
from egpc.executor.calls import log_call
from egpc.selection.answer_extraction import _last_boxed
from egpc.state import ReasoningState, Step
from egpc.utils.config import ROOT
from egpc.utils.seeding import example_seed

_VERDICT = re.compile(r"VERDICT\s*:\s*\**\s*(CORRECT|INCORRECT|UNCERTAIN)", re.I)
_REASON = re.compile(r"REASON\s*:\s*(.+)", re.I)
_CHOICE = re.compile(r"CHOICE\s*:\s*\**\s*\(?([AB])\b", re.I)


@lru_cache(maxsize=None)
def load_prompt(rel: str) -> str:
    return (ROOT / "prompts" / rel).read_text()


def fill(template: str, **values: str) -> str:
    for k, v in values.items():
        template = template.replace(f"<<{k.upper()}>>", str(v))
    return template


def verify_notes() -> dict[str, str]:
    notes = {}
    for line in load_prompt("actions/verify_note.txt").splitlines():
        if "=" in line:
            key, val = line.split("=", 1)
            notes[key.strip()] = val.strip()
    return notes


# ------------------------------------------------------------------ parsers

def parse_verdict(text: str) -> tuple[str, str, bool]:
    """-> (verdict, reason, parse_ok). Unparseable output is UNCERTAIN (and flagged)."""
    verdicts = _VERDICT.findall(text or "")
    reasons = _REASON.findall(text or "")
    reason = (reasons[-1] if reasons else "").strip().replace("\n", " ")[:200]
    if not verdicts:
        return "UNCERTAIN", reason, False
    return verdicts[-1].upper(), reason, True


def parse_choice(text: str) -> str | None:
    found = _CHOICE.findall(text or "")
    return found[-1].upper() if found else None


def close_boxed(generated: str) -> tuple[str, bool]:
    """Content of a \\boxed{ that was opened in the prompt: cut where braces balance. -> (inner, closed)."""
    depth = 1
    for i, ch in enumerate(generated):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return generated[:i].strip(), True
    return generated.strip().rstrip("$").strip(), False


def _sep(text: str) -> str:
    """Paragraph separator needed before injecting a new paragraph after `text`."""
    if not text or text.endswith("\n\n"):
        return ""
    return "\n" if text.endswith("\n") else "\n\n"


def _aux_seed(seed: int, state: ReasoningState, path_id: int, kind: str) -> int:
    n = sum(1 for c in state.call_log if c["path"] == path_id and c["kind"] == kind)
    return example_seed(seed, f"{state.problem_id}/{path_id}/{kind}/{n}")


# ------------------------------------------------------------------ actions

async def verify_step(client: Any, state: ReasoningState, path_id: int, budget: Budget, seed: int,
                      cfg: dict[str, Any]) -> dict[str, Any]:
    """Independent check of the most recent reasoning step; appends a visible one-line note."""
    path = state.path(path_id)
    reasoning = [s for s in path.steps if s.origin == Action.CONTINUE.value]
    target = reasoning[-1].idx
    shown = "".join(f"[Step {s.idx}] {s.text}" for s in reasoning).strip()
    prompt = fill(load_prompt("actions/verify.txt"), problem=state.question, steps=shown, target=target)
    call_seed = _aux_seed(seed, state, path_id, "VERIFY")
    max_tokens = min(int(cfg.get("verify_max_tokens", 256)), max(1, budget.remaining_for(path_id)))
    gen = await client.chat([{"role": "user", "content": prompt}], seed=call_seed, enable_thinking=False,
                            max_tokens=max_tokens, temperature=float(cfg.get("aux_temperature", 0.0)))
    log_call(state, path_id=path_id, step=len(path.steps), call=0, kind=Action.VERIFY.value, seed=call_seed,
             prompt=prompt, gen=gen)
    budget.charge(gen.completion_tokens, path_id)
    verdict, reason, ok = parse_verdict(gen.content)
    note = fill(verify_notes()[verdict], target=target, reason=reason or "unclear.")
    text = _sep(path.prefix()) + note + "\n\n"
    meta = {"target": target, "verdict": verdict, "reason": reason, "parse_ok": ok,
            "verifier_output": gen.content, "verifier_tokens": gen.completion_tokens}
    path.steps.append(Step(idx=len(path.steps), text=text, origin=Action.VERIFY.value, end="note", meta=meta))
    return meta


def branch_path(state: ReasoningState, path_id: int, budget: Budget, cfg: dict[str, Any]) -> int:
    """Fork an alternative continuation from the current checkpoint; returns the new path id."""
    k = len(state.path(path_id).steps)
    new = state.fork(path_id, k)
    budget.forks_used += 1
    if cfg.get("branch_mode", "resample") == "steer":
        steer = _sep(new.prefix()) + load_prompt("actions/branch.txt").strip() + "\n\n"
        new.steps.append(Step(idx=len(new.steps), text=steer, origin=Action.BRANCH.value, end="note",
                              meta={"mode": "steer"}))
    return new.path_id


async def answer_path(client: Any, state: ReasoningState, path_id: int, budget: Budget, seed: int,
                      cfg: dict[str, Any], *, forced: bool, reason: str = "") -> dict[str, Any]:
    """Finalize a path with one bounded call that completes `... the final answer is $\\boxed{`."""
    path = state.path(path_id)
    text = path.prefix()
    if path.finish_reason == "eos" and _last_boxed(text) is not None:
        return {"skipped": True}
    injected = _sep(text) + load_prompt("actions/answer.txt").strip()
    prompt = state.prompt_for(path_id) + injected
    want = int(cfg.get("answer_max_tokens", 48))
    use_reserve = forced or budget.remaining_for(path_id) < want
    max_tokens = min(want, budget.answer_reserve_tokens) if use_reserve else want
    call_seed = _aux_seed(seed, state, path_id, "ANSWER")
    gen = await client.complete(prompt, max_tokens=max(1, max_tokens), stop=["$", "\n"], seed=call_seed,
                                include_stop=False, temperature=float(cfg.get("aux_temperature", 0.0)))
    log_call(state, path_id=path_id, step=len(path.steps), call=0, kind=Action.ANSWER.value, seed=call_seed,
             prompt=prompt, gen=gen, forced=forced, reserve=use_reserve)
    budget.charge(gen.completion_tokens, path_id, reserve=use_reserve)
    inner, closed = close_boxed(gen.content)
    later = _last_boxed(gen.content)          # e.g. "2(a+b+c)} = 2 \\times 1 = \\boxed{2" -> take the last box
    if closed and later is not None and later.strip():
        inner = later.strip()
    meta = {"forced": forced, "reason": reason, "closed": closed, "reserve": use_reserve, "raw": gen.content}
    path.steps.append(Step(idx=len(path.steps), text=injected + inner + "}$", origin=Action.ANSWER.value,
                           end="answer", n_calls=1, completion_tokens=gen.completion_tokens,
                           prompt_tokens=gen.prompt_tokens, cached_tokens=gen.cached_tokens, meta=meta))
    path.finished = True
    path.finish_reason = (f"{reason or 'budget'}_forced") if forced else "answer"
    return meta
