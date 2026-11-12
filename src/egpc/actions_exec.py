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


# Jev step checker (selected by scripts/probe_jev_verifier.py; shared so probe and action cannot drift)
JEV_VERIFY_INSTRUCTIONS = ("Is the reasoning and arithmetic in step_to_check correct, given the problem and the "
                           "earlier steps? Judge only that step.")
JEV_VERIFY_CRITERIA = {"true": "The step is correct", "false": "The step contains an error"}


def jev_verify_state(question: str, step_texts: list[str], target: int | None = None) -> dict[str, str]:
    """Jev input for checking the last of `step_texts` (labelled [Step i])."""
    target = len(step_texts) - 1 if target is None else target
    return {"problem": question,
            "solution_so_far": "".join(f"[Step {i}] {t}" for i, t in enumerate(step_texts)).strip(),
            "step_to_check": f"[Step {target}] {step_texts[-1].strip()}"}


def verify_notes(name: str = "actions/verify_note.txt") -> dict[str, str]:
    notes = {}
    for line in load_prompt(name).splitlines():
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
    mode = cfg.get("verify_mode", "v0")                 # v0 | recompute | recompute_thinking | jev
    if mode == "jev":
        return await _verify_with_jev(state, path_id, reasoning, target, cfg)
    template = "actions/verify.txt" if mode == "v0" else "actions/verify_recompute.txt"
    thinking = mode == "recompute_thinking"
    default_max = {"v0": 256, "recompute": 512, "recompute_thinking": 1536}[mode]
    prompt = fill(load_prompt(template), problem=state.question, steps=shown, target=target)
    call_seed = _aux_seed(seed, state, path_id, "VERIFY")
    max_tokens = min(int(cfg.get("verify_max_tokens", default_max)), max(1, budget.remaining_for(path_id)))
    sampling = {} if thinking else {"temperature": float(cfg.get("aux_temperature", 0.0))}
    gen = await client.chat([{"role": "user", "content": prompt}], seed=call_seed, enable_thinking=thinking,
                            max_tokens=max_tokens, **sampling)
    log_call(state, path_id=path_id, step=len(path.steps), call=0, kind=Action.VERIFY.value, seed=call_seed,
             prompt=prompt, gen=gen)
    budget.charge(gen.completion_tokens, path_id)
    verdict, reason, ok = parse_verdict(gen.content)
    note = fill(verify_notes()[verdict], target=target, reason=reason or "unclear.")
    text = _sep(path.prefix()) + note + "\n\n"
    meta = {"target": target, "verdict": verdict, "reason": reason, "parse_ok": ok, "mode": mode,
            "verifier_output": gen.content, "verifier_tokens": gen.completion_tokens}
    path.steps.append(Step(idx=len(path.steps), text=text, origin=Action.VERIFY.value, end="note", meta=meta))
    return meta


async def _verify_with_jev(state: ReasoningState, path_id: int, reasoning: list[Step], target: int,
                           cfg: dict[str, Any]) -> dict[str, Any]:
    """Jev `noul` check of the target step. Costs no reasoner tokens; flagged when p_correct <= threshold."""
    jev = cfg.get("_jev_client")
    if jev is None:
        from egpc.controller.jev_controller import get_jev_client   # lazy: offline tests inject a fake
        jev = get_jev_client(cfg.get("jev_config", "configs/jev.yaml"))
    path = state.path(path_id)
    texts = [s.text for s in reasoning]
    # Jev sees reasoning steps labelled 0..n-1 (same as the probe); `target` (path index) is only for the note.
    r = await jev.noul(jev_verify_state(state.question, texts), JEV_VERIFY_INSTRUCTIONS,
                       criteria=JEV_VERIFY_CRITERIA, question_name="step_correct")
    threshold = float(cfg.get("verify_jev_threshold", 0.15))
    if r.ok:
        verdict = "INCORRECT" if r.p_true <= threshold else "CORRECT"
    else:
        verdict = "UNCERTAIN"
    state.jev_verify_log.append({"path": path_id, "step": len(path.steps), "target": target,
                                 "p_correct": r.p_true, "threshold": threshold, "verdict": verdict,
                                 "model": r.model, "input_tokens": r.input_tokens, "cost_usd": r.cost_usd,
                                 "latency_s": round(r.latency_s, 4), "retries": r.retries, "error": r.error})
    note = fill(verify_notes("actions/verify_note_jev.txt")[verdict], target=target)
    meta = {"target": target, "verdict": verdict, "reason": "", "parse_ok": r.ok, "mode": "jev",
            "p_correct": r.p_true, "verifier_output": "", "verifier_tokens": 0}
    path.steps.append(Step(idx=len(path.steps), text=_sep(path.prefix()) + note + "\n\n",
                           origin=Action.VERIFY.value, end="note", meta=meta))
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
    soft_meta = None
    if cfg.get("answer_mode", "forced") == "soft" and not forced:
        soft_max = min(int(cfg.get("answer_soft_max_tokens", 256)), budget.remaining_for(path_id))
        if soft_max >= 32:                                     # A1: bounded wrap-up before the stem
            soft = _sep(text) + load_prompt("actions/answer_soft.txt").strip() + "\n\n"
            sprompt = state.prompt_for(path_id) + soft
            sseed = _aux_seed(seed, state, path_id, "ANSWER")
            sgen = await client.complete(sprompt, max_tokens=soft_max, stop=None, seed=sseed)
            log_call(state, path_id=path_id, step=len(path.steps), call=0, kind=Action.ANSWER.value, seed=sseed,
                     prompt=sprompt, gen=sgen, soft=True)
            budget.charge(sgen.completion_tokens, path_id)
            boxed = _last_boxed(sgen.content)
            soft_meta = {"soft": True, "boxed": boxed is not None, "tokens": sgen.completion_tokens}
            path.steps.append(Step(idx=len(path.steps), text=soft + sgen.content, origin=Action.ANSWER.value,
                                   end="soft_answer", n_calls=1, completion_tokens=sgen.completion_tokens,
                                   prompt_tokens=sgen.prompt_tokens, cached_tokens=sgen.cached_tokens,
                                   meta=soft_meta))
            if boxed is not None and boxed.strip():
                path.finished, path.finish_reason = True, "answer"
                return {"forced": False, "reason": reason, "closed": True, "reserve": False, "soft": True,
                        "raw": sgen.content[-80:]}
            text = path.prefix()
    stem = cfg.get("answer_stem") or load_prompt("actions/answer.txt").strip()   # task-format aware
    injected = _sep(text) + stem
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
    meta = {"forced": forced, "reason": reason, "closed": closed, "reserve": use_reserve, "raw": gen.content,
            "soft": soft_meta is not None}
    path.steps.append(Step(idx=len(path.steps), text=injected + inner + "}$", origin=Action.ANSWER.value,
                           end="answer", n_calls=1, completion_tokens=gen.completion_tokens,
                           prompt_tokens=gen.prompt_tokens, cached_tokens=gen.cached_tokens, meta=meta))
    path.finished = True
    path.finish_reason = (f"{reason or 'budget'}_forced") if forced else "answer"
    return meta
