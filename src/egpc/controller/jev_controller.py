"""Jev as the step-boundary controller (B2 = no memory; B3/M add retrieved experiences to the view).

At each decision: if only one action is eligible, return it without calling Jev. Otherwise send the
compact controller view and ONLY the eligible actions (canonical order) as a single `choice` question.
If Jev fails (error after retries or out-of-set choice) the predeclared fallback is CONTINUE. Every
decision is logged to state.controller_log. Jev probabilities are recorded, never treated as calibrated.

Memory (`controller.memory`: none | question | state | random; src/egpc/memory/retrieval.py): before each Jev
call, k training-only memories from the run's domain (`controller.domain`, set by the runner from the dataset
kind) are retrieved for the current state and put in the view's `retrieved_experiences`; the neighbour ids,
scores, rendered size and retrieval latency are logged with the decision. Forced steps retrieve nothing.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

from egpc.actions import BRANCH_GATE_CRITERIA, BRANCH_GATE_INSTRUCTIONS, Action, criteria_for
from egpc.budget import Budget
from egpc.controller.jev_client import JevClient
from egpc.state import ReasoningState
from egpc.utils.config import ROOT, load_env_file

_CLIENTS: dict[tuple, JevClient] = {}
_SEMAPHORES: dict[tuple, asyncio.Semaphore] = {}
_RETRIEVERS: dict[tuple, Any] = {}
_RETRIEVER_LOCK = threading.Lock()
MEMORY_MODES = ("question", "state", "random")


def _load_jev_cfg(path: str) -> dict[str, Any]:
    import yaml

    return yaml.safe_load((ROOT / path).read_text())


def get_jev_client(jev_config: str) -> JevClient:
    """One shared JevClient per (config, event loop) so concurrent problems reuse one connection pool."""
    key = (jev_config, id(asyncio.get_running_loop()))
    if key not in _CLIENTS:
        load_env_file()
        _CLIENTS[key] = JevClient(_load_jev_cfg(jev_config))
    return _CLIENTS[key]


def _semaphore(jev_config: str, limit: int) -> asyncio.Semaphore:
    key = (jev_config, id(asyncio.get_running_loop()))
    if key not in _SEMAPHORES:
        _SEMAPHORES[key] = asyncio.Semaphore(limit)
    return _SEMAPHORES[key]


def memory_mode(ctrl_cfg: dict[str, Any] | None) -> str | None:
    mode = (ctrl_cfg or {}).get("memory") or "none"
    if mode == "none":
        return None
    if mode not in MEMORY_MODES:
        raise ValueError(f"controller.memory must be none or one of {MEMORY_MODES}, got {mode!r}")
    return mode


def get_retriever(mode: str, retrieval_config: str):
    """One retriever (index + encoder loaded once) per (mode, config) for the whole process."""
    with _RETRIEVER_LOCK:
        key = (mode, retrieval_config)
        if key not in _RETRIEVERS:
            from egpc.memory.retrieval import load_retrieval_cfg, make_retriever

            _RETRIEVERS[key] = make_retriever(mode, load_retrieval_cfg(retrieval_config))
        return _RETRIEVERS[key]


def _retrieve(retriever, query: dict[str, str], domain: str, problem_id: str):
    with _RETRIEVER_LOCK:          # the encoder and the query cache are not thread-safe
        return retriever.retrieve(query, domain, exclude_problem_ids={problem_id})


GATE_MODES = {"memory": "branch", "random": "branch_random", "none": None}   # branch_gate.mode -> retriever mode


def gate_cfg(ctrl_cfg: dict[str, Any] | None) -> dict[str, Any] | None:
    """`controller.branch_gate` (method G): None when absent; validates the mode."""
    g = (ctrl_cfg or {}).get("branch_gate")
    if not g:
        return None
    if g.get("mode") not in GATE_MODES:
        raise ValueError(f"controller.branch_gate.mode must be one of {sorted(GATE_MODES)}, got {g.get('mode')!r}")
    return g


def make_jev_policy(ctrl_cfg: dict[str, Any] | None = None, *, jev: Any = None, retriever: Any = None):
    """Build a Policy. `jev` (anything with an async `choose(state, criteria)`) overrides the shared client;
    `retriever` (anything with `retrieve(query, domain, exclude_problem_ids)`) overrides the shared retriever.

    Branch gate (`controller.branch_gate`, method G): when BRANCH is eligible, Jev first answers a separate
    binary `branch_now` question (BRANCH / NO_BRANCH) whose view carries branch evidence only (paired
    CONTINUE-vs-BRANCH outcomes from similar training states; mode `none` shows none, `random` shows random
    paired states). BRANCH -> branch. NO_BRANCH or a gate error (predeclared fallback NO_BRANCH) -> the
    unchanged B2 question over the other eligible actions, with no memory. Gate calls go to
    state.branch_gate_log; a decision settled by the gate is logged in controller_log with called=False."""
    cfg = ctrl_cfg or {}
    jev_config = cfg.get("jev_config", "configs/jev.yaml")
    recent_chars = int(cfg.get("recent_chars", 1500))
    limit = int(cfg.get("max_concurrency", 8))
    mode = memory_mode(cfg)
    gate = gate_cfg(cfg)
    if mode and gate:
        raise ValueError("controller.memory and controller.branch_gate are mutually exclusive")
    gate_retrieval = GATE_MODES[gate["mode"]] if gate else None
    domain = cfg.get("domain")
    if (mode or gate_retrieval) and not domain:
        raise ValueError("retrieval is configured but controller.domain is not (the runner sets it from the dataset)")
    retrieval_config = (gate or {}).get("retrieval_config") or cfg.get("retrieval_config", "configs/retrieval.yaml")

    async def _memories(r_mode: str, state: ReasoningState, path_id: int, budget: Budget):
        from egpc.memory.trajectory_builder import query_from_state

        r = retriever or await asyncio.to_thread(get_retriever, r_mode, retrieval_config)
        query = query_from_state(state, path_id, budget.remaining_for(path_id),
                                 budget.max_path_tokens or budget.max_completion_tokens)
        t0 = time.perf_counter()
        hits = await asyncio.to_thread(_retrieve, r, query, domain, state.problem_id)
        texts = [h.text for h in hits]
        if hits and r_mode in ("branch", "branch_random") and hasattr(r, "branch_aggregate"):
            texts.append(r.branch_aggregate(hits))
        return texts, {"mode": r_mode, "domain": domain, "hits": [h.to_log() for h in hits],
                       "chars": sum(len(m) for m in texts), "latency_s": round(time.perf_counter() - t0, 4)}

    async def _ask(client, view, criteria, **kw):
        async with _semaphore(jev_config, limit):
            return await client.choose(view, criteria, **kw)

    async def _branch_gate(client, state: ReasoningState, path_id: int, budget: Budget) -> bool:
        memories, mem_log = None, None
        if gate_retrieval:
            memories, mem_log = await _memories(gate_retrieval, state, path_id, budget)
        view = state.controller_view(path_id, budget.remaining_for(path_id), recent_chars=recent_chars,
                                     memories=memories)
        dec = await _ask(client, view, BRANCH_GATE_CRITERIA, question_name="branch_now",
                         instructions=BRANCH_GATE_INSTRUCTIONS)
        branch = dec.ok and dec.choice == "BRANCH"
        state.branch_gate_log.append({
            "path": path_id, "step": len(state.path(path_id).steps), "mode": gate["mode"], "choice": dec.choice,
            "branch": branch, "confidence": dec.confidence, "probabilities": dec.probabilities, "model": dec.model,
            "input_tokens": dec.input_tokens, "cost_usd": dec.cost_usd, "latency_s": round(dec.latency_s, 4),
            "retries": dec.retries, "error": dec.error, "fallback": None if dec.ok else "NO_BRANCH",
            "remaining_budget": view["remaining_budget_tokens"], **({"memory": mem_log} if mem_log else {})})
        return branch

    async def policy(state: ReasoningState, path_id: int, budget: Budget, eligible: list[Action]) -> Action:
        entry: dict[str, Any] = {"path": path_id, "step": len(state.path(path_id).steps),
                                 "eligible": [a.value for a in eligible]}
        if len(eligible) == 1:
            state.controller_log.append({**entry, "called": False, "choice": eligible[0].value})
            return eligible[0]
        client = jev or get_jev_client(jev_config)
        if gate and Action.BRANCH in eligible:
            if await _branch_gate(client, state, path_id, budget):
                state.controller_log.append({**entry, "called": False, "choice": Action.BRANCH.value,
                                             "branch_gate": "BRANCH"})
                return Action.BRANCH
            entry["branch_gate"] = "NO_BRANCH"
            eligible = [a for a in eligible if a is not Action.BRANCH]
            if len(eligible) == 1:
                state.controller_log.append({**entry, "called": False, "choice": eligible[0].value})
                return eligible[0]
        memories = None
        if mode:
            memories, entry["memory"] = await _memories(mode, state, path_id, budget)
        view = state.controller_view(path_id, budget.remaining_for(path_id), recent_chars=recent_chars,
                                     memories=memories)
        dec = await _ask(client, view, criteria_for(eligible))
        entry.update({"called": True, "choice": dec.choice, "confidence": dec.confidence,
                      "probabilities": dec.probabilities, "model": dec.model,
                      "input_tokens": dec.input_tokens, "cost_usd": dec.cost_usd,
                      "latency_s": round(dec.latency_s, 4), "retries": dec.retries, "error": dec.error,
                      "remaining_budget": view["remaining_budget_tokens"]})
        if gate:
            entry["eligible_main"] = [a.value for a in eligible]
        if not dec.ok:
            entry["fallback"] = Action.CONTINUE.value
            state.controller_log.append(entry)
            return Action.CONTINUE
        state.controller_log.append(entry)
        return Action(dec.choice)

    return policy
