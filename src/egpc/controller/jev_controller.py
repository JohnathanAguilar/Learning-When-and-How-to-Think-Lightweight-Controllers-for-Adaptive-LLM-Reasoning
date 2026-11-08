"""Jev as the step-boundary controller (B2 = no memory; B3/M add retrieved experiences to the view).

At each decision: if only one action is eligible, return it without calling Jev. Otherwise send the
compact controller view and ONLY the eligible actions (canonical order) as a single `choice` question.
If Jev fails (error after retries or out-of-set choice) the predeclared fallback is CONTINUE. Every
decision is logged to state.controller_log. Jev probabilities are recorded, never treated as calibrated.
"""

from __future__ import annotations

import asyncio
from typing import Any

from egpc.actions import Action, criteria_for
from egpc.budget import Budget
from egpc.controller.jev_client import JevClient
from egpc.state import ReasoningState
from egpc.utils.config import ROOT, load_env_file

_CLIENTS: dict[tuple, JevClient] = {}
_SEMAPHORES: dict[tuple, asyncio.Semaphore] = {}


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


def make_jev_policy(ctrl_cfg: dict[str, Any] | None = None, *, jev: Any = None):
    """Build a Policy. `jev` (anything with an async `choose(state, criteria)`) overrides the shared client."""
    cfg = ctrl_cfg or {}
    jev_config = cfg.get("jev_config", "configs/jev.yaml")
    recent_chars = int(cfg.get("recent_chars", 1500))
    limit = int(cfg.get("max_concurrency", 8))

    async def policy(state: ReasoningState, path_id: int, budget: Budget, eligible: list[Action]) -> Action:
        entry: dict[str, Any] = {"path": path_id, "step": len(state.path(path_id).steps),
                                 "eligible": [a.value for a in eligible]}
        if len(eligible) == 1:
            state.controller_log.append({**entry, "called": False, "choice": eligible[0].value})
            return eligible[0]
        client = jev or get_jev_client(jev_config)
        view = state.controller_view(path_id, budget.remaining_for(path_id), recent_chars=recent_chars)
        criteria = criteria_for(eligible)
        async with _semaphore(jev_config, limit):
            dec = await client.choose(view, criteria)
        entry.update({"called": True, "choice": dec.choice, "confidence": dec.confidence,
                      "probabilities": dec.probabilities, "model": dec.model,
                      "input_tokens": dec.input_tokens, "cost_usd": dec.cost_usd,
                      "latency_s": round(dec.latency_s, 4), "retries": dec.retries, "error": dec.error,
                      "remaining_budget": view["remaining_budget_tokens"]})
        if not dec.ok:
            entry["fallback"] = Action.CONTINUE.value
            state.controller_log.append(entry)
            return Action.CONTINUE
        state.controller_log.append(entry)
        return Action(dec.choice)

    return policy
