"""Shared helpers for logging executor calls on a ReasoningState."""

from __future__ import annotations

import hashlib
from typing import Any

from egpc.state import ReasoningState


class ExecutorError(RuntimeError):
    pass


def prompt_sha1(prompt: str) -> str:
    return hashlib.sha1(prompt.encode()).hexdigest()


def log_call(state: ReasoningState, *, path_id: int, step: int, call: int, kind: str, seed: int | None,
             prompt: str, gen: Any, **extra: Any) -> dict[str, Any]:
    """Append one executor call to state.call_log (every token is accounted for here)."""
    entry = {
        "path": path_id, "step": step, "call": call, "kind": kind, "seed": seed,
        "prompt_sha1": prompt_sha1(prompt), "prompt_chars": len(prompt),
        "prompt_tokens": gen.prompt_tokens, "cached_tokens": gen.cached_tokens,
        "completion_tokens": gen.completion_tokens, "finish_reason": gen.finish_reason,
        "stop_reason": gen.stop_reason, "latency_s": round(gen.latency_s, 4), "error": gen.error, **extra,
    }
    state.call_log.append(entry)
    if gen.error:
        raise ExecutorError(gen.error)
    return entry
