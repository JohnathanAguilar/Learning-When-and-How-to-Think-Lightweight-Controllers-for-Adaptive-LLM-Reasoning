"""Async client for the frozen executor (vLLM OpenAI-compatible server)."""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from typing import Any

from openai import AsyncOpenAI


@dataclass
class Generation:
    content: str
    reasoning: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExecutorClient:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.model = cfg["model"]
        self.client = AsyncOpenAI(
            base_url=os.environ.get("EXECUTOR_BASE_URL", cfg["base_url"]),
            api_key=os.environ.get("EXECUTOR_API_KEY", cfg.get("api_key", "EMPTY")),
            timeout=cfg.get("request_timeout_s", 1800),
            max_retries=2,
        )

    async def chat(self, messages: list[dict[str, str]], *, seed: int | None = None,
                   enable_thinking: bool | None = None, max_tokens: int | None = None,
                   **sampling_overrides: Any) -> Generation:
        sampling = {**self.cfg.get("sampling", {}), **sampling_overrides}
        thinking = self.cfg.get("enable_thinking", False) if enable_thinking is None else enable_thinking
        extra_body = {"chat_template_kwargs": {"enable_thinking": thinking}}
        for key in ("top_k", "min_p", "repetition_penalty"):
            if key in sampling:
                extra_body[key] = sampling.pop(key)
        start = time.perf_counter()
        try:
            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens or self.cfg.get("max_tokens", 2048),
                seed=seed,
                extra_body=extra_body,
                **sampling,
            )
        except Exception as exc:  # logged, never silently replaced
            return Generation("", "", None, 0, 0, time.perf_counter() - start, error=repr(exc))
        latency = time.perf_counter() - start
        choice = resp.choices[0]
        msg = choice.message
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
        usage = resp.usage
        return Generation(
            content=msg.content or "",
            reasoning=reasoning,
            finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_s=latency,
        )

    async def server_info(self) -> dict[str, Any]:
        models = await self.client.models.list()
        return {"models": [m.id for m in models.data]}
