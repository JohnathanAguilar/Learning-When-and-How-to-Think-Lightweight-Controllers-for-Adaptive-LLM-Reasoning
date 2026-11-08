"""Async client for Jev (TypeSafe System One API).

Jev only returns a typed choice; it never generates reasoning text. Every call returns a
JevDecision with the served model version, token usage, latency, retries and any error, so
failures are logged rather than silently replaced.
"""

from __future__ import annotations

import asyncio
import os
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable

import httpx

RETRYABLE_STATUS = {429, 529, 500, 502, 503, 504}


class JevConfigError(RuntimeError):
    pass


@dataclass
class JevDecision:
    choice: str | None
    confidence: float | None
    probabilities: dict[str, float] = field(default_factory=dict)
    model_requested: str = ""
    model: str | None = None          # version that actually answered (log this, not the alias)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0            # wall clock including retries/backoff
    retries: int = 0
    status: int | None = None
    error: str | None = None
    cost_usd: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None and self.choice is not None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JevClient:
    def __init__(self, cfg: dict[str, Any], *, api_key: str | None = None,
                 transport: httpx.AsyncBaseTransport | None = None,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep):
        self.cfg = cfg
        self.model = cfg["model"]
        key = api_key or os.environ.get(cfg.get("api_key_env", "JEV_API_KEY")) \
            or os.environ.get("TYPESAFE_API_KEY")
        if not key:
            raise JevConfigError("No Jev API key: set JEV_API_KEY in .env (or TYPESAFE_API_KEY)")
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        if cfg.get("long_context"):
            headers["TypeSafe-Danger-Zone-Long-Context"] = "true"
        self._http = httpx.AsyncClient(base_url=cfg.get("base_url", "https://api.typesafe.ai"),
                                       headers=headers, timeout=cfg.get("timeout_s", 30),
                                       transport=transport)
        self._sleep = sleep
        self.max_retries = int(cfg.get("max_retries", 4))
        self.backoff_base = float(cfg.get("backoff_base_s", 0.5))
        self.backoff_max = float(cfg.get("backoff_max_s", 8))
        self.price_per_mtok = float(cfg.get("price_per_mtok_input", 0.0))

    async def __aenter__(self) -> "JevClient":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def close(self) -> None:
        await self._http.aclose()

    async def list_models(self) -> dict[str, Any]:
        resp = await self._http.get("/v1/models")
        resp.raise_for_status()
        return resp.json()

    async def _post(self, payload: dict[str, Any]) -> tuple[int | None, Any, int, str | None]:
        """POST with retry on 429/529/5xx/network errors. Returns (status, body, retries, error)."""
        retries = 0
        while True:
            try:
                resp = await self._http.post("/v1/systemone", json=payload)
                status = resp.status_code
                try:
                    body = resp.json()
                except ValueError:
                    body = {"detail": resp.text[:500]}
                if status == 200:
                    return status, body, retries, None
                err = f"HTTP {status}: {_detail(body)}"
                if status not in RETRYABLE_STATUS:
                    return status, body, retries, err
            except httpx.HTTPError as exc:
                status, body, err = None, None, f"{type(exc).__name__}: {exc}"
            if retries >= self.max_retries:
                return status, body, retries, err
            delay = min(self.backoff_max, self.backoff_base * 2 ** retries) * (0.5 + random.random() / 2)
            await self._sleep(delay)
            retries += 1

    async def choose(self, state: Any, criteria: dict[str, str], *, instructions: str | None = None,
                     question_name: str | None = None, model: str | None = None) -> JevDecision:
        """Ask Jev one `choice` question over `criteria` (only the eligible actions)."""
        model = model or self.model
        qname = question_name or self.cfg.get("question_name", "next_action")
        payload = {
            "model": model,
            "state": state,
            "questions": {qname: {"type": "choice",
                                  "instructions": instructions or self.cfg["instructions"],
                                  "criteria": criteria}},
        }
        start = time.perf_counter()
        status, body, retries, err = await self._post(payload)
        latency = time.perf_counter() - start
        dec = JevDecision(choice=None, confidence=None, model_requested=model, latency_s=latency,
                          retries=retries, status=status, error=err)
        if err is not None:
            return dec
        usage = body.get("usage") or {}
        dec.model = body.get("model")
        dec.input_tokens = int(usage.get("input_tokens") or 0)
        dec.output_tokens = int(usage.get("output_tokens") or 0)
        dec.cost_usd = dec.input_tokens / 1e6 * self.price_per_mtok
        ans = (body.get("answers") or {}).get(qname)
        if not ans:
            dec.error = f"missing answer for question {qname!r}"
            return dec
        dec.choice = ans.get("choice")
        dec.confidence = ans.get("confidence")
        dec.probabilities = dict(ans.get("probabilities") or {})
        if dec.choice not in criteria:
            dec.error = f"choice {dec.choice!r} not among eligible {sorted(criteria)}"
        return dec


def _detail(body: Any) -> str:
    if isinstance(body, dict) and "detail" in body:
        return str(body["detail"])[:500]
    return str(body)[:500]
