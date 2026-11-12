"""Offline tests for the Jev client (httpx.MockTransport; no network, no real key)."""

import asyncio
import json

import httpx
import pytest

from egpc.actions import Action, criteria_for
from egpc.controller.jev_client import JevClient, JevConfigError

CFG = {"model": "jev-1.14.0", "base_url": "https://api.test", "instructions": "pick",
       "question_name": "next_action", "max_retries": 3, "price_per_mtok_input": 0.042}


async def _nosleep(_):
    return None


def ok_body(choice, probs, model="jev-1.14.0", tokens=1000):
    return {"model": model,
            "answers": {"next_action": {"type": "choice", "choice": choice, "confidence": probs[choice],
                                        "probabilities": probs}},
            "usage": {"input_tokens": tokens, "output_tokens": 3}}


def run(handler, coro_fn, **kw):
    async def go():
        async with JevClient(CFG, api_key="test-key", transport=httpx.MockTransport(handler),
                             sleep=_nosleep, **kw) as c:
            return await coro_fn(c)
    return asyncio.run(go())


def test_criteria_for_masks_and_orders():
    crit = criteria_for({Action.ANSWER, Action.CONTINUE})
    assert list(crit) == ["CONTINUE", "ANSWER"]
    assert len(criteria_for(list(Action))) == 5
    with pytest.raises(ValueError):
        criteria_for([])


def test_payload_shape_and_parsing():
    seen = {}

    def handler(req):
        seen["auth"] = req.headers["authorization"]
        seen["path"] = req.url.path
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json=ok_body("VERIFY", {"CONTINUE": 0.2, "VERIFY": 0.7, "ANSWER": 0.1}))

    crit = criteria_for(["CONTINUE", "VERIFY", "ANSWER"])
    dec = run(handler, lambda c: c.choose({"problem": "x"}, crit))
    assert seen["path"] == "/v1/systemone"
    assert seen["auth"] == "Bearer test-key"
    q = seen["body"]["questions"]["next_action"]
    assert seen["body"]["model"] == "jev-1.14.0"
    assert q == {"type": "choice", "instructions": "pick", "criteria": crit}
    assert dec.ok and dec.choice == "VERIFY" and dec.model == "jev-1.14.0"
    assert dec.input_tokens == 1000 and dec.cost_usd == pytest.approx(0.000042)


def test_retries_429_then_succeeds():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, json={"detail": "rate limited"})
        return httpx.Response(200, json=ok_body("ANSWER", {"ANSWER": 1.0}))

    dec = run(handler, lambda c: c.choose("s", criteria_for(["ANSWER"])))
    assert dec.ok and dec.retries == 2 and calls["n"] == 3


def test_no_retry_on_422():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(422, json={"detail": [{"loc": ["body", "state"], "msg": "missing"}]})

    dec = run(handler, lambda c: c.choose("s", criteria_for(["ANSWER"])))
    assert not dec.ok and dec.status == 422 and calls["n"] == 1 and "422" in dec.error


def test_gives_up_after_max_retries():
    def handler(req):
        return httpx.Response(529, json={"detail": "overloaded"})

    dec = run(handler, lambda c: c.choose("s", criteria_for(["ANSWER"])))
    assert not dec.ok and dec.status == 529 and dec.retries == CFG["max_retries"]


def test_out_of_set_choice_is_error():
    def handler(req):
        return httpx.Response(200, json=ok_body("BRANCH", {"BRANCH": 0.9, "ANSWER": 0.1}))

    dec = run(handler, lambda c: c.choose("s", criteria_for(["CONTINUE", "ANSWER"])))
    assert not dec.ok and dec.choice == "BRANCH" and "not among eligible" in dec.error


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(JevConfigError):
        JevClient(CFG)


def test_noul_request_and_parsing():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"model": "jev-1.14.0",
                                         "answers": {"step_correct": {"type": "noul", "noul": 0.23}},
                                         "usage": {"input_tokens": 500, "output_tokens": 1}})

    crit = {"true": "The step is correct", "false": "The step contains an error"}
    res = run(handler, lambda c: c.noul({"problem": "x"}, "Is it right?", criteria=crit, question_name="step_correct"))
    q = seen["body"]["questions"]["step_correct"]
    assert q == {"type": "noul", "instructions": "Is it right?", "criteria": crit}
    assert seen["body"]["model"] == "jev-1.14.0"
    assert res.ok and res.p_true == pytest.approx(0.23) and res.model == "jev-1.14.0"
    assert res.cost_usd == pytest.approx(500 * 0.042 / 1e6)


def test_noul_missing_field_is_error():
    def handler(req):
        return httpx.Response(200, json={"model": "jev-1.14.0", "answers": {"q": {"type": "noul"}}, "usage": {}})

    res = run(handler, lambda c: c.noul("s", "Is it right?"))
    assert not res.ok and "missing noul" in res.error


def test_noul_retries_429():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"detail": "slow down"})
        return httpx.Response(200, json={"model": "jev-1.14.0", "answers": {"q": {"noul": 0.9}}, "usage": {}})

    res = run(handler, lambda c: c.noul("s", "ok?"))
    assert res.ok and res.retries == 1 and res.p_true == 0.9
