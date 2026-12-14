"""Dynamic sampling, the question stream, and W&B tracking helpers (offline; collect_groups is stubbed)."""

import asyncio
import random

import pytest

import egpc.rl.trainer as tr
from egpc.rl.rollout import Episode
from egpc.rl.tracking import Tracker, flatten


def ep(pid, g, correct):
    return Episode(pid, g, 0, float(correct), 100, bool(correct))


def test_question_stream_covers_every_item_per_pass_and_counts_passes():
    s = tr.QuestionStream(10, random.Random(0))
    first = s.take(7) + s.take(3)
    assert sorted(first) == list(range(10)) and s.passes == 1.0
    more = s.take(15)                                   # wraps into a reshuffled second pass
    assert len(more) == 15 and s.passes == 2.5
    assert sorted(more[:10]) == list(range(10))


def test_is_mixed():
    assert tr.is_mixed([ep("a", 0, 1), ep("a", 1, 0)])
    assert not tr.is_mixed([ep("a", 0, 1), ep("a", 1, 1)])
    assert not tr.is_mixed([ep("a", 0, 0), ep("a", 1, 0)])


def _stub(monkeypatch, outcome):
    """collect_groups stub: question i is mixed iff outcome(i) == 'm', all-correct 'c', all-wrong 'w'."""
    calls = []

    async def fake(items, G, make_policy, client, method_cfg, reward_cfg, base_seed, *, concurrency=32,
                   on_episode=None):
        calls.append((len(items), base_seed))
        out = []
        for p, _ in items:
            kind = outcome(p)
            vals = {"m": [1] + [0] * (G - 1), "c": [1] * G, "w": [0] * G}[kind]
            out.append([ep(p, g, v) for g, v in enumerate(vals)])
        return out

    monkeypatch.setattr(tr, "collect_groups", fake)
    return calls


def test_dynamic_sampling_waves_until_target(monkeypatch):
    items = [(i, None) for i in range(100)]
    calls = _stub(monkeypatch, lambda i: "m" if i % 4 == 0 else ("c" if i % 4 in (1, 2) else "w"))
    cfg = {"seed": 0, "reward": {}, "dynamic_sampling": {"enabled": True, "max_waves": 6, "max_wave_questions": 40,
                                                         "initial_mixed_rate": 0.5}}
    stream = tr.QuestionStream(len(items), random.Random(1))
    groups, used, st = asyncio.run(tr.collect_dynamic(items, 4, 8, None, None, {}, cfg, stream, 3, None))
    assert st["ds_mixed_groups"] >= 8 and st["ds_target_reached"] == 1
    assert all(tr.is_mixed(g) for g in used) and len(used) == st["ds_groups_used"]
    assert st["ds_questions_drawn"] == len(groups) == stream.drawn
    assert st["ds_uniform_correct_groups"] + st["ds_uniform_wrong_groups"] + st["ds_mixed_groups"] == len(groups)
    assert calls[0] == (16, 3)                                 # wave 0: ceil(8 / 0.5), same base seed as before
    assert all(b == 3 + 1_000_000 * w for w, (_, b) in enumerate(calls))


def test_dynamic_sampling_respects_max_waves_and_keep_uniform(monkeypatch):
    items = [(i, None) for i in range(50)]
    _stub(monkeypatch, lambda i: "c")                         # nothing is ever mixed
    cfg = {"seed": 0, "reward": {}, "dynamic_sampling": {"enabled": True, "max_waves": 2, "keep_uniform": True,
                                                         "max_wave_questions": 10}}
    groups, used, st = asyncio.run(tr.collect_dynamic(items, 2, 4, None, None, {}, cfg, tr.QuestionStream(50, random.Random(0)), 0, None))
    assert st["ds_waves"] == 2 and st["ds_target_reached"] == 0 and len(used) == len(groups) == 18


def test_dynamic_sampling_disabled_is_the_old_loop(monkeypatch):
    items = [(i, None) for i in range(30)]
    calls = _stub(monkeypatch, lambda i: "c")
    groups, used, st = asyncio.run(tr.collect_dynamic(items, 4, 16, None, None, {}, {"seed": 2, "reward": {}},
                                                      tr.QuestionStream(30, random.Random(0)), 5, None))
    assert st == {} and used is groups and calls == [(16, 2005)]


def test_flatten_nested_metrics_and_update_epochs():
    rec = {"accuracy": 0.5, "action_freq": {"BRANCH": 0.2}, "update": [{"loss": 1.0}, {"loss": 0.5}],
           "flag": True, "ids": [1, 2], "none": None}
    flat = flatten(rec, "train")
    assert flat == {"train/accuracy": 0.5, "train/action_freq/BRANCH": 0.2, "train/update/e0/loss": 1.0,
                    "train/update/e1/loss": 0.5, "train/flag": 1, "train/none": None}


def test_tracker_is_noop_when_disabled(tmp_path, monkeypatch):
    t = Tracker.start({"enabled": False}, name="x", out_dir=tmp_path, config={})
    assert not t.enabled
    t.log({"a": 1}, step=1)
    t.log_groups([[ep("a", 0, 1)]], step=1)
    t.log_adapter(tmp_path, iteration=1, final=True)
    t.finish(tmp_path)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    assert not Tracker.start({"enabled": True, "mode": "online"}, name="x", out_dir=tmp_path, config={}).enabled


def test_tracker_offline_run_logs(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_SILENT", "true")
    t = Tracker.start({"enabled": True, "mode": "offline", "project": "test"}, name="t", out_dir=tmp_path,
                      config={"G": 8})
    assert t.enabled
    t.log({"accuracy": 0.5, "update": [{"loss": 1.0}]}, prefix="train", step=1)
    t.log_groups([[ep("a", 0, 1), ep("a", 1, 0)]], step=1)
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "w.bin").write_bytes(b"x")
    t.log_adapter(tmp_path / "adapter", iteration=1, evaluated=True)
    (tmp_path / "metrics.jsonl").write_text("{}\n")
    t.finish(tmp_path)


def test_dynamic_sampling_carries_rate_estimate(monkeypatch):
    items = [(i, None) for i in range(200)]
    calls = _stub(monkeypatch, lambda i: "m" if i % 4 == 0 else "c")      # 25% mixed
    cfg = {"seed": 0, "reward": {}, "dynamic_sampling": {"enabled": True, "max_waves": 8, "max_wave_questions": 100,
                                                         "initial_mixed_rate": 1.0, "rate_ema": 1.0}}
    stream, state = tr.QuestionStream(200, random.Random(0)), {}
    asyncio.run(tr.collect_dynamic(items, 2, 8, None, None, {}, cfg, stream, 0, None, state=state))
    assert calls[0][0] == 8 and 0.0 < state["rate"] < 1.0                # first guess 1.0 -> 8 questions
    calls.clear()
    asyncio.run(tr.collect_dynamic(items, 2, 8, None, None, {}, cfg, stream, 1, None, state=state))
    assert calls[0][0] > 8                                                # next update starts from the estimate
