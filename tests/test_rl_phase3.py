"""Phase III helpers: predeclared checkpoint selection, adapter_best copy, run-id handling, HF upload (mocked)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import egpc.rl.trainer as tr
from egpc.rl.hf_upload import model_card, upload_run

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "rl"))


def ev(it, dm, tok, acc=None):
    return {"iter": it, "domain_mean_accuracy": dm, "tokens_mean": tok, "accuracy": dm if acc is None else acc}


def test_select_best_excludes_iter0_and_applies_cap_and_ties():
    evals = [ev(0, 0.9, 900), ev(5, 0.6, 1500), ev(10, 0.62, 2500), ev(15, 0.6, 1200), ev(20, 0.6, 1200)]
    assert tr.select_best(evals, 2000)["iter"] == 15          # 10 is over the cap; 15/20 tie -> lower cost -> earlier
    assert tr.select_best(evals, None)["iter"] == 10
    assert tr.select_best([ev(0, 0.5, 100)], 2000) is None
    assert tr.select_best([ev(5, 0.5, 3000)], 2000) is None


def test_finalize_selection_copies_best_adapter(tmp_path):
    for name in ("adapter_iter0005", "adapter_final"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "adapter_model.safetensors").write_text(name)
    (tmp_path / "adapter_final" / "optimizer.pt").write_text("opt")
    best = tr.finalize_selection(tmp_path, [ev(0, 0.4, 900), ev(5, 0.6, 1000), ev(7, 0.5, 1000)], 2000, 7)
    assert best["iter"] == 5
    assert (tmp_path / "adapter_best" / "adapter_model.safetensors").read_text() == "adapter_iter0005"
    assert (tmp_path / "adapter_best" / "iteration.txt").read_text() == "5"
    sel = json.loads((tmp_path / "selection.json").read_text())
    assert sel["initial"]["iter"] == 0 and sel["last_iter"] == 7 and sel["best_source"] == "adapter_iter0005"
    # best == final iteration without a separate save -> copied from adapter_final, optimizer left out
    best = tr.finalize_selection(tmp_path, [ev(7, 0.7, 1000)], 2000, 7)
    assert best["iter"] == 7 and not (tmp_path / "adapter_best" / "optimizer.pt").exists()


def test_run_dir_refuses_existing_run(tmp_path):
    from train_grpo import config_hash, run_dir

    args = SimpleNamespace(run_id="rl_e8_c17_x_trainseed01", out_dir=str(tmp_path), mode="multi", tag="")
    assert run_dir(args, {"name": "m"}) == tmp_path / "rl_e8_c17_x_trainseed01"
    (tmp_path / "rl_e8_c17_x_trainseed01").mkdir()
    with pytest.raises(SystemExit):
        run_dir(args, {"name": "m"})
    assert config_hash({"a": 1, "argv": [1]}) == config_hash({"a": 1, "argv": [2], "run_id": "z"})


class FakeApi:
    def __init__(self):
        self.calls = []

    def whoami(self):
        return {"name": "me"}

    def create_repo(self, repo_id, **kw):
        self.calls.append(("create", repo_id, kw))

    def upload_folder(self, *, repo_id, folder_path, path_in_repo, **kw):
        self.calls.append(("folder", path_in_repo, Path(folder_path).name))

    def upload_file(self, *, repo_id, path_or_fileobj, path_in_repo, **kw):
        self.calls.append(("file", path_in_repo))


def test_upload_run_private_best_and_last(tmp_path):
    for name in ("adapter_best", "adapter_final"):
        (tmp_path / name).mkdir()
    sel = {"rule": "r", "evals": [ev(0, 0.5, 900), ev(5, 0.6, 1000)], "best": ev(5, 0.6, 1000),
           "initial": ev(0, 0.5, 900), "last_iter": 5}
    (tmp_path / "selection.json").write_text(json.dumps(sel))
    (tmp_path / "config.json").write_text(json.dumps({"train": {"controller": {"model": "Qwen/Qwen3-0.6B"}},
                                                      "executor": {"model": "Qwen/Qwen3-8B-AWQ"}}))
    (tmp_path / "metrics.jsonl").write_text("{}\n")
    api = FakeApi()
    url = upload_run(tmp_path, "rl_e8_c06_t_trainseed01", api=api)
    assert url == "https://huggingface.co/me/rl_e8_c06_t_trainseed01"
    assert api.calls[0] == ("create", "me/rl_e8_c06_t_trainseed01",
                            {"repo_type": "model", "private": True, "exist_ok": True})
    assert ("folder", "best", "adapter_best") in api.calls and ("folder", "last", "adapter_final") in api.calls
    files = {c[1] for c in api.calls if c[0] == "file"}
    assert {"selection.json", "config.json", "metrics.jsonl", "README.md"} <= files
    card = model_card("x", json.loads((tmp_path / "config.json").read_text()), sel, None)
    assert "Qwen/Qwen3-0.6B" in card and "best (iter 5)" in card


def test_eval_at_start_and_end_hooks(monkeypatch, tmp_path):
    """train_multi_turn: iteration-0 eval, final eval when the last iteration was not evaluated, selection."""
    import asyncio

    from egpc.rl.rollout import Episode

    calls = []

    async def fake_eval(controller, client, items, method_cfg, cfg, log, tag, *, tracker=None, step=None):
        calls.append(tag)
        return {"accuracy": 0.5, "domain_mean_accuracy": 0.5 + 0.01 * len(calls), "tokens_mean": 1000}

    async def fake_collect(items, G, Q, make_policy, client, method_cfg, cfg, stream, it, on_episode, state=None):
        stream.take(Q)
        g = [[Episode("a", 0, 0, 1.0, 10, True), Episode("a", 1, 0, 0.0, 10, False)]]
        return g, g, {}

    class Ctl:
        model = SimpleNamespace(parameters=lambda: [])

        def save_adapter(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(tr, "greedy_eval", fake_eval)
    monkeypatch.setattr(tr, "collect_dynamic", fake_collect)
    monkeypatch.setattr(tr, "update", lambda *a, **k: [])
    monkeypatch.setattr(tr, "_optimizer", lambda *a: None)
    monkeypatch.setattr(tr, "save_optimizer", lambda opt, path: (path / "optimizer.pt").write_text("o"))
    monkeypatch.setattr(tr, "AsyncBatchScorer", lambda *a, **k: SimpleNamespace(n_forward=0))
    cfg = {"iterations": 7, "questions_per_iter": 2, "G": 2, "eval_every": 5, "save_every": 5,
           "eval_at_start": True, "eval_at_end": True, "reward": {}}
    asyncio.run(tr.train_multi_turn(Ctl(), None, [(i, None) for i in range(20)], {}, cfg, tmp_path,
                                    eval_items=[1]))
    assert calls == ["iter0", "iter5", "iter7"]
    sel = json.loads((tmp_path / "selection.json").read_text())
    assert sel["best"]["iter"] == 7 and sel["initial"]["iter"] == 0
    assert (tmp_path / "adapter_best" / "iteration.txt").read_text() == "7"


def test_countdown_grader_and_solver():
    from egpc.data.benchmarks import countdown_solvable
    from egpc.selection.math_grader import CountdownGrader, countdown_gold, game24_check, grader_for

    g = CountdownGrader()
    gold = countdown_gold([44, 19, 35], 98)
    assert g.grade("44 + 19 + 35", gold)[0]
    assert g.grade("(44 + 19 + 35) = 98", gold)[0]
    assert not g.grade("44 + 19", gold)[0]                      # must use every number
    assert g.grade("44 + 19 + 36", gold)[1] == "countdown:wrong_numbers"
    assert countdown_solvable([44, 19, 35], 98) and not countdown_solvable([1, 1, 1], 100)
    assert game24_check("4*6", "4 6")[0]                         # Game24 default unchanged
    assert isinstance(grader_for("countdown"), CountdownGrader)
    assert grader_for("compmath").name == grader_for("olympiadbench").name == "math_verify"


def test_heldout_manifests_frozen_and_disjoint():
    from egpc.data.splits import load_manifest

    m = {n: set(load_manifest(n)["ids"]) for n in ("math_heldout", "math_heldout_1000", "game24_heldout",
                                                    "compmath_heldout", "olympiad_heldout", "countdown_heldout")}
    assert m["math_heldout"] <= m["math_heldout_1000"] and len(m["math_heldout_1000"]) == 1000
    assert (len(m["compmath_heldout"]), len(m["olympiad_heldout"]), len(m["countdown_heldout"])) == (163, 500, 400)
    for train in ("math_rl_train", "math_rl_cal", "math_rl_train_xl", "math_memory", "game24_rl_train_xl"):
        assert not set(load_manifest(train)["ids"]) & m["math_heldout_1000"]
