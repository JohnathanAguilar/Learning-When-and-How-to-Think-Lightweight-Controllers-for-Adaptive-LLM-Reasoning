"""GRPO training loops for the controller: multi-turn (M, primary) and single-intervention (B6, pilot/baseline).

Each iteration: (1) collect rollouts with the current adapter in eval mode (old log-probs recorded at decision
time), (2) build group-relative advantages, (3) `epochs` full-batch updates: the gradient of the documented
objective (src/egpc/rl/grpo.py) is accumulated over minibatches and one AdamW step is taken per epoch, so the
first epoch is exactly on-policy (rho = 1) and later epochs exercise the clip. Only the controller's option
logits receive gradients; the executor is a frozen remote server.
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from egpc.actions import Action
from egpc.rl.grpo import DecisionSample, build_samples, clipped_objective, exact_kl, masked_entropy, masked_log_softmax
from egpc.rl.policy import AsyncBatchScorer, LearnedPolicy, uses_checkpoint_head
from egpc.rl.rollout import Episode, collect_groups, episode_seed, run_episode


# ------------------------------------------------------------------ update step

def _head_batch(controller, heads, *, grad: bool, reference: bool, temperature: float):
    import torch

    logits = controller.head_logits([h.prompt_ids for h in heads], heads[0].option_ids, grad=grad,
                                    reference=reference)
    mask = torch.tensor([h.mask for h in heads], device=logits.device)
    return masked_log_softmax(logits, mask, temperature), mask


def reference_logps(controller, samples: list[DecisionSample], temperature: float, mb: int) -> dict[str, float]:
    """Before any update: cache pi_ref log-probs per head (fixed) and RE-SCORE the old log-probs with the current
    (not yet updated) policy using exactly the training minibatches. bf16 + a different batch/padding layout at
    rollout time shifts log-probs slightly; re-scoring makes epoch 0 exactly on-policy (rho == 1). The
    rollout-vs-trainer gap is returned as a diagnostic (behaviour/target mismatch)."""
    import torch

    gaps = []
    for i in range(0, len(samples), mb):
        chunk = samples[i:i + mb]
        heads = [("action", [s.action for s in chunk], chunk)]
        ck = [s for s in chunk if s.ckpt is not None]
        if ck:
            heads.append(("ckpt", [s.ckpt for s in ck], ck))
        for name, hs, owners in heads:
            logq, _ = _head_batch(controller, hs, grad=False, reference=True, temperature=temperature)
            logp, _ = _head_batch(controller, hs, grad=False, reference=False, temperature=temperature)
            idx = torch.tensor([h.choice for h in hs], device=logp.device)
            cur = logp.gather(1, idx[:, None]).squeeze(1).cpu().tolist()
            for s, h, row, lp in zip(owners, hs, logq.cpu(), cur):
                s.meta["_ref_a" if name == "action" else "_ref_c"] = row
                gaps.append(abs(lp - h.old_logp))
                s.meta.setdefault("rollout_logp", {})[name] = h.old_logp
                h.old_logp = lp
    return {"rollout_logp_gap_mean": sum(gaps) / max(1, len(gaps)), "rollout_logp_gap_max": max(gaps, default=0.0)}


def minibatch_loss(controller, chunk: list[DecisionSample], cfg: dict[str, Any]):
    import torch

    tau = float(cfg.get("temperature", 1.0))
    logp_a, mask_a = _head_batch(controller, [s.action for s in chunk], grad=True, reference=False, temperature=tau)
    dev = logp_a.device
    idx = torch.tensor([s.action.choice for s in chunk], device=dev)
    new = logp_a.gather(1, idx[:, None]).squeeze(1)
    ref_a = torch.stack([s.meta["_ref_a"] for s in chunk]).to(dev)
    kl = exact_kl(logp_a, ref_a, mask_a)
    ent = masked_entropy(logp_a, mask_a)
    ck_pos = [i for i, s in enumerate(chunk) if s.ckpt is not None]
    if ck_pos:
        ck = [chunk[i] for i in ck_pos]
        logp_c, mask_c = _head_batch(controller, [s.ckpt for s in ck], grad=True, reference=False, temperature=tau)
        cidx = torch.tensor([s.ckpt.choice for s in ck], device=dev)
        add_lp = torch.zeros_like(new).index_add(0, torch.tensor(ck_pos, device=dev),
                                                 logp_c.gather(1, cidx[:, None]).squeeze(1))
        ref_c = torch.stack([s.meta["_ref_c"] for s in ck]).to(dev)
        add_kl = torch.zeros_like(kl).index_add(0, torch.tensor(ck_pos, device=dev), exact_kl(logp_c, ref_c, mask_c))
        new, kl = new + add_lp, kl + add_kl
    old = torch.tensor([s.old_logp for s in chunk], device=dev)
    adv = torch.tensor([s.advantage for s in chunk], device=dev)
    w = torch.tensor([s.weight for s in chunk], device=dev)
    return clipped_objective(new, old, adv, w, kl, clip_eps=float(cfg.get("clip_eps", 0.2)),
                             beta=float(cfg.get("beta", 0.02)), entropy=ent,
                             entropy_coef=float(cfg.get("entropy_coef", 0.0)))


def update(controller, optimizer, samples: list[DecisionSample], cfg: dict[str, Any]) -> list[dict[str, float]]:
    import torch

    if not samples:
        return []
    mb = int(cfg.get("minibatch", 8))
    if cfg.get("sort_by_length", True):
        # The gradient is accumulated over the whole batch, so minibatch order doesn't change it; grouping
        # similar-length prompts cuts left-padding (~30% faster updates in a GPU-1 benchmark). The re-scored old
        # log-probs use the same minibatches, so rho == 1 on epoch 0 still holds.
        samples = sorted(samples, key=lambda s: len(s.action.prompt_ids))
    # train() is required: transformers disables gradient checkpointing in eval mode (-> OOM). LoRA, attention
    # and hidden dropout are all 0, so train mode is numerically identical to eval; rho == 1 on epoch 0.
    controller.model.train()
    with controller.lock:
        gap = reference_logps(controller, samples, float(cfg.get("temperature", 1.0)), mb)
        out = []
        params = [p for p in controller.model.parameters() if p.requires_grad]
        for epoch in range(int(cfg.get("epochs", 1))):
            optimizer.zero_grad(set_to_none=True)
            agg: Counter = Counter()
            n = 0
            for i in range(0, len(samples), mb):
                loss, st = minibatch_loss(controller, samples[i:i + mb], cfg)
                loss.backward()
                agg["loss"] += loss.item()
                for k, v in st.items():
                    agg[k] += v
                n += 1
            gn = torch.nn.utils.clip_grad_norm_(params, float(cfg.get("max_grad_norm", 1.0)))
            optimizer.step()
            out.append({"epoch": epoch, "loss": agg["loss"], "grad_norm": float(gn), **(gap if epoch == 0 else {}),
                        "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else 0,
                        **{k: agg[k] / n for k in ("ratio_mean", "clip_frac", "kl_mean", "entropy_mean")},
                        "ratio_max": agg["ratio_max"] / n})
    controller.model.eval()
    for s in samples:
        s.meta.pop("_ref_a", None)
        s.meta.pop("_ref_c", None)
    return out


# ------------------------------------------------------------------ metrics

def rollout_metrics(groups: list[list[Episode]]) -> dict[str, Any]:
    eps = [e for g in groups for e in g]
    acts = Counter(d.meta.get("action") for e in eps for d in e.decisions)
    n_dec = sum(acts.values())
    ent = [d.meta["entropy"] for e in eps for d in e.decisions if "entropy" in d.meta]
    first = [e.decisions[0].meta.get("action") for e in eps if e.decisions]
    stds = []
    for g in groups:
        r = [e.reward for e in g]
        m = sum(r) / len(r)
        stds.append(math.sqrt(sum((x - m) ** 2 for x in r) / len(r)))
    return {"episodes": len(eps), "reward_mean": sum(e.reward for e in eps) / max(1, len(eps)),
            "reward_group_std_mean": sum(stds) / max(1, len(stds)),
            "accuracy": sum(e.correct for e in eps) / max(1, len(eps)),
            "tokens_mean": sum(e.cost for e in eps) / max(1, len(eps)),
            "scored_decisions_per_episode": n_dec / max(1, len(eps)),
            "action_freq": {a: c / max(1, n_dec) for a, c in sorted(acts.items())},
            "entropy_mean": sum(ent) / max(1, len(ent)),
            "first_decision_answer_rate": sum(a == "ANSWER" for a in first) / max(1, len(first)),
            "budget_forced_rate": sum(bool(e.record.get("truncated")) for e in eps) / max(1, len(eps)),
            "errors": sum(bool(e.record.get("error")) for e in eps),
            "oracle_any_correct_group": sum(any(e.correct for e in g) for g in groups) / max(1, len(groups)),
            "mixed_correctness_groups": sum(0 < sum(e.correct for e in g) < len(g) for g in groups) / max(1, len(groups))}


# ------------------------------------------------------------------ loops

class Logger:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

    def write(self, name: str, rec: dict[str, Any]) -> None:
        with open(self.out_dir / name, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def _optimizer(controller, cfg):
    import torch

    params = [p for p in controller.model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=float(cfg.get("lr", 1e-5)), weight_decay=float(cfg.get("weight_decay", 0.0)))


def select_best(evals: list[dict[str, Any]], cost_cap: float | None = 2000.0) -> dict[str, Any] | None:
    """Predeclared checkpoint rule (CS269 plan §5.3), calibration only: among evaluated checkpoints with iter >= 1
    and tokens_mean <= cost_cap, maximize domain_mean_accuracy; tie-break lower tokens_mean, then earlier iter.
    `evals` rows: {"iter", "domain_mean_accuracy", "tokens_mean", ...}. Returns the chosen row or None."""
    ok = [e for e in evals if int(e["iter"]) >= 1 and (cost_cap is None or float(e["tokens_mean"]) <= cost_cap)]
    if not ok:
        return None
    return min(ok, key=lambda e: (-round(float(e["domain_mean_accuracy"]), 9), float(e["tokens_mean"]),
                                  int(e["iter"])))


def save_optimizer(opt, path: Path) -> None:
    import torch

    torch.save(opt.state_dict(), path / "optimizer.pt")


def is_mixed(group: list[Episode]) -> bool:
    """Mixed correctness: at least one correct and one wrong episode (the only groups with an outcome signal)."""
    n = sum(e.correct for e in group)
    return 0 < n < len(group)


class QuestionStream:
    """Shuffled, epoch-wise stream over the training questions; counts draws so a run can stop after N passes."""

    def __init__(self, n: int, rng: random.Random):
        self.n, self.rng = n, rng
        self.order = list(range(n))
        rng.shuffle(self.order)
        self.pos = 0
        self.drawn = 0

    def take(self, k: int) -> list[int]:
        out: list[int] = []
        while len(out) < k:
            if self.pos >= self.n:
                self.rng.shuffle(self.order)
                self.pos = 0
            take = min(k - len(out), self.n - self.pos)
            out += self.order[self.pos:self.pos + take]
            self.pos += take
        self.drawn += len(out)
        return out

    @property
    def passes(self) -> float:
        return self.drawn / max(1, self.n)


async def collect_dynamic(items, G, Q, make_policy, client, method_cfg, cfg, stream: QuestionStream, it: int,
                          on_episode, state: dict | None = None
                          ) -> tuple[list[list[Episode]], list[list[Episode]], dict[str, Any]]:
    """Dynamic sampling (DAPO-style): roll out waves of fresh questions until >= Q mixed-correctness groups (or
    max_waves). Returns (all groups, groups used for the update, stats). Wave 0 uses the same seeds as the
    non-dynamic loop; later waves offset the base seed. `state` (optional, mutated) carries the mixed-rate
    estimate across iterations so the first wave of the next update is sized from what was observed."""
    ds = cfg.get("dynamic_sampling") or {}
    if not ds.get("enabled", False):
        groups = await collect_groups([items[i] for i in stream.take(Q)], G, make_policy, client, method_cfg,
                                      cfg["reward"], int(cfg.get("seed", 0)) * 1000 + it,
                                      concurrency=int(cfg.get("rollout_concurrency", 32)), on_episode=on_episode)
        return groups, groups, {}
    max_waves = int(ds.get("max_waves", 4))
    max_wave_q = int(ds.get("max_wave_questions", 3 * Q))
    state = state if state is not None else {}
    rate = float(state.get("rate", ds.get("initial_mixed_rate", 0.5)))
    floor = float(ds.get("min_rate_estimate", 0.2))
    all_groups: list[list[Episode]] = []
    mixed: list[list[Episode]] = []
    waves = 0
    while waves < max_waves and len(mixed) < Q:
        need = Q - len(mixed)
        n = max(1, min(max_wave_q, math.ceil(need / max(rate, floor))))
        gs = await collect_groups([items[i] for i in stream.take(n)], G, make_policy, client, method_cfg,
                                  cfg["reward"], int(cfg.get("seed", 0)) * 1000 + it + 1_000_000 * waves,
                                  concurrency=int(cfg.get("rollout_concurrency", 32)), on_episode=on_episode)
        all_groups += gs
        new_mixed = [g for g in gs if is_mixed(g)]
        mixed += new_mixed
        rate = len(new_mixed) / max(1, len(gs))
        waves += 1
    # running estimate for the next iteration: EMA of this iteration's overall mixed rate
    alpha = float(ds.get("rate_ema", 0.5))
    this = len(mixed) / max(1, len(all_groups))
    state["rate"] = this if "rate" not in state else alpha * this + (1 - alpha) * state["rate"]
    uniform = [g for g in all_groups if not is_mixed(g)]
    used = mixed + (uniform if ds.get("keep_uniform", False) else [])
    stats = {"ds_waves": waves, "ds_questions_drawn": len(all_groups), "ds_mixed_groups": len(mixed),
             "ds_mixed_rate": len(mixed) / max(1, len(all_groups)),
             "ds_uniform_correct_groups": sum(all(e.correct for e in g) for g in uniform),
             "ds_uniform_wrong_groups": sum(not any(e.correct for e in g) for g in uniform),
             "ds_target_reached": int(len(mixed) >= Q), "ds_groups_used": len(used),
             "ds_rate_estimate_next": round(state["rate"], 4)}
    return all_groups, used, stats


async def train_multi_turn(controller, client, items: list[tuple[Any, Any]], method_cfg: dict[str, Any],
                           cfg: dict[str, Any], out_dir: Path, *, eval_items: list | None = None,
                           tracker: Any = None) -> None:
    """M: sample Q questions per iteration, G full episodes each, all scored decisions get the episode advantage.
    With `dynamic_sampling.enabled`, Q is the target number of mixed-correctness groups per update (see
    collect_dynamic). `max_passes` (optional) stops the run once that many passes over `items` were drawn."""
    from egpc.rl.tracking import Tracker

    tracker = tracker or Tracker()
    log = Logger(out_dir)
    opt = _optimizer(controller, cfg)
    rng = random.Random(int(cfg.get("seed", 0)))
    G, Q = int(cfg.get("G", 4)), int(cfg.get("questions_per_iter", 16))
    ckpt = uses_checkpoint_head(method_cfg)
    scorer = AsyncBatchScorer(controller, max_batch=int(cfg.get("score_batch", 16)))
    stream = QuestionStream(len(items), rng)
    ds_state: dict[str, float] = {}
    max_passes = cfg.get("max_passes")
    total_tokens = 0
    evals: list[dict[str, Any]] = []
    cost_cap = cfg.get("select_cost_cap", 2000)
    t_start = time.perf_counter()
    it = -1
    if eval_items and cfg.get("eval_at_start", False):
        # iteration 0 = the prompted initial policy (LoRA B=0): B4 on calibration, never selectable
        m = await greedy_eval(controller, client, eval_items, method_cfg, cfg, log, tag="iter0", tracker=tracker,
                              step=0)
        evals.append({"iter": 0, **{k: m[k] for k in ("accuracy", "domain_mean_accuracy", "tokens_mean")}})
    for it in range(int(cfg.get("iterations", 1))):
        if max_passes is not None and stream.passes >= float(max_passes):
            print(f"stopping: {stream.passes:.2f} passes drawn (max_passes {max_passes})", flush=True)
            break
        t0 = time.perf_counter()

        def make_policy(seed, recorder):
            return LearnedPolicy(scorer, mode="sample", temperature=float(cfg.get("temperature", 1.0)),
                                 recent_chars=int(cfg.get("recent_chars", 1500)), checkpoint_head=ckpt,
                                 seed=seed, recorder=recorder)

        groups, used, dstats = await collect_dynamic(
            items, G, Q, make_policy, client, method_cfg, cfg, stream, it,
            on_episode=lambda e: log.write("rollouts.jsonl", {"iter": it, **e.summary()}), state=ds_state)
        t_roll = time.perf_counter() - t0
        samples, sstats = build_samples([[(e.reward, e.decisions) for e in g] for g in used],
                                        std_floor=float(cfg.get("adv_std_floor", 0.0)))
        t1 = time.perf_counter()
        upd = await asyncio.to_thread(update, controller, opt, samples, cfg)
        tokens = sum(e.cost for g in groups for e in g)
        total_tokens += tokens
        rec = {"iter": it, **rollout_metrics(groups), **sstats, **dstats, "update": upd,
               "used_groups": rollout_metrics(used) if used is not groups else None,
               "rollout_s": round(t_roll, 1), "update_s": round(time.perf_counter() - t1, 1),
               "executor_tokens": tokens, "executor_tokens_total": total_tokens,
               "executor_tok_per_s": round(tokens / max(t_roll, 1e-6), 1),
               "controller_forwards": scorer.n_forward, "questions_drawn_total": stream.drawn,
               "passes": round(stream.passes, 4), "elapsed_h": round((time.perf_counter() - t_start) / 3600, 3)}
        log.write("metrics.jsonl", rec)
        tracker.log({k: v for k, v in rec.items() if k != "iter"}, prefix="train", step=it + 1)
        tracker.log_groups(groups, step=it + 1)
        print(json.dumps({k: rec.get(k) for k in ("iter", "reward_mean", "accuracy", "tokens_mean", "ds_waves",
                                                   "ds_questions_drawn", "ds_mixed_groups", "samples", "rollout_s",
                                                   "update_s", "passes", "action_freq")}), flush=True)
        evaluated = bool(eval_items) and (it + 1) % int(cfg.get("eval_every", 10 ** 9)) == 0
        saved = (it + 1) % int(cfg.get("save_every", 1)) == 0 or evaluated
        if saved:
            controller.save_adapter(str(out_dir / f"adapter_iter{it + 1:04d}"))
        if evaluated:
            m = await greedy_eval(controller, client, eval_items, method_cfg, cfg, log, tag=f"iter{it + 1}",
                                  tracker=tracker, step=it + 1)
            evals.append({"iter": it + 1, **{k: m[k] for k in ("accuracy", "domain_mean_accuracy", "tokens_mean")}})
            b = select_best(evals, cost_cap)
            if b is not None:
                tracker.summary(best_cal_domain_mean=b["domain_mean_accuracy"], best_cal_iter=b["iter"],
                                best_cal_tokens_mean=b["tokens_mean"])
        if saved:
            tracker.log_adapter(out_dir / f"adapter_iter{it + 1:04d}", iteration=it + 1, evaluated=evaluated)
    if eval_items and it >= 0 and cfg.get("eval_at_end", False) and not any(e["iter"] == it + 1 for e in evals):
        m = await greedy_eval(controller, client, eval_items, method_cfg, cfg, log, tag=f"iter{it + 1}",
                              tracker=tracker, step=it + 1)
        evals.append({"iter": it + 1, **{k: m[k] for k in ("accuracy", "domain_mean_accuracy", "tokens_mean")}})
    controller.save_adapter(str(out_dir / "adapter_final"))
    save_optimizer(opt, out_dir / "adapter_final")
    (out_dir / "adapter_final" / "iteration.txt").write_text(str(it + 1))
    best = finalize_selection(out_dir, evals, cost_cap, it + 1)
    if best is not None:
        tracker.log_artifact(out_dir / "adapter_best", name=f"adapter-best-{out_dir.name}", type_="model",
                             aliases=["best"], metadata=best)
    tracker.log_adapter(out_dir / "adapter_final", iteration=it + 1, final=True, metadata={"best_cal": best})
    tracker.summary(iterations_run=it + 1, executor_tokens_total=total_tokens, passes=stream.passes)


def finalize_selection(out_dir: Path, evals: list[dict[str, Any]], cost_cap, last_iter: int) -> dict[str, Any] | None:
    """Apply select_best, copy the chosen adapter to adapter_best/ and write selection.json."""
    import shutil

    best = select_best(evals, cost_cap)
    sel = {"rule": "max calibration domain_mean_accuracy over evaluated checkpoints with iter>=1 and "
                   f"tokens_mean<={cost_cap}; tie-break lower tokens_mean, then earlier iter",
           "cost_cap": cost_cap, "evals": evals, "best": best, "last_iter": last_iter,
           "initial": next((e for e in evals if e["iter"] == 0), None)}
    if best is not None:
        src = out_dir / f"adapter_iter{best['iter']:04d}"
        if not src.exists():
            src = out_dir / "adapter_final"
        dst = out_dir / "adapter_best"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("optimizer.pt", "iteration.txt"))
        (dst / "iteration.txt").write_text(str(best["iter"]))
        sel["best_source"] = src.name
    (out_dir / "selection.json").write_text(json.dumps(sel, indent=2))
    return best


async def greedy_eval(controller, client, items, method_cfg, cfg, log: Logger, tag: str, *, tracker: Any = None,
                      step: int | None = None) -> dict[str, Any]:
    scorer = AsyncBatchScorer(controller, max_batch=int(cfg.get("score_batch", 16)))
    ckpt = uses_checkpoint_head(method_cfg)
    t0 = time.perf_counter()
    groups = await collect_groups(items, 1, lambda s, r: LearnedPolicy(scorer, mode="greedy", checkpoint_head=ckpt,
                                                                        recorder=r),
                                  client, method_cfg, cfg["reward"], 777,
                                  concurrency=int(cfg.get("rollout_concurrency", 32)))
    m = {"tag": tag, **rollout_metrics(groups), "eval_s": round(time.perf_counter() - t0, 1)}
    for g in groups:
        for e in g:
            log.write("eval_predictions.jsonl", {"tag": tag, **e.summary()})
    # per-domain accuracy (ids are prefixed by dataset, e.g. "mathtrain_0146" / "game24_0401")
    by_dom: dict[str, list[bool]] = {}
    for g in groups:
        for e in g:
            by_dom.setdefault(_domain(e.problem_id), []).append(e.correct)
    m["accuracy_by_domain"] = {d: sum(v) / len(v) for d, v in sorted(by_dom.items())}
    m["domain_mean_accuracy"] = sum(m["accuracy_by_domain"].values()) / max(1, len(by_dom))
    log.write("eval.jsonl", m)
    print(json.dumps({"eval": tag, "accuracy": m["accuracy"], "by_domain": m["accuracy_by_domain"],
                      "tokens_mean": m["tokens_mean"]}), flush=True)
    if tracker is not None:
        tracker.log({k: v for k, v in m.items() if k != "tag"}, prefix="eval", step=step)
    return m


def _domain(pid: str) -> str:
    return pid.split("_")[0]


# ------------------------------------------------------------------ B6: single-intervention GRPO

class _Snap(Exception):
    pass


def snapshot_policy(frozen, target: int, holder: dict):
    """Run `frozen` until the target-th scored path-0 decision of a single-path state; snapshot just before it."""
    seen = 0

    async def policy(state, path_id, budget, eligible):
        nonlocal seen
        if len(eligible) > 1 and path_id == 0 and len(state.paths) == 1:
            holder["state"], holder["budget"] = copy.deepcopy(state), copy.deepcopy(budget)
            if seen == target:
                raise _Snap()
            seen += 1
        return await frozen(state, path_id, budget, eligible)

    return policy


def first_then(first, then):
    done = False

    async def policy(state, path_id, budget, eligible):
        nonlocal done
        if not done and path_id == 0 and len(eligible) > 1:
            done = True
            return await first(state, path_id, budget, eligible)
        return await then(state, path_id, budget, eligible)

    return policy


async def start_state(problem, grader, client, method_cfg, frozen, seed: int, target: int):
    """(state, budget) just before the target-th path-0 decision of a frozen-policy run (or its last one)."""
    from egpc.budget import Budget
    from egpc.executor.llm_client import render_header
    from egpc.executor.step_executor import ExecutorError, StepExecutor
    from egpc.methods.standard_cot import build_user_content
    from egpc.state import ReasoningState

    state = ReasoningState(problem_id=problem.id, question=problem.question,
                           header=render_header(build_user_content(problem.question, method_cfg)))
    budget = Budget.from_cfg(method_cfg.get("budget"))
    for a in method_cfg.get("ablate_actions") or ():
        budget.enabled_actions = [x for x in budget.enabled_actions if x != a]
    actions_cfg = {**(method_cfg.get("actions") or {}), "answer_stem": getattr(grader, "answer_stem", None)}
    ex = StepExecutor(client, {**(method_cfg.get("stepwise") or {}), **actions_cfg})
    holder: dict = {}
    try:
        await ex.run_problem(state, budget, snapshot_policy(frozen, target, holder), seed)
    except (_Snap, ExecutorError):
        pass
    return holder.get("state"), holder.get("budget")


async def train_single_step(controller, client, items, method_cfg, cfg, out_dir: Path, *, tracker: Any = None) -> None:
    """B6: at a start state from the frozen initial policy, sample G first actions from the current policy,
    finish each episode with the frozen greedy initial policy, and update only that decision (T_i = 1)."""
    log = Logger(out_dir)
    opt = _optimizer(controller, cfg)
    rng = random.Random(int(cfg.get("seed", 0)))
    G, Q = int(cfg.get("G", 4)), int(cfg.get("questions_per_iter", 16))
    ckpt = uses_checkpoint_head(method_cfg)
    cur = AsyncBatchScorer(controller, max_batch=int(cfg.get("score_batch", 16)))
    ref = AsyncBatchScorer(_Reference(controller), max_batch=int(cfg.get("score_batch", 16)))
    frozen = LearnedPolicy(ref, mode="greedy", checkpoint_head=ckpt)
    sem = asyncio.Semaphore(int(cfg.get("rollout_concurrency", 32)))
    max_target = int(cfg.get("max_start_decision", 5))
    for it in range(int(cfg.get("iterations", 1))):
        batch = rng.sample(items, min(Q, len(items)))
        t0 = time.perf_counter()

        async def group(p, grader):
            async with sem:
                st, bd = await start_state(p, grader, client, method_cfg, frozen,
                                           episode_seed(int(cfg.get("seed", 0)), p.id, -1 - it),
                                           rng.randint(0, max_target))
            if st is None:
                return []

            async def one(g):
                async with sem:
                    rec: list = []
                    seed = episode_seed(int(cfg.get("seed", 0)) * 1000 + it, p.id, g)
                    first = LearnedPolicy(cur, mode="sample", temperature=float(cfg.get("temperature", 1.0)),
                                          checkpoint_head=ckpt, seed=seed, recorder=rec)
                    ep = await run_episode(p, grader, client, copy.deepcopy(method_cfg), seed, first_then(first, frozen),
                                           rec, cfg["reward"], g=g, state=copy.deepcopy(st), budget=copy.deepcopy(bd))
                    log.write("rollouts.jsonl", {"iter": it, "start_step": len(st.path(0).steps), **ep.summary()})
                    return ep

            return list(await asyncio.gather(*(one(g) for g in range(G))))

        groups = [g for g in await asyncio.gather(*(group(p, gr) for p, gr in batch)) if g]
        t_roll = time.perf_counter() - t0
        samples, sstats = build_samples([[(e.reward, e.decisions) for e in g] for g in groups],
                                        std_floor=float(cfg.get("adv_std_floor", 0.0)))
        t1 = time.perf_counter()
        upd = await asyncio.to_thread(update, controller, opt, samples, cfg)
        rec = {"iter": it, **rollout_metrics(groups), **sstats, "update": upd, "rollout_s": round(t_roll, 1),
               "update_s": round(time.perf_counter() - t1, 1)}
        log.write("metrics.jsonl", rec)
        if tracker is not None:
            tracker.log({k: v for k, v in rec.items() if k != "iter"}, prefix="train", step=it + 1)
            tracker.log_groups(groups, step=it + 1)
        print(json.dumps({k: rec[k] for k in ("iter", "reward_mean", "accuracy", "zero_adv_frac", "samples",
                                               "rollout_s", "action_freq")}), flush=True)
        if (it + 1) % int(cfg.get("save_every", 1)) == 0:
            controller.save_adapter(str(out_dir / f"adapter_iter{it + 1:04d}"))
            if tracker is not None:
                tracker.log_adapter(out_dir / f"adapter_iter{it + 1:04d}", iteration=it + 1)
    controller.save_adapter(str(out_dir / "adapter_final"))
    if tracker is not None:
        tracker.log_adapter(out_dir / "adapter_final", iteration=int(cfg.get("iterations", 1)), final=True)


class _Reference:
    """View of a controller that always scores with the adapter disabled (the frozen initial policy)."""

    def __init__(self, c):
        self.c = c
        self.tokenizer, self.lock = c.tokenizer, c.lock
        self.action_option_ids, self.ckpt_option_ids = c.action_option_ids, c.ckpt_option_ids

    def encode(self, text):
        return self.c.encode(text)

    def head_logits(self, prompts, option_ids, **kw):
        return self.c.head_logits(prompts, option_ids, grad=False, reference=True)


__all__ = ["train_multi_turn", "train_single_step", "update", "rollout_metrics", "greedy_eval", "Action"]
