"""Paired action rollouts (priority 1): are BRANCH / BACKTRACK individually useful under frozen B2 v2?

For each sampled training question: run frozen B2 v2 (Jev) to just before its k-th path-0 decision
(k ~ U{0..max_k}, single path), snapshot, then for every eligible action in --actions run R rollouts that force
that first action and continue with frozen Jev. Same prefix for every action -> paired comparison.

  python scripts/rl/paired_trials.py --per-dataset 30 --rollouts 4      # 60 prefixes (MATH + Game24 train)
  python scripts/rl/audit_interventions.py trials --trials results/rl/<run>/paired_trials.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, executor_client, load_items, setup_env  # noqa: E402

from egpc.utils.config import load_config  # noqa: E402

SEED = 20261127


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="configs/methods/b2_jev_adaptive.yaml")
    ap.add_argument("--datasets", nargs="+", default=["math_rl_train", "game24_rl_train"])
    ap.add_argument("--per-dataset", type=int, default=30)
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--actions", nargs="+", default=["CONTINUE", "BRANCH", "BACKTRACK"])
    ap.add_argument("--max-k", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=24)
    args = ap.parse_args()
    setup_env()

    from egpc.actions import Action
    from egpc.executor.step_executor import make_policy
    from egpc.memory.retrieval import domain_for
    from egpc.methods.stepwise import run_stepwise
    from egpc.rl.trainer import first_then, start_state
    from egpc.utils.config import CONFIG_DIR, _load
    from egpc.utils.seeding import example_seed

    cfg = load_config(args.method)
    method, ex = cfg["method"], cfg["executor"]
    base = _load(CONFIG_DIR / "base.yaml")
    items = []
    for k in args.datasets:
        dom = domain_for(base["datasets"][k]["kind"])
        items += [(p, g, dom) for p, g in load_items([k], args.per_dataset, seed=SEED)]
    client, _ = await executor_client(ex)
    jev = make_policy(method)
    out = ROOT / "results" / "rl" / f"{time.strftime('%Y%m%d-%H%M%S')}_paired_trials_r{args.rollouts}"
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps({**vars(args), "method": method, "items": [p.id for p, _, _ in items]},
                                                indent=2, default=str))
    rng = random.Random(SEED)
    targets = {p.id: rng.randint(0, args.max_k) for p, _, _ in items}
    sem = asyncio.Semaphore(args.concurrency)
    n_done = 0

    def forced(action):
        async def pol(state, path_id, budget, eligible):
            state.controller_log.append({"path": path_id, "step": len(state.path(path_id).steps), "called": False,
                                         "choice": action.value, "forced_trial": True})
            return action
        return pol

    async def one_problem(p, grader, dom):
        nonlocal n_done
        async with sem:
            st, bd = await start_state(p, grader, client, method, jev, example_seed(SEED, f"{p.id}/prefix"),
                                       targets[p.id])
        if st is None:
            return
        from egpc.budget import eligible_actions

        elig = [a.value for a in eligible_actions(st, 0, bd)]
        prefix_tok = st.totals()["completion_tokens"]
        state_id = f"{p.id}/p0/s{len(st.path(0).steps)}"

        async def trial(action, r):
            async with sem:
                seed = example_seed(SEED, f"{p.id}/trial/{action}/{r}")
                rec = await run_stepwise(p, client, copy.deepcopy(method), seed, grader, state=copy.deepcopy(st),
                                         budget=copy.deepcopy(bd), policy=first_then(forced(Action(action)), jev))
            row = {"state_id": state_id, "problem_id": p.id, "domain": dom, "action": action, "rollout": r,
                   "seed": seed, "correct": bool(rec["correct"]), "pred": rec["pred"],
                   "tokens_from_state": rec["completion_tokens"] - prefix_tok, "n_paths": rec["n_paths"],
                   "policy_actions": rec["policy_actions"], "eligible": elig, "target_k": targets[p.id],
                   "n_prefix_steps": len(st.path(0).steps), "error": rec["error"]}
            with open(out / "paired_trials.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")

        await asyncio.gather(*(trial(a, r) for a in args.actions if a in elig for r in range(args.rollouts)))
        n_done += 1
        print(f"[{n_done}/{len(items)}] {state_id} eligible={elig}", flush=True)

    await asyncio.gather(*(one_problem(p, g, d) for p, g, d in items))
    print(f"done: {out}/paired_trials.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
