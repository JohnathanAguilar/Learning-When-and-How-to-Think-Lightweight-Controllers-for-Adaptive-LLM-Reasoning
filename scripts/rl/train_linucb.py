"""Train the matched LinUCB controller (B3, RL numbering) online on the RL training questions.

  python scripts/rl/train_linucb.py --per-dataset 150            # ~300 questions, one episode each
Each question runs one episode with UCB exploration (alpha from configs/rl_train.yaml `linucb`); when it ends,
every scored decision (x_t, a_t) is updated with the episode's terminal reward R (same reward as GRPO).
Output: results/rl/<stamp>_linucb/{config.json, rollouts.jsonl, linucb_final.npz}. Evaluate frozen with
  scripts/rl/run_dev_suite.sh configs/methods/rl/rl_b3_linucb.yaml dev --set controller.state=<npz>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, apply_override, executor_client, load_items, setup_env  # noqa: E402

from egpc.utils.config import load_config  # noqa: E402


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="configs/methods/rl/rl_b3_linucb.yaml")
    ap.add_argument("--train-config", default="configs/rl_train.yaml")
    ap.add_argument("--per-dataset", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    setup_env()
    import yaml

    from egpc.memory.retrieval import domain_for
    from egpc.rl.bandit import BanditPolicy, LinUCB, make_features
    from egpc.rl.rollout import run_episode, episode_seed
    from egpc.utils.config import CONFIG_DIR, _load

    tcfg = yaml.safe_load((ROOT / args.train_config).read_text())
    for kv in args.set:
        apply_override(tcfg, kv)
    cfg = load_config(args.method)
    method, ex = cfg["method"], cfg["executor"]
    base = _load(CONFIG_DIR / "base.yaml")
    items = []
    for k in tcfg["train_datasets"]:
        dom = domain_for(base["datasets"][k]["kind"])
        items += [(p, g, dom) for p, g in load_items([k], args.per_dataset, seed=int(tcfg.get("seed", 0)))]
    rng = random.Random(int(tcfg.get("seed", 0)))
    client, info = await executor_client(ex)
    out = ROOT / "results" / "rl" / f"{time.strftime('%Y%m%d-%H%M%S')}_linucb{('_' + args.tag) if args.tag else ''}"
    out.mkdir(parents=True)
    lc = tcfg.get("linucb") or {}
    feats = make_features(method.get("controller") or {})
    model = LinUCB(feats.dim, alpha=float(lc.get("alpha", 1.0)), reg=float(lc.get("reg", 1.0)))
    (out / "config.json").write_text(json.dumps({"method": method, "train": tcfg, "feature_dim": feats.dim,
                                                 "items": [p.id for p, _, _ in items], "argv": sys.argv},
                                                indent=2, default=str))
    sem = asyncio.Semaphore(int(tcfg.get("rollout_concurrency", 32)))
    done = 0

    async def one(p, grader, dom, pass_i):
        nonlocal done
        async with sem:
            rec: list = []
            seed = episode_seed(int(tcfg.get("seed", 0)) + pass_i, p.id, 0)
            ep = await run_episode(p, grader, client, json.loads(json.dumps(method)), seed,
                                   BanditPolicy(model, feats, dom, recorder=rec), [], tcfg["reward"])
            for x, a in rec:
                model.update(x, a, ep.reward)
            done += 1
            with open(out / "rollouts.jsonl", "a") as f:
                f.write(json.dumps({"pass": pass_i, **ep.summary(), "n_bandit_updates": len(rec),
                                    "bandit_actions": [a.value for _, a in rec]}, default=str) + "\n")
            if done % 25 == 0:
                print(f"[{done}] updates per action {dict(zip(['C', 'V', 'BT', 'BR', 'A'], model.n.tolist()))}",
                      flush=True)

    for pass_i in range(int(lc.get("passes", 1))):
        order = list(items)
        rng.shuffle(order)
        await asyncio.gather(*(one(p, g, d, pass_i) for p, g, d in order))
        model.save(out / f"linucb_pass{pass_i + 1}.npz", {"pass": pass_i + 1})
    model.save(out / "linucb_final.npz", {"items": len(items)})
    print(f"done: {out}/linucb_final.npz  updates per action {model.n.tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
