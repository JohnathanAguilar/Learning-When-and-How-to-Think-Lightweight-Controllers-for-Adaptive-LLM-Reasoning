"""Train the controller with GRPO against the frozen vLLM executor.

  # M (multi-turn, primary)
  python scripts/rl/train_grpo.py --mode multi --method configs/methods/rl/rl_m_grpo_multi.yaml
  # B6 (single-intervention)
  python scripts/rl/train_grpo.py --mode single --method configs/methods/rl/rl_b6_grpo_single.yaml
  # pilot: 48 questions (24 MATH + 24 Game24), G=4, 3 iterations of 16 questions
  python scripts/rl/train_grpo.py --mode multi --per-dataset 24 --set iterations=3 --tag pilot

Hyperparameters: configs/rl_train.yaml (override with --set key=value). Output: results/rl/<stamp>_<name>/
{config.json, rollouts.jsonl, metrics.jsonl, eval.jsonl, adapter_iterNNNN/, adapter_final/}.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, apply_override, executor_client, load_items, setup_env  # noqa: E402

from egpc.utils.config import load_config  # noqa: E402


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["multi", "single"], required=True)
    ap.add_argument("--method", default=None, help="default: rl_m_grpo_multi (multi) / rl_b6_grpo_single (single)")
    ap.add_argument("--train-config", default="configs/rl_train.yaml")
    ap.add_argument("--per-dataset", type=int, default=None, help="random subset of each training dataset")
    ap.add_argument("--eval-per-dataset", type=int, default=None, help="calibration subset per dataset")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--init-adapter", default=None, help="continue from an adapter (e.g. a B5 SFT warm start)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    setup_env()

    import yaml

    tcfg = yaml.safe_load((ROOT / args.train_config).read_text())
    for kv in args.set:
        apply_override(tcfg, kv)
    method_path = args.method or ("configs/methods/rl/rl_m_grpo_multi.yaml" if args.mode == "multi"
                                  else "configs/methods/rl/rl_b6_grpo_single.yaml")
    cfg = load_config(method_path)
    method, ex = cfg["method"], cfg["executor"]
    items = load_items(tcfg["train_datasets"], args.per_dataset, seed=int(tcfg.get("seed", 0)))
    eval_items = load_items(tcfg["cal_datasets"], args.eval_per_dataset, seed=1) if tcfg.get("cal_datasets") else None

    from egpc.rl.policy import HFController
    from egpc.rl.tracking import Tracker
    from egpc.rl.trainer import train_multi_turn, train_single_step

    client, info = await executor_client(ex)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / "results" / "rl" / f"{stamp}_{method['name']}_{args.mode}{('_' + args.tag) if args.tag else ''}"
    out.mkdir(parents=True)
    run_cfg = {"mode": args.mode, "method_path": method_path, "method": method, "executor": ex, "train": tcfg,
               "train_items": [p.id for p, _ in items], "eval_items": [p.id for p, _ in (eval_items or [])],
               "init_adapter": args.init_adapter, "server_models": info["models"], "argv": sys.argv}
    (out / "config.json").write_text(json.dumps(run_cfg, indent=2, default=str))
    tracker = Tracker.start(tcfg.get("wandb"), name=out.name, out_dir=out, tags=[args.mode, *([args.tag] if args.tag else [])],
                            config={**{k: v for k, v in run_cfg.items() if k not in ("train_items", "eval_items")},
                                    "n_train_items": len(items), "n_eval_items": len(eval_items or []),
                                    "train_datasets": tcfg["train_datasets"], "out_dir": str(out)})
    c = tcfg["controller"]
    controller = HFController(c["model"], adapter=args.init_adapter, lora=c.get("lora"), trainable=True)
    print(f"{args.mode}: {len(items)} training questions, G={tcfg['G']}, {tcfg['iterations']} iterations "
          f"x {tcfg['questions_per_iter']} questions -> {out}", flush=True)
    try:
        if args.mode == "multi":
            await train_multi_turn(controller, client, items, method, tcfg, out, eval_items=eval_items,
                                   tracker=tracker)
        else:
            await train_single_step(controller, client, items, method, tcfg, out, tracker=tracker)
    finally:
        tracker.finish(out)
    print(f"done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
