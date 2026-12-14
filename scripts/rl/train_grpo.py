"""Train the controller with GRPO against the frozen vLLM executor.

  # M (multi-turn, primary)
  python scripts/rl/train_grpo.py --mode multi --method configs/methods/rl/rl_m_grpo_multi.yaml
  # B6 (single-intervention)
  python scripts/rl/train_grpo.py --mode single --method configs/methods/rl/rl_b6_grpo_single.yaml
  # pilot: 48 questions (24 MATH + 24 Game24), G=4, 3 iterations of 16 questions
  python scripts/rl/train_grpo.py --mode multi --per-dataset 24 --set iterations=3 --tag pilot
  # Phase III grid cell (CS269 plan §5): named run, explicit executor / controller / seed
  python scripts/rl/train_grpo.py --mode multi --train-config configs/rl_train_phase3.yaml \
      --executor-model Qwen/Qwen3-14B-AWQ --controller-model Qwen/Qwen3-0.6B --seed 1 \
      --run-id rl_e14_c06_recipe_v2_trainseed01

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
    ap.add_argument("--executor-model", default=None, help="override executor.model (must match the served model)")
    ap.add_argument("--controller-model", default=None, help="override controller.model")
    ap.add_argument("--seed", type=int, default=None, help="training seed (question order + episode seeds)")
    ap.add_argument("--run-id", default=None, help="e.g. rl_e14_c06_recipe_v2_trainseed01; output results/rl/<run-id>")
    ap.add_argument("--out-dir", default=None, help="parent directory for --run-id (default results/rl)")
    ap.add_argument("--no-upload", action="store_true", help="skip the Hugging Face upload even if enabled")
    args = ap.parse_args()
    setup_env()

    import yaml

    tcfg = yaml.safe_load((ROOT / args.train_config).read_text())
    for kv in args.set:
        apply_override(tcfg, kv)
    if args.controller_model:
        tcfg.setdefault("controller", {})["model"] = args.controller_model
    if args.seed is not None:
        tcfg["seed"] = args.seed
    method_path = args.method or ("configs/methods/rl/rl_m_grpo_multi.yaml" if args.mode == "multi"
                                  else "configs/methods/rl/rl_b6_grpo_single.yaml")
    cfg = load_config(method_path)
    method, ex = cfg["method"], cfg["executor"]
    if args.executor_model:
        ex["model"] = args.executor_model
    out = run_dir(args, method)          # refuses to overwrite an existing run
    items = load_items(tcfg["train_datasets"], args.per_dataset, seed=int(tcfg.get("seed", 0)))
    eval_items = load_items(tcfg["cal_datasets"], args.eval_per_dataset, seed=1) if tcfg.get("cal_datasets") else None

    from egpc.rl.policy import HFController
    from egpc.rl.tracking import Tracker
    from egpc.rl.trainer import train_multi_turn, train_single_step

    client, info = await executor_client(ex)
    out.mkdir(parents=True)
    run_cfg = {"run_id": out.name, "mode": args.mode, "method_path": method_path, "method": method, "executor": ex,
               "train": tcfg, "train_items": [p.id for p, _ in items],
               "eval_items": [p.id for p, _ in (eval_items or [])], "init_adapter": args.init_adapter,
               "server_models": info["models"], "argv": sys.argv}
    (out / "config.json").write_text(json.dumps(run_cfg, indent=2, default=str))
    tracker = Tracker.start(tcfg.get("wandb"), name=out.name, out_dir=out, tags=[args.mode, *([args.tag] if args.tag else [])],
                            config={**{k: v for k, v in run_cfg.items() if k not in ("train_items", "eval_items")},
                                    "n_train_items": len(items), "n_eval_items": len(eval_items or []),
                                    "train_datasets": tcfg["train_datasets"], "out_dir": str(out)})
    c = tcfg["controller"]
    controller = HFController(c["model"], adapter=args.init_adapter, lora=c.get("lora"), trainable=True)
    n_trainable = sum(p.numel() for p in controller.model.parameters() if p.requires_grad)
    tracker.summary(trainable_params=n_trainable)
    print(f"{args.mode}: {len(items)} training questions, G={tcfg['G']}, {tcfg['iterations']} iterations "
          f"x {tcfg['questions_per_iter']} questions, executor {ex['model']}, controller {c['model']} "
          f"({n_trainable:,} trainable) -> {out}", flush=True)
    row = {"run_id": out.name, "out_dir": str(out), "config_sha1": config_hash(run_cfg),
           "executor": ex["model"], "controller": c["model"], "seed": tcfg.get("seed"), "tag": args.tag,
           "trainable_params": n_trainable, "start": time.strftime("%Y-%m-%dT%H:%M:%S"), "wandb": tracker.url}
    t0 = time.time()
    status = "failed"
    try:
        if args.mode == "multi":
            await train_multi_turn(controller, client, items, method, tcfg, out, eval_items=eval_items,
                                   tracker=tracker)
        else:
            await train_single_step(controller, client, items, method, tcfg, out, tracker=tracker)
        status = "done"
        hf = tcfg.get("hf_upload") or {}
        if hf.get("enabled") and not args.no_upload:
            from egpc.rl.hf_upload import upload_run

            try:
                row["hf_url"] = upload_run(out, out.name, namespace=hf.get("namespace"),
                                           private=bool(hf.get("private", True)), wandb_url=tracker.url)
                tracker.summary(hf_url=row["hf_url"])
                print(f"uploaded: {row['hf_url']}", flush=True)
            except Exception as e:  # noqa: BLE001 - the run itself succeeded; retry with scripts/rl/upload_hf.py
                row["hf_error"] = repr(e)
                print(f"HF upload failed (retry with scripts/rl/upload_hf.py): {e!r}", flush=True)
    finally:
        tracker.finish(out)
        sel = json.loads((out / "selection.json").read_text()) if (out / "selection.json").exists() else {}
        row.update(status=status, end=time.strftime("%Y-%m-%dT%H:%M:%S"), wall_h=round((time.time() - t0) / 3600, 3),
                   best=sel.get("best"), last_iter=sel.get("last_iter"))
        with open(out.parent / "run_manifest.jsonl", "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
    print(f"done: {out}")
    return 0


def run_dir(args, method) -> Path:
    if args.run_id:
        parent = Path(args.out_dir) if args.out_dir else ROOT / "results" / "rl"
        out = parent / args.run_id
        if out.exists():
            raise SystemExit(f"{out} exists: refusing to overwrite a run (pick a new --run-id)")
        return out
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return ROOT / "results" / "rl" / f"{stamp}_{method['name']}_{args.mode}{('_' + args.tag) if args.tag else ''}"


def config_hash(run_cfg: dict) -> str:
    import hashlib

    keep = {k: v for k, v in run_cfg.items() if k not in ("argv", "run_id")}
    return hashlib.sha1(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:12]


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
