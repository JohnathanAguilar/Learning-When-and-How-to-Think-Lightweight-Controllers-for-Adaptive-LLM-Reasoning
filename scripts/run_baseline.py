"""Run a sequential baseline (currently B0a: native thinking-mode CoT) on GSM8K.

Usage:
  python scripts/run_baseline.py --method configs/methods/b0a_native_cot.yaml --limit 50
Requires the executor server (scripts/serve_vllm.sh) to be running.
"""

from __future__ import annotations

import argparse
import asyncio
import platform
import sys
import time

from egpc.data.gsm8k import load_gsm8k, select
from egpc.evaluation.cost_tracker import gpu_cost_usd
from egpc.evaluation.metrics import summarize
from egpc.executor.llm_client import ExecutorClient
from egpc.methods.standard_cot import run_native_cot
from egpc.utils.config import load_config
from egpc.utils.logging import append_jsonl, make_run_dir, write_json
from egpc.utils.seeding import example_seed, set_global_seed

METHODS = {"native_cot": run_native_cot}


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, help="path to a configs/methods/*.yaml")
    ap.add_argument("--limit", type=int, default=None, help="number of questions (default: base.yaml)")
    ap.add_argument("--split", default=None)
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.method)
    base, ex, method = cfg["base"], cfg["executor"], cfg["method"]
    if args.limit is not None:
        base["dataset"]["limit"] = args.limit
    if args.split:
        base["dataset"]["split"] = args.split
    if args.seed is not None:
        base["seed"] = args.seed
    if args.concurrency:
        ex["concurrency"] = args.concurrency
    seed = base["seed"]
    set_global_seed(seed)
    run_fn = METHODS[method["method"]]

    d = base["dataset"]
    problems = select(load_gsm8k(d["split"], d["name"], d["config"], d["cache_dir"]),
                      d["limit"], d.get("sample", "first"), seed)

    client = ExecutorClient(ex)
    info = await client.server_info()
    if ex["model"] not in info["models"]:
        print(f"Executor serves {info['models']}, config expects {ex['model']}", file=sys.stderr)
        return 1

    run_dir = make_run_dir(base["results_dir"], method["name"])
    pred_path = run_dir / "predictions.jsonl"
    write_json(run_dir / "config.json", {**cfg, "argv": sys.argv, "python": platform.python_version(),
                                         "server_models": info["models"]})
    print(f"Running {method['name']} on {len(problems)} {d['split']} questions -> {run_dir}")

    sem = asyncio.Semaphore(ex["concurrency"])
    records: list[dict] = []

    async def one(p):
        async with sem:
            rec = await run_fn(p, client, method, example_seed(seed, p.id))
        append_jsonl(pred_path, rec)
        records.append(rec)
        print(f"[{len(records)}/{len(problems)}] {p.id} pred={rec['pred']} gold={rec['gold']} "
              f"{'OK' if rec['correct'] else 'X'} tok={rec['completion_tokens']} "
              f"{'TRUNC ' if rec['truncated'] else ''}{'ERR ' + rec['error'] if rec['error'] else ''}",
              flush=True)

    t0 = time.perf_counter()
    await asyncio.gather(*(one(p) for p in problems))
    wall = time.perf_counter() - t0

    records.sort(key=lambda r: r["id"])
    summary = summarize(records)
    summary.update({
        "method": method["name"],
        "model": ex["model"],
        "enable_thinking": ex["enable_thinking"],
        "split": d["split"],
        "seed": seed,
        "wall_clock_s": round(wall, 2),
        "concurrency": ex["concurrency"],
        "gpu_hourly_usd": base.get("gpu_hourly_usd", 0.0),
        "gpu_cost_usd_est": gpu_cost_usd(wall, base.get("gpu_hourly_usd", 0.0)),
    })
    write_json(run_dir / "summary.json", summary)
    print(f"\naccuracy {summary['n_correct']}/{summary['n']} = {summary['accuracy']:.3f} | "
          f"truncated {summary['n_truncated']} | errors {summary['n_errors']} | "
          f"mean completion tokens {summary['completion_tokens_mean']:.0f} | wall {wall:.1f}s")
    print(f"results: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
