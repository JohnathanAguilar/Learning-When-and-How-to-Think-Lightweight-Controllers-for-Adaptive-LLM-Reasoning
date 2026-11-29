"""Run a sequential CoT baseline (B0a native thinking / B0b prompted) on a dev manifest.

Usage:
  python scripts/run_baseline.py --method configs/methods/b0b_prompted_cot.yaml --dataset gsm8k
  python scripts/run_baseline.py --method configs/methods/b0b_prompted_cot.yaml --dataset math --max-tokens 4096
Requires the executor server (scripts/serve_vllm.sh). Datasets/manifests: configs/base.yaml `datasets:`.
"""

from __future__ import annotations

import argparse
import asyncio
import platform
import sys
import time

from egpc.data import load_problems, select
from egpc.data.splits import load_manifest
from egpc.evaluation.cost_tracker import gpu_cost_usd
from egpc.evaluation.metrics import summarize
from egpc.executor.llm_client import ExecutorClient
from egpc.methods.standard_cot import run_cot
from egpc.methods.stepwise import run_stepwise
from egpc.controller.jev_controller import get_retriever, memory_mode
from egpc.memory.retrieval import domain_for
from egpc.selection.math_grader import grader_for
from egpc.utils.config import load_config
from egpc.utils.logging import append_jsonl, make_run_dir, write_json
from egpc.utils.seeding import example_seed, set_global_seed

METHODS = {"native_cot": run_cot, "prompted_cot": run_cot, "stepwise": run_stepwise}


def apply_override(method: dict, kv: str) -> None:
    import yaml

    key, _, value = kv.partition("=")
    *path, last = key.split(".")
    node = method
    for k in path:
        node = node.setdefault(k, {})
    node[last] = yaml.safe_load(value)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, help="path to a configs/methods/*.yaml")
    ap.add_argument("--dataset", default=None, help="key in base.yaml datasets (default: base.yaml dataset)")
    ap.add_argument("--ids", default=None, help="split manifest name/path (default: the dataset's ids)")
    ap.add_argument("--limit", type=int, default=None, help="max questions from the manifest")
    ap.add_argument("--max-tokens", type=int, default=None, help="override executor max_tokens")
    ap.add_argument("--path-tokens", type=int, default=None,
                    help="per-path generation budget (B0: max_tokens; stepwise: max_path_tokens, total scaled)")
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a method key (dotted, YAML value), e.g. controller.adapter=results/rl/x/adapter_final")
    ap.add_argument("--tag", default=None, help="suffix for the run directory name")
    ap.add_argument("--executor-model", default=None, help="override the executor model (e.g. Qwen/Qwen3-14B-AWQ)")
    ap.add_argument("--results-dir", default=None, help="override base.yaml results_dir")
    args = ap.parse_args()

    cfg = load_config(args.method)
    base, ex, method = cfg["base"], cfg["executor"], cfg["method"]
    for kv in args.set:
        apply_override(method, kv)
    if args.limit is not None:
        base["limit"] = args.limit
    if args.max_tokens:
        ex["max_tokens"] = args.max_tokens
    if args.path_tokens:
        n = args.path_tokens
        ex["max_tokens"] = n
        b = method.get("budget")
        if b:
            per_path = b.get("max_path_tokens") or b["max_completion_tokens"]
            b["max_completion_tokens"] = int(b["max_completion_tokens"] * n / per_path)
            if b.get("max_path_tokens"):
                b["max_path_tokens"] = n
    if args.seed is not None:
        base["seed"] = args.seed
    if args.executor_model:
        ex["model"] = args.executor_model
    if args.results_dir:
        base["results_dir"] = args.results_dir
    if args.concurrency:
        ex["concurrency"] = args.concurrency
    seed = base["seed"]
    set_global_seed(seed)
    run_fn = METHODS[method["method"]]

    dkey = args.dataset or base["dataset"]
    d = dict(base["datasets"][dkey])
    if args.ids:
        d["ids"] = args.ids
    manifest = load_manifest(d["ids"]) if d.get("ids") else None
    if manifest and manifest["split"] != d["split"]:
        print(f"manifest split {manifest['split']} != dataset split {d['split']}", file=sys.stderr)
        return 1
    problems = select(load_problems(d, base["cache_dir"]), base.get("limit"), base.get("sample", "first"),
                      seed, ids=manifest["ids"] if manifest else None)
    grader = grader_for(d["kind"])
    ctrl = method.get("controller") or {}
    if method.get("policy") == "linucb":
        ctrl["domain"] = ctrl.get("domain") or domain_for(d["kind"])
    if memory_mode(ctrl):
        # B3 / M / random memory: retrieve only from this dataset's domain of the training-only memory
        ctrl["domain"] = ctrl.get("domain") or domain_for(d["kind"])
        # load the index and encoder once up front so the one-time load isn't charged to the first problems
        get_retriever(memory_mode(ctrl), ctrl.get("retrieval_config", "configs/retrieval.yaml")).encoder.encode(["warm-up"])

    client = ExecutorClient(ex)
    info = await client.server_info()
    if ex["model"] not in info["models"]:
        print(f"Executor serves {info['models']}, config expects {ex['model']}", file=sys.stderr)
        return 1

    run_dir = make_run_dir(base["results_dir"], f"{method['name']}_{dkey}" + (f"_{args.tag}" if args.tag else ""))
    pred_path = run_dir / "predictions.jsonl"
    write_json(run_dir / "config.json", {**cfg, "dataset_key": dkey, "dataset_resolved": d,
                                         "manifest": {k: v for k, v in (manifest or {}).items() if k != "ids"},
                                         "problem_ids": [p.id for p in problems], "grader": grader.name,
                                         "argv": sys.argv, "python": platform.python_version(),
                                         "server_models": info["models"]})
    print(f"Running {method['name']} on {len(problems)} {dkey}/{d['split']} questions -> {run_dir}")

    sem = asyncio.Semaphore(ex["concurrency"])
    records: list[dict] = []

    async def one(p):
        async with sem:
            rec = await run_fn(p, client, method, example_seed(seed, p.id), grader)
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
        "policy": method.get("policy"),
        "dataset": dkey,
        "split": d["split"],
        "manifest": d.get("ids"),
        "max_tokens": ex["max_tokens"],
        "seed": seed,
        "wall_clock_s": round(wall, 2),
        "concurrency": ex["concurrency"],
        "gpu_hourly_usd": base.get("gpu_hourly_usd", 0.0),
        "gpu_cost_usd_est": gpu_cost_usd(wall, base.get("gpu_hourly_usd", 0.0)),
    })
    write_json(run_dir / "summary.json", summary)
    lo, hi = summary["accuracy_wilson95"]
    print(f"\naccuracy {summary['n_correct']}/{summary['n']} = {summary['accuracy']:.3f} [{lo:.3f}, {hi:.3f}] | "
          f"truncated {summary['n_truncated']} | errors {summary['n_errors']} | "
          f"mean completion tokens {summary['completion_tokens_mean']:.0f} | wall {wall:.1f}s")
    print(f"results: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
