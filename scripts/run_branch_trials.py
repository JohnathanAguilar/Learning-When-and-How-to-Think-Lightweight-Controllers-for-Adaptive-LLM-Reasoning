"""Paired action trials from saved training prefixes (plan §3.3; src/egpc/memory/branch_trials.py).

  # 1. fix the prefixes first (write-once), then 2. run every eligible trial action from each of them
  python scripts/run_branch_trials.py select --transitions data/memory/transitions_math.jsonl --n 90
  python scripts/run_branch_trials.py run --prefixes data/memory/trial_prefixes_math.json
  # extra CONTINUE-vs-BRANCH evidence on problems not used before (branch-gate method G)
  python scripts/run_branch_trials.py select --transitions data/memory/transitions_math.jsonl --n 300 \
      --exclude data/memory/trial_prefixes_math.json --out data/memory/trial_prefixes_math_cb.json
  python scripts/run_branch_trials.py run --prefixes data/memory/trial_prefixes_math_cb.json \
      --actions CONTINUE BRANCH --rollouts 2 --out data/memory/trials_math_cb.jsonl

`run` appends one line per rollout to data/memory/trials_<domain>.jsonl (full run records go to
trials_<domain>.records.jsonl for auditing) and skips (state_id, action, rollout) already present, so an
interrupted run resumes. Needs the executor server and JEV_API_KEY (later decisions use frozen Jev).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from egpc.data.gsm8k import Problem
from egpc.executor.llm_client import ExecutorClient
from egpc.memory.branch_trials import (TRIAL_ACTIONS, TrialError, forced_first, rebuild, select_prefixes,
                                       trial_actions, trial_seed)
from egpc.memory.schema import MemoryRecord
from egpc.methods.stepwise import run_stepwise
from egpc.executor.step_executor import make_policy
from egpc.selection.math_grader import grader_for
from egpc.utils.config import ROOT, load_config, load_env_file
from egpc.utils.logging import append_jsonl, read_jsonl

MEMORY_DIR = ROOT / "data" / "memory"
SEED = 20261126


def cmd_select(args) -> int:
    records = [MemoryRecord.from_dict(r) for r in read_jsonl(Path(args.transitions))]
    domain = records[0].domain
    excl = {sid.split("/")[0] for f in args.exclude for sid in json.loads(Path(f).read_text())["state_ids"]}
    chosen = select_prefixes(records, args.n, args.seed, exclude_problem_ids=excl)
    out = Path(args.out or MEMORY_DIR / f"trial_prefixes_{domain}.json")
    if out.exists():
        print(f"{out} exists; prefix selections are write-once", file=sys.stderr)
        return 1
    out.write_text(json.dumps({"domain": domain, "transitions": args.transitions, "seed": args.seed,
                               "excluded_selections": args.exclude, "n_excluded_problems": len(excl),
                               "n": len(chosen), "state_ids": [r.state_id for r in chosen]}, indent=1))
    solved = sum(r.downstream_final_answer_correct for r in chosen)
    print(f"wrote {out}: {len(chosen)} prefixes ({solved} from solved problems)")
    return 0


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def _problem(pred: dict, kind: str) -> Problem:
    meta = {k: pred[k] for k in ("numbers",) if k in pred}
    return Problem(id=pred["id"], question=pred["question"], gold=str(pred["gold"]), gold_solution="", meta=meta)


async def cmd_run(args) -> int:
    sel = json.loads(Path(args.prefixes).read_text())
    domain = sel["domain"]
    mems = {r["state_id"]: MemoryRecord.from_dict(r) for r in read_jsonl(ROOT / sel["transitions"])
            if r["state_id"] in set(sel["state_ids"])}
    cfg = load_config(args.method)
    ex, method = cfg["executor"], cfg["method"]
    version = (method.get("frozen_actions") or {}).get("version")
    if any(m.actions_frozen_version != version for m in mems.values()):
        print(f"memory records were generated under a different frozen version than {version}", file=sys.stderr)
        return 1
    preds, kinds = {}, {}
    for run in sorted({m.source_run for m in mems.values()}):
        rcfg = json.loads((ROOT / run / "config.json").read_text())
        for p in read_jsonl(ROOT / run / "predictions.jsonl"):
            preds[p["id"]] = p
            kinds[p["id"]] = rcfg["dataset_resolved"]["kind"]
    out = Path(args.out or MEMORY_DIR / f"trials_{domain}.jsonl")
    full = out.with_suffix(".records.jsonl")
    done = {(t["state_id"], t["action"], t["rollout"]) for t in read_jsonl(out)} if out.exists() else set()
    jobs = [(m, a, r) for sid in sel["state_ids"] for m in [mems[sid]]
            for a in trial_actions(m, args.actions) for r in range(args.rollouts) if (sid, a, r) not in done]
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"{len(jobs)} trials to run ({len(done)} already done) -> {out}")
    client = ExecutorClient(ex)
    info = await client.server_info()
    if ex["model"] not in info["models"]:
        print(f"Executor serves {info['models']}, config expects {ex['model']}", file=sys.stderr)
        return 1
    sem = asyncio.Semaphore(ex["concurrency"])
    n_done = 0

    async def one(mem: MemoryRecord, action: str, r: int):
        nonlocal n_done
        pred = preds[mem.problem_id]
        grader = grader_for(kinds[mem.problem_id])
        async with sem:
            state, budget, fid = rebuild(pred, mem, method)
            policy = forced_first(action, make_policy(method))
            seed = trial_seed(SEED, mem, action, r)
            rec = await run_stepwise(_problem(pred, kinds[mem.problem_id]), client, method, seed, grader,
                                     state=state, budget=budget, policy=policy)
        line = {"state_id": mem.state_id, "problem_id": mem.problem_id, "domain": domain, "action": action,
                "rollout": r, "seed": seed, "correct": rec["correct"], "pred": rec["pred"],
                "tokens_from_state": rec["completion_tokens"], "n_paths": rec["n_paths"],
                "policy_actions": rec["policy_actions"], "backtracks": len(rec["backtracks"]),
                "finish_reason": rec["finish_reason"], "jev_calls": rec["jev_calls"],
                "jev_cost_usd": rec["jev_cost_usd"], "latency_s": rec["latency_s"], "error": rec["error"],
                "original_action": mem.action_taken, "original_final_correct": mem.downstream_final_answer_correct,
                "actions_frozen_version": version, "trial_run": _rel(out), **fid}
        if rec["error"] is None:
            append_jsonl(out, line)                 # errored rollouts are retried on the next invocation
        append_jsonl(full, {**line, "record": rec})
        n_done += 1
        print(f"[{n_done}/{len(jobs)}] {mem.state_id} {action}#{r} {'OK' if rec['correct'] else 'X'} "
              f"tok={rec['completion_tokens']} (orig {mem.action_taken} "
              f"{'OK' if mem.downstream_final_answer_correct else 'X'}){' ERR ' + rec['error'] if rec['error'] else ''}",
              flush=True)

    try:
        await asyncio.gather(*(one(*j) for j in jobs))
    except TrialError as exc:
        print(f"trial setup failed: {exc}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    load_env_file()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--transitions", required=True)
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--out", default=None)
    s.add_argument("--exclude", nargs="*", default=[], help="earlier prefix selections whose problems to skip")
    r = sub.add_parser("run")
    r.add_argument("--prefixes", required=True)
    r.add_argument("--method", default="configs/methods/b2_jev_adaptive.yaml")
    r.add_argument("--actions", nargs="+", default=list(TRIAL_ACTIONS))
    r.add_argument("--rollouts", type=int, default=1)
    r.add_argument("--limit", type=int, default=None, help="run at most this many trials (smoke tests)")
    r.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.cmd == "select":
        return cmd_select(args)
    return asyncio.run(cmd_run(args))


if __name__ == "__main__":
    sys.exit(main())
