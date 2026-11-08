"""Probe VERIFY discrimination: run the verifier on real mid-solution steps, clean vs. with one planted
wrong number. Reports detection rate (INCORRECT on planted) and false-alarm rate (INCORRECT on clean).

Usage: python scripts/probe_verifier.py --run results/runs/<stepwise run> [--n 20] [--step 2]
Dev data only (states come from a MATH-dev run).
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import random
import re
import sys
from collections import Counter

from egpc.actions_exec import verify_step
from egpc.budget import Budget
from egpc.executor.llm_client import ExecutorClient
from egpc.state import ReasoningState
from egpc.utils.config import load_config
from egpc.utils.logging import read_jsonl


def plant_error(text: str, rng: random.Random) -> str | None:
    nums = [m for m in re.finditer(r"(?<![\\\w])\d+(?:\.\d+)?", text)]
    if not nums:
        return None
    m = nums[-1]
    wrong = str(int(float(m.group())) + rng.choice([-3, -2, 2, 3, 7]))
    return text[:m.start()] + wrong + text[m.end():]


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--step", type=int, default=2, help="reasoning step index to check")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config("configs/methods/action_audit.yaml")
    client = ExecutorClient(cfg["executor"])
    rng = random.Random(args.seed)
    rows, out = [], []
    for rec in read_jsonl(f"{args.run}/predictions.jsonl"):
        st = ReasoningState.from_dict(rec["state"])
        steps = [s for s in st.path(0).steps if s.origin == "CONTINUE"]
        if len(steps) > args.step:
            rows.append((rec["id"], st))
        if len(rows) == args.n:
            break
    for pid, st in rows:
        for cond in ("clean", "planted"):
            s2 = copy.deepcopy(st)
            p = s2.path(0)
            p.steps = p.steps[: args.step + 1]
            p.finished, p.finish_reason = False, None
            s2.paths = [p]
            if cond == "planted":
                bad = plant_error(p.steps[-1].text, rng)
                if bad is None or bad == p.steps[-1].text:
                    continue
                p.steps[-1].text = bad
            meta = await verify_step(client, s2, 0, Budget(), seed=args.seed, cfg=cfg["method"]["actions"])
            out.append({"id": pid, "cond": cond, **{k: meta[k] for k in ("target", "verdict", "parse_ok", "reason")}})
            print(pid, cond, meta["verdict"], "|", meta["reason"][:90], flush=True)
    by = {c: Counter(o["verdict"] for o in out if o["cond"] == c) for c in ("clean", "planted")}
    n_c, n_p = sum(by["clean"].values()), sum(by["planted"].values())
    report = {"run": args.run, "step": args.step, "n_clean": n_c, "n_planted": n_p,
              "clean": dict(by["clean"]), "planted": dict(by["planted"]),
              "detection_rate": by["planted"]["INCORRECT"] / n_p if n_p else None,
              "false_alarm_rate": by["clean"]["INCORRECT"] / n_c if n_c else None,
              "parse_rate": sum(o["parse_ok"] for o in out) / len(out) if out else None}
    print(json.dumps(report, indent=1))
    with open("results/logs/probe_verifier.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
