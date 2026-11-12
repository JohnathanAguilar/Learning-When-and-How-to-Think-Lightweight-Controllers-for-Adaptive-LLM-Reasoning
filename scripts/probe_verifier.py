"""Probe VERIFY discrimination on real dev states (pre-freeze verifier selection).

For each state, the checker verifies reasoning step `--step` on (a) the clean prefix and, with
`--cond both`, (b) the same prefix with the number right after the LAST "=" of that step changed
(a load-bearing error). Reports detection (INCORRECT on planted), false alarm (INCORRECT on clean),
parse rate and mean checker tokens. Dev data only.

Usage:
  python scripts/probe_verifier.py --run results/runs/<stepwise MATH-dev run> --mode recompute --n 50
  python scripts/probe_verifier.py --run results/runs/<stepwise gpqa_dev run> --mode v0 --cond clean --n 50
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
from pathlib import Path

from egpc.actions_exec import verify_step
from egpc.budget import Budget
from egpc.executor.llm_client import ExecutorClient
from egpc.state import ReasoningState
from egpc.utils.config import ROOT, load_config
from egpc.utils.logging import read_jsonl

_RESULT = re.compile(r"=\s*\$?\s*(-?\d+(?:\.\d+)?)")


def plant_error(text: str, rng: random.Random) -> str | None:
    """Change the number right after the last '=' (the step's computed result)."""
    hits = list(_RESULT.finditer(text))
    if not hits:
        return None
    m = hits[-1]
    old = m.group(1)
    val = float(old)
    delta = rng.choice([-3, -2, 2, 3, 7]) if val == int(val) else rng.choice([-1.5, 0.5, 2.5])
    new = str(int(val + delta)) if val == int(val) else f"{val + delta:g}"
    return text[:m.start(1)] + new + text[m.end(1):]


def select_items(run: str, step: int, n: int, cond: str, seed: int) -> list[tuple[str, ReasoningState, str | None]]:
    """Deterministic probe items: (problem id, state, planted step text or None). Dev runs only."""
    rng = random.Random(seed)
    items = []
    for rec in read_jsonl(f"{run}/predictions.jsonl"):
        if "test" in rec["id"] or rec["id"].startswith(("math500", "gpqa_diamond", "aime")):
            raise SystemExit(f"refusing test item {rec['id']}: probe is dev-only")
        st = ReasoningState.from_dict(rec["state"])
        steps = [s for s in st.path(0).steps if s.origin == "CONTINUE"]
        if len(steps) <= step:
            continue
        planted = plant_error(steps[step].text, rng) if cond == "both" else None
        if cond == "both" and planted is None:
            continue
        items.append((rec["id"], st, planted))
        if len(items) == n:
            break
    return items


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--mode", default="v0", choices=["v0", "recompute", "recompute_thinking"])
    ap.add_argument("--cond", default="both", choices=["both", "clean"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--step", type=int, default=2, help="reasoning step index to check")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    cfg = load_config("configs/methods/action_audit.yaml")
    client = ExecutorClient(cfg["executor"])
    actions_cfg = {**cfg["method"]["actions"], "verify_mode": args.mode}
    actions_cfg.pop("verify_max_tokens", None)               # use the mode's default limit
    items = select_items(args.run, args.step, args.n, args.cond, args.seed)

    sem = asyncio.Semaphore(args.concurrency)

    async def check(pid: str, st: ReasoningState, planted: str | None, cond: str) -> dict:
        s2 = copy.deepcopy(st)
        p = s2.path(0)
        p.steps = p.steps[: args.step + 1]
        p.finished, p.finish_reason = False, None
        s2.paths = [p]
        if cond == "planted":
            p.steps[-1].text = planted
        async with sem:
            meta = await verify_step(client, s2, 0, Budget(), seed=args.seed, cfg=actions_cfg)
        return {"id": pid, "cond": cond, **{k: meta[k] for k in ("target", "verdict", "parse_ok", "reason",
                                                                   "verifier_tokens", "mode")}}

    jobs = [check(pid, st, pl, "clean") for pid, st, pl in items]
    if args.cond == "both":
        jobs += [check(pid, st, pl, "planted") for pid, st, pl in items]
    out = await asyncio.gather(*jobs)
    by = {c: Counter(o["verdict"] for o in out if o["cond"] == c) for c in ("clean", "planted")}
    n_c, n_p = sum(by["clean"].values()), sum(by["planted"].values())
    det = by["planted"]["INCORRECT"] / n_p if n_p else None
    fa = by["clean"]["INCORRECT"] / n_c if n_c else None
    report = {"run": args.run, "mode": args.mode, "cond": args.cond, "step": args.step, "label": args.label,
              "n_states": len(items), "clean": dict(by["clean"]), "planted": dict(by["planted"]),
              "detection_rate": det, "false_alarm_rate": fa,
              "youden_j": (det - fa) if det is not None and fa is not None else None,
              "parse_rate": sum(o["parse_ok"] for o in out) / len(out),
              "mean_checker_tokens": sum(o["verifier_tokens"] for o in out) / len(out)}
    print(json.dumps(report, indent=1))
    tag = f"{args.label or Path(args.run).name}_{args.mode}_{args.cond}"
    outdir = ROOT / "results" / "logs" / "probe_verifier"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{tag}.json").write_text(json.dumps({"report": report, "items": out}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
