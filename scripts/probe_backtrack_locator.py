"""Probe the BACKTRACK error locator (Jev noul scan) on real dev states with planted errors.

For each saved continue-only dev state with >= --length reasoning steps, keep the first `--length`
steps and plant one load-bearing error (the number after the last "=", same rule as
scripts/probe_verifier.py) in a random step j in [1, length-1]. Later steps are left unchanged.
`locate_error` (the exact code path used by BACKTRACK, mode=targeted) then returns the earliest step
it flags. The same prefix without the planted error is the clean condition. GPQA dev = clean only.

Reports: exact hit (= j), within-1, early (flags a clean step < j), late (> j), none (fallback);
clean NONE rate; Jev calls and cost per locate. Dev data only (select_items refuses test ids).

Usage: python scripts/probe_backtrack_locator.py [--n 50] [--length 5] [--threshold 0.15]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_verifier import plant_error  # noqa: E402

from egpc.actions_exec import locate_error  # noqa: E402
from egpc.controller.jev_client import JevClient  # noqa: E402
from egpc.state import ReasoningState, Step  # noqa: E402
from egpc.utils.config import ROOT, load_env_file, load_yaml  # noqa: E402
from egpc.utils.logging import read_jsonl  # noqa: E402

MATH_RUN = "results/runs/20261108-172531_stepwise_continue_only_math"
GPQA_RUN = "results/runs/20261108-231827_stepwise_continue_only_gpqa_dev"
OUT = ROOT / "results" / "logs" / "probe_backtrack"


def items(run: str, n: int, length: int, plant: bool, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for rec in read_jsonl(ROOT / run / "predictions.jsonl"):
        if "test" in rec["id"] or rec["id"].startswith(("math500", "gpqa_diamond", "aime")):
            raise SystemExit(f"refusing test item {rec['id']}: probe is dev-only")
        st = ReasoningState.from_dict(rec["state"])
        texts = [s.text for s in st.path(0).steps if s.origin == "CONTINUE"][:length]
        if len(texts) < length:
            continue
        j, planted = None, None
        if plant:
            order = list(range(1, length))
            rng.shuffle(order)
            for cand in order:
                planted = plant_error(texts[cand], rng)
                if planted is not None:
                    j = cand
                    break
            if j is None:
                continue
        out.append({"id": rec["id"], "question": st.question, "texts": texts, "j": j, "planted": planted})
        if len(out) == n:
            break
    return out


def build(item: dict, planted: bool) -> ReasoningState:
    texts = list(item["texts"])
    if planted:
        texts[item["j"]] = item["planted"]
    st = ReasoningState(problem_id=item["id"], question=item["question"], header="")
    st.path(0).steps = [Step(idx=i, text=t) for i, t in enumerate(texts)]
    return st


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--length", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    load_env_file()
    jev = JevClient(load_yaml("jev.yaml"))
    cfg = {"_jev_client": jev, "backtrack_jev_threshold": args.threshold, "backtrack_jev_concurrency": 4}
    math = items(MATH_RUN, args.n, args.length, True, args.seed)
    gpqa = items(GPQA_RUN, args.n, args.length, False, args.seed)
    sem = asyncio.Semaphore(4)

    async def one(item: dict, cond: str, ds: str) -> dict:
        st = build(item, cond == "planted")
        async with sem:
            loc = await locate_error(st, 0, cfg)
        errs = [c["error"] for c in st.backtrack_log if c["error"]]
        found = loc["target_k"] if loc["source"] == "jev" else None
        j = item["j"] if cond == "planted" else None
        if found is None:
            outcome = "none"
        elif j is None:
            outcome = "false_flag"
        else:
            outcome = "exact" if found == j else ("early" if found < j else "late")
        return {"id": item["id"], "dataset": ds, "cond": cond, "j": j, "found": found, "outcome": outcome,
                "p_correct": loc["p_correct"], "jev_calls": len(st.backtrack_log), "jev_errors": errs,
                "cost_usd": sum(c["cost_usd"] for c in st.backtrack_log)}

    async with jev:
        jobs = [one(it, c, "math_dev") for it in math for c in ("planted", "clean")]
        jobs += [one(it, "clean", "gpqa_dev") for it in gpqa]
        rows = await asyncio.gather(*jobs)

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"args": vars(args), "n_math": len(math), "n_gpqa": len(gpqa)}
    for ds, cond in (("math_dev", "planted"), ("math_dev", "clean"), ("gpqa_dev", "clean")):
        rs = [r for r in rows if r["dataset"] == ds and r["cond"] == cond]
        if not rs:
            continue
        c = Counter(r["outcome"] for r in rs)
        s = {k: round(v / len(rs), 3) for k, v in c.items()}
        if cond == "planted":
            s["within_1"] = round(sum(1 for r in rs if r["found"] is not None and abs(r["found"] - r["j"]) <= 1)
                                  / len(rs), 3)
        s["mean_jev_calls"] = round(sum(r["jev_calls"] for r in rs) / len(rs), 2)
        s["mean_cost_usd"] = sum(r["cost_usd"] for r in rs) / len(rs)
        s["jev_errors"] = sum(len(r["jev_errors"]) for r in rs)
        summary[f"{ds}/{cond}"] = s
        print(f"{ds}/{cond} (n={len(rs)}): {s}")
    (OUT / "locator.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(f"wrote {OUT / 'locator.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
