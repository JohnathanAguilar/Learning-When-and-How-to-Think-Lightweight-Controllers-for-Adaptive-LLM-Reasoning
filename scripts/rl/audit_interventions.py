"""Priority 1 audit of the frozen B2 v2 (Jev, no memory) interventions.

  python scripts/rl/audit_interventions.py memory     # decision-level audit of data/memory/memory_v1.jsonl
  python scripts/rl/audit_interventions.py trials --trials results/rl/<run>/paired_trials.jsonl
  python scripts/rl/audit_interventions.py trials --trials data/memory/trials_math.jsonl ...   # old 1-rollout set

`memory`: memory_v1 holds every Jev decision of the frozen B2 v2 runs on the 1,146 training-pool problems
(pass 1, 2026-11-26). Per domain: action frequencies, final accuracy when an action was used vs not, branch
oracle vs selected accuracy, selector rejections of a correct path, budget-forced answers. These are
observational (Jev chose when to act), NOT causal evidence. `trials`: paired rollouts from identical
prefixes (forced first action, frozen Jev afterwards) -> per-action success, paired differences with a
problem-clustered bootstrap CI, and tokens after the decision.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from egpc.utils.config import ROOT


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(x):
    return f"{100 * x:.1f}%"


def audit_memory(path: Path) -> str:
    recs = read(path)
    by_dom = defaultdict(list)
    for r in recs:
        by_dom[r["domain"]].append(r)
    lines = ["## B2 v2 decision audit (memory_v1, frozen v2, training-pool problems)", "",
             f"Source: `{path.relative_to(ROOT)}` ({len(recs)} Jev decisions). Observational: Jev chose when to act.", "",
             "| Domain | problems | decisions | CONTINUE | BRANCH | BACKTRACK | ANSWER | final acc | acc w/ BRANCH (n) | acc w/o BRANCH (n) | acc w/ BACKTRACK (n) | acc w/o BACKTRACK (n) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    branch_rows = []
    for dom in sorted(by_dom):
        rs = by_dom[dom]
        acts = Counter(r["action_taken"] for r in rs)
        n = len(rs)
        probs = defaultdict(list)
        for r in rs:
            probs[r["problem_id"]].append(r)
        final = {pid: v[0]["downstream_final_answer_correct"] for pid, v in probs.items()}
        used = {a: {pid for pid, v in probs.items() if any(x["action_taken"] == a for x in v)} for a in ("BRANCH", "BACKTRACK")}

        def acc(ids):
            return (mean(final[i] for i in ids), len(ids)) if ids else (float("nan"), 0)

        cells = []
        for a in ("BRANCH", "BACKTRACK"):
            w, wn = acc(used[a])
            wo, won = acc(set(final) - used[a])
            cells += [f"{pct(w)} ({wn})", f"{pct(wo)} ({won})"]
        lines.append(f"| {dom} | {len(probs)} | {n} | " + " | ".join(pct(acts[a] / n) for a in ("CONTINUE", "BRANCH", "BACKTRACK", "ANSWER"))
                     + f" | {pct(mean(final.values()))} | " + " | ".join(cells) + " |")
        # branch oracle vs selected: per problem, path correctness from the last record of each path
        n_b = oracle = sel = rejected = rescued = 0
        for pid in used["BRANCH"]:
            v = probs[pid]
            paths = {}
            for x in v:
                if x.get("downstream_path_correct") is not None:
                    paths[x["path"]] = x["downstream_path_correct"]
            if len(paths) < 2:
                continue
            n_b += 1
            any_ok = any(paths.values())
            oracle += any_ok
            sel += final[pid]
            rejected += any_ok and not final[pid]
            rescued += (not paths.get(0, False)) and final[pid]
        branch_rows.append(f"| {dom} | {n_b} | {pct(oracle / max(1, n_b))} | {pct(sel / max(1, n_b))} | {rejected} | {rescued} |")
    lines += ["", "Branched problems: oracle (any path correct) vs selected answer:", "",
              "| Domain | branched problems with both paths observed | oracle acc | selected acc | selector rejected a correct path | rescued (path 0 wrong, final right) |",
              "|---|---|---|---|---|---|"] + branch_rows
    return "\n".join(lines)


def boot_ci(pairs_by_problem: dict, n_boot: int = 2000, seed: int = 0):
    keys = list(pairs_by_problem)
    rng = random.Random(seed)
    est = mean(d for k in keys for d in pairs_by_problem[k])
    bs = []
    for _ in range(n_boot):
        sample = [d for k in (rng.choice(keys) for _ in keys) for d in pairs_by_problem[k]]
        bs.append(mean(sample))
    bs.sort()
    return est, bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot)]


def audit_trials(paths: list[Path]) -> str:
    rows = [r for p in paths for r in read(p) if not r.get("error")]
    out = [f"## Paired rollouts from identical prefixes ({', '.join(str(p) for p in paths)})", "",
           "Forced first action at a saved prefix, frozen Jev afterwards. Success = final answer correct.", "",
           "| Domain | prefixes | action | rollouts | success | tokens after decision |", "|---|---|---|---|---|---|"]
    by = defaultdict(lambda: defaultdict(list))         # (domain) -> (state, action) -> outcomes
    tok = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["domain"]][(r["state_id"], r["action"])].append(float(r["correct"]))
        tok[r["domain"]][r["action"]].append(r.get("tokens_from_state", 0))
    diffs = ["", "Paired differences vs CONTINUE (mean over prefixes of mean success; 95% CI, bootstrap over prefixes):", "",
             "| Domain | action | prefixes | diff vs CONTINUE | 95% CI |", "|---|---|---|---|---|"]
    for dom in sorted(by):
        cells = by[dom]
        states = {s for s, _ in cells}
        for a in ("CONTINUE", "BRANCH", "BACKTRACK", "VERIFY", "ANSWER"):
            outs = [x for (s, aa), v in cells.items() if aa == a for x in v]
            if outs:
                out.append(f"| {dom} | {len({s for s, aa in cells if aa == a})} | {a} | {len(outs)} | {pct(mean(outs))} | "
                           f"{mean(tok[dom][a]):.0f} |")
        for a in ("BRANCH", "BACKTRACK"):
            pairs = {s: [mean(cells[(s, a)]) - mean(cells[(s, "CONTINUE")])] for s in states
                     if (s, a) in cells and (s, "CONTINUE") in cells}
            if len(pairs) >= 3:
                est, lo, hi = boot_ci(pairs)
                diffs.append(f"| {dom} | {a} | {len(pairs)} | {100 * est:+.1f} pts | [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
    return "\n".join(out + diffs)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("memory")
    m.add_argument("--memory", default="data/memory/memory_v1.jsonl")
    m.add_argument("--out", default="results/logs/rl_pilot/audit_b2v2_memory.md")
    t = sub.add_parser("trials")
    t.add_argument("--trials", nargs="+", required=True)
    t.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.cmd == "memory":
        text = audit_memory(ROOT / args.memory)
    else:
        text = audit_trials([Path(p) for p in args.trials])
    if args.out:
        Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
