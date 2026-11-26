"""Build the experience memory (JSONL) from on-policy runs and paired trials.

  # 1. transitions: one record per Jev decision from frozen-B2 runs on a *_memory manifest
  python scripts/build_memory.py transitions --domain math --runs results/runs/<ts>_b2_jev_adaptive_math_memory
  # 2. merge: attach paired trials (scripts/run_branch_trials.py) and concatenate all domains
  python scripts/build_memory.py merge --out data/memory/memory_v1.jsonl \
      --transitions data/memory/transitions_{math,gpqa,game24}.jsonl --trials data/memory/trials_*.jsonl

Outputs are write-once (like split manifests): an existing file is never overwritten; use a new name.
Every run must be train-split, on a *_memory manifest, under the CURRENT frozen action version, and its
problems must pass the leakage check against all dev and test manifests.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from egpc.data.gsm8k import Problem
from egpc.data.leakage import check_disjoint
from egpc.memory.schema import MEMORY_SCHEMA_VERSION, MemoryRecord
from egpc.memory.trajectory_builder import run_meta_from_config, transitions_from_prediction
from egpc.utils.config import FROZEN_ACTIONS, ROOT, _load, load_env_file
from egpc.utils.logging import read_jsonl, write_json

MEMORY_DIR = ROOT / "data" / "memory"


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def _fresh(path: Path) -> Path:
    if path.exists():
        raise FileExistsError(f"{path} exists; memory files are write-once — choose a new name")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _write_jsonl(path: Path, records: list[MemoryRecord]) -> None:
    with open(_fresh(path), "w") as f:
        for r in records:
            f.write(r.to_json() + "\n")


def summarize(records: list[MemoryRecord]) -> dict:
    by_action = defaultdict(Counter)
    for r in records:
        by_action[r.action_taken]["n"] += 1
        by_action[r.action_taken]["final_correct"] += int(r.downstream_final_answer_correct)
        by_action[r.action_taken]["paired"] += int(r.action_outcome_source == "paired_rollouts")
    return {"n_records": len(records), "n_problems": len({r.problem_id for r in records}),
            "problem_accuracy": _acc(records), "by_action": {k: dict(v) for k, v in sorted(by_action.items())},
            "by_domain": dict(Counter(r.domain for r in records))}


def _acc(records: list[MemoryRecord]) -> float | None:
    per = {r.problem_id: r.downstream_final_answer_correct for r in records}
    return round(sum(per.values()) / len(per), 4) if per else None


def cmd_transitions(args) -> int:
    frozen_version = _load(FROZEN_ACTIONS).get("_version")
    records: list[MemoryRecord] = []
    problems: dict[str, Problem] = {}
    sources, n_preds, n_errors = [], 0, 0
    for run in args.runs:
        run = Path(run)
        cfg = json.loads((run / "config.json").read_text())
        d, man = cfg.get("dataset_resolved") or {}, cfg.get("manifest") or {}
        if d.get("split") != "train" or not str(man.get("name", "")).endswith("_memory"):
            print(f"{run}: not a train *_memory run (split={d.get('split')}, manifest={man.get('name')})", file=sys.stderr)
            return 1
        meta = run_meta_from_config(cfg, _rel(run))
        if meta["actions_frozen_version"] != frozen_version and not args.allow_version_mismatch:
            print(f"{run}: actions_frozen {meta['actions_frozen_version']} != current {frozen_version}", file=sys.stderr)
            return 1
        sources.append({"run": _rel(run), **meta})
        for rec in read_jsonl(run / "predictions.jsonl"):
            n_preds += 1
            if rec.get("error"):
                n_errors += 1         # executor error: the trace is incomplete, keep it out of memory
                continue
            problems[rec["id"]] = Problem(id=rec["id"], question=rec["question"], gold=str(rec["gold"]),
                                          gold_solution="", meta={k: rec[k] for k in ("numbers",) if k in rec})
            records += transitions_from_prediction(rec, args.domain, meta)
    counts = check_disjoint(problems.values())            # raises on leakage
    ids = [r.record_id for r in records]
    if len(set(ids)) != len(ids):
        print("duplicate state ids (same problem in two runs?)", file=sys.stderr)
        return 1
    out = Path(args.out or MEMORY_DIR / f"transitions_{args.domain}.jsonl")
    _write_jsonl(out, records)
    write_json(_fresh(out.with_suffix(".meta.json")),
               {"schema_version": MEMORY_SCHEMA_VERSION, "actions_frozen_version": frozen_version,
                "domain": args.domain, "sources": sources, "n_predictions": n_preds,
                "n_skipped_executor_errors": n_errors, "leakage_checked_against": counts, **summarize(records)})
    print(f"wrote {out}: {summarize(records)}")
    return 0


def cmd_merge(args) -> int:
    records = [MemoryRecord.from_dict(r) for t in args.transitions for r in read_jsonl(Path(t))]
    by_id = {r.state_id: r for r in records}
    if len(by_id) != len(records):
        print("duplicate state ids across transition files", file=sys.stderr)
        return 1
    n_trials, orphan = 0, 0
    for t in args.trials or []:
        for tr in read_jsonl(Path(t)):
            r = by_id.get(tr["state_id"])
            if r is None:
                orphan += 1
                continue
            r.counterfactual_trials.append({k: tr.get(k) for k in
                                            ("action", "rollout", "correct", "pred", "tokens_from_state",
                                             "n_paths", "policy_actions", "seed", "trial_run")})
            r.action_outcome_source = "paired_rollouts"
            n_trials += 1
    if orphan:
        print(f"{orphan} trials reference unknown state ids", file=sys.stderr)
        return 1
    for r in records:
        r.counterfactual_trials.sort(key=lambda t: (t["action"], t["rollout"]))
    out = Path(args.out)
    _write_jsonl(out, records)
    write_json(_fresh(out.with_suffix(".meta.json")),
               {"schema_version": MEMORY_SCHEMA_VERSION, "transitions": [_rel(Path(t)) for t in args.transitions],
                "trials": [_rel(Path(t)) for t in args.trials or []], "n_trials_merged": n_trials,
                **summarize(records)})
    print(f"wrote {out}: {len(records)} records, {n_trials} trials merged")
    return 0


def main() -> int:
    load_env_file()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("transitions")
    t.add_argument("--domain", required=True, choices=["math", "gpqa", "game24"])
    t.add_argument("--runs", nargs="+", required=True)
    t.add_argument("--out", default=None)
    t.add_argument("--allow-version-mismatch", action="store_true", help="schema tests on pre-v2 runs only")
    m = sub.add_parser("merge")
    m.add_argument("--transitions", nargs="+", required=True)
    m.add_argument("--trials", nargs="*", default=[])
    m.add_argument("--out", required=True)
    args = ap.parse_args()
    return cmd_transitions(args) if args.cmd == "transitions" else cmd_merge(args)


if __name__ == "__main__":
    sys.exit(main())
