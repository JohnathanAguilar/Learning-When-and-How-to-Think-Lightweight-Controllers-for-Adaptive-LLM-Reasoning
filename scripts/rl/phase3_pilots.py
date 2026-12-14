"""Phase III recipe pilots (CS269 plan §5.2) on E8-C17: one factor at a time from the T0 anchor.

  python scripts/rl/phase3_pilots.py rule              # write results/rl/pilots/freeze_rule.json (BEFORE pilots)
  python scripts/rl/phase3_pilots.py decide            # read the pilot runs, apply the rule -> freeze.json

Pilots (15 iterations x 16 questions, seed 1, same question order; cal eval at iters 0, 5, 10, 15;
first launched with 25 and truncated, see results/rl/pilots/freeze_rule_amendment.json):
  T0 anchor: linear lam 0.2, G=4, temperature 1.0     T3: gated reward
  T4: G=8                                             T1: controller temperature 1.3
Deferred: T2 warm start (needs Phase II counterfactual data), T5 passes / T6 lambda sweep (post-grid ablations),
T7 difficulty stratification (optional).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = ROOT / "results" / "rl" / "pilots"

PILOTS = {
    "T0": {"G": 4, "reward.kind": "linear", "temperature": 1.0},
    "T3": {"G": 4, "reward.kind": "gated", "temperature": 1.0},
    "T4": {"G": 8, "reward.kind": "linear", "temperature": 1.0},
    "T1": {"G": 4, "reward.kind": "linear", "temperature": 1.3},
}
PILOT_ITERS = 15            # amended 2026-11-28 from 25 (results/rl/pilots/freeze_rule_amendment.json)

RULE = {
    "metric": "calibration domain_mean_accuracy, mean of the last two evals (iters 10, 15 after the amendment)",
    "adopt_if": "acc >= T0 + 0.02, OR (acc >= T0 - 0.02 AND (cal tokens_mean <= 0.9 * T0 OR "
                "train mixed_correctness_groups (mean over iters) >= T0 + 0.10))",
    "G": "8 (plan §5.3 default) unless T4 acc < T0 - 0.02, then 4",
    "reward": "gated if T3 is adopted, else linear (lam 0.2)",
    "temperature": "1.3 if T1 is adopted, else 1.0",
    "everything_else": "configs/rl_train_phase3.yaml unchanged",
    "note": "One seed per pilot on a 150-question calibration set (SE ~4 pts); small differences are noise, hence "
            "the defaults win unless a factor clears the margin.",
}


def run_id(t: str) -> str:
    return f"pilot_e8_c17_{t.lower()}_trainseed01"


def summarize(d: Path) -> dict:
    ev = [json.loads(line) for line in (d / "eval.jsonl").read_text().splitlines()]
    ev = [e for e in ev if 0 < int(e["tag"][4:]) <= PILOT_ITERS]       # ignore evals past a truncation
    last2 = ev[-2:]
    met = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines()][:PILOT_ITERS]
    first = [m.get("action_freq", {}) for m in met]
    return {
        "acc": sum(e["domain_mean_accuracy"] for e in last2) / len(last2),
        "tokens": sum(e["tokens_mean"] for e in last2) / len(last2),
        "mixed": sum(m["mixed_correctness_groups"] for m in met) / len(met),
        "evals": [(e["tag"], round(e["domain_mean_accuracy"], 4), round(e["tokens_mean"], 1)) for e in ev],
        "last_train": {k: met[-1].get(k) for k in ("accuracy", "tokens_mean", "first_decision_answer_rate",
                                                   "budget_forced_rate", "entropy_mean", "action_freq")},
        "last_update": (met[-1].get("update") or [{}])[-1],
        "action_freq_first_iter": first[0] if first else None,
    }


def adopted(s: dict, t0: dict) -> bool:
    return s["acc"] >= t0["acc"] + 0.02 or (s["acc"] >= t0["acc"] - 0.02 and (
        s["tokens"] <= 0.9 * t0["tokens"] or s["mixed"] >= t0["mixed"] + 0.10))


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "rule"
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    if cmd == "rule":
        p = PILOT_DIR / "freeze_rule.json"
        if p.exists():
            print("exists (write-once):", p)
            return 0
        p.write_text(json.dumps({"pilots": PILOTS, "iterations": PILOT_ITERS, "rule": RULE}, indent=2))
        print("wrote", p)
        return 0
    if cmd == "args":                       # shell helper: print --set args for one pilot
        print(" ".join(f"--set {k}={v}" for k, v in PILOTS[sys.argv[2]].items()))
        return 0
    s = {t: summarize(PILOT_DIR / run_id(t)) for t in PILOTS}
    t0 = s["T0"]
    dec = {"T3_adopted": adopted(s["T3"], t0), "T1_adopted": adopted(s["T1"], t0),
           "T4_not_worse": s["T4"]["acc"] >= t0["acc"] - 0.02}
    recipe = {"G": 8 if dec["T4_not_worse"] else 4,
              "reward.kind": "gated" if dec["T3_adopted"] else "linear",
              "temperature": 1.3 if dec["T1_adopted"] else 1.0}
    out = {"summary": s, "decisions": dec, "recipe": recipe,
           "grid_set_args": " ".join(f"--set {k}={v}" for k, v in recipe.items()), "rule": RULE}
    (PILOT_DIR / "freeze.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"decisions": dec, "recipe": recipe,
                      "acc": {t: round(v["acc"], 4) for t, v in s.items()},
                      "tokens": {t: round(v["tokens"], 1) for t, v in s.items()},
                      "mixed": {t: round(v["mixed"], 3) for t, v in s.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
