"""Pick the token penalty (lam) and entropy bonus (alpha) on E8-C17, from calibration data only.

  intervention_pilots.py rule            # write the rule (write-once, BEFORE the pilots)
  intervention_pilots.py pick lam|alpha  # apply it -> results/rl/intervention/pick_<stage>.json, prints the value

Pilots: 15 iterations, seed 1. Score = mean of the iteration 10 and 15 calibration evals.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "results" / "rl" / "intervention"
LAMS = ["0.10", "0.05"]                  # 0.20 also runs, as the unchanged reference; it cannot be picked
ALPHAS = ["0.005", "0.01", "0.02"]
RULE = {
    "score": "mean calibration domain_mean_accuracy at iterations 10 and 15; cost = mean tokens_mean at the same evals",
    "rule": "among candidates with cost <= 2000 (all candidates if none): keep those within 0.02 of the best score, "
            "take the lowest cost",
    "lam_candidates": LAMS, "alpha_candidates": ALPHAS, "reference": "lam 0.20, alpha 0 (never picked)",
    "alpha_stage": "uses the picked lam; the picked-lam pilot itself is the alpha=0 reference (never picked)",
    "note": "The reward and loss changes are both applied by request; the pilots only choose their size. One seed, "
            "150 questions (SE about 4 points), so pilot gaps are mostly noise. lam 0 is not run.",
}


def score(run: str) -> dict:
    ev = {e["tag"]: e for e in map(json.loads, (D / run / "eval.jsonl").read_text().splitlines())}
    rows = [ev["iter10"], ev["iter15"]]
    return {"run": run, "acc": sum(r["domain_mean_accuracy"] for r in rows) / 2,
            "tokens": sum(r["tokens_mean"] for r in rows) / 2, "action_freq_iter15": ev["iter15"].get("action_freq")}


def pick(s: dict[str, dict]) -> str:
    ok = {k: v for k, v in s.items() if v["tokens"] <= 2000} or s
    best = max(v["acc"] for v in ok.values())
    return min((k for k, v in ok.items() if v["acc"] >= best - 0.02 - 1e-9), key=lambda k: ok[k]["tokens"])


def main() -> None:
    D.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "rule":
        p = D / "pick_rule.json"
        if not p.exists():
            p.write_text(json.dumps(RULE, indent=2))
        return
    if sys.argv[2] == "lam":
        s = {v: score(f"pilot_lam{v}") for v in LAMS}
        ref = score("pilot_lam0.20")
    else:
        lam = json.loads((D / "pick_lam.json").read_text())["pick"]
        s = {v: score(f"pilot_lam{lam}_alpha{v}") for v in ALPHAS}
        ref = score(f"pilot_lam{lam}")
    out = {"pick": pick(s), "candidates": s, "reference": ref}
    (D / f"pick_{sys.argv[2]}.json").write_text(json.dumps(out, indent=2))
    print(out["pick"])


if __name__ == "__main__":
    main()
