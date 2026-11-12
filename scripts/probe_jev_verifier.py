"""Probe Jev (noul question) as a step verifier, item-for-item against the saved V0/V1/V2 probes.

Rebuilds exactly the same dev items as scripts/probe_verifier.py (asserts ids/conditions match the
saved V1 results), asks Jev `step_correct` for each, then reports: MATH AUC, 2-fold cross-validated
threshold results (Jev alone and Jev->V1 cascade), and a comparison table. Dev data only.

Usage: python scripts/probe_jev_verifier.py
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_verifier import select_items  # noqa: E402

from egpc.actions_exec import JEV_VERIFY_CRITERIA, JEV_VERIFY_INSTRUCTIONS, jev_verify_state  # noqa: E402
from egpc.controller.jev_client import JevClient  # noqa: E402
from egpc.evaluation.threshold import auc, cross_validate, fold_of  # noqa: E402
from egpc.state import ReasoningState  # noqa: E402
from egpc.utils.config import ROOT, load_env_file, load_yaml  # noqa: E402

MATH_RUN = "results/runs/20261108-172531_stepwise_continue_only_math"
GPQA_RUN = "results/runs/20261108-231827_stepwise_continue_only_gpqa_dev"
SAVED = ROOT / "results" / "logs" / "probe_verifier"
STEP, N, SEED = 2, 50, 0
INSTRUCTIONS, CRITERIA = JEV_VERIFY_INSTRUCTIONS, JEV_VERIFY_CRITERIA


def jev_state(st: ReasoningState, planted: str | None) -> dict:
    steps = [s for s in st.path(0).steps if s.origin == "CONTINUE"][: STEP + 1]
    texts = [s.text for s in steps]
    if planted is not None:
        texts[-1] = planted
    return jev_verify_state(st.question, texts, STEP)       # same builder as the VERIFY action


def saved(name: str) -> dict[tuple[str, str], dict]:
    data = json.loads((SAVED / name).read_text())
    return {(i["id"], i["cond"]): i for i in data["items"]}


async def main() -> int:
    load_env_file()
    jev = JevClient(load_yaml("jev.yaml"))
    math_items = select_items(MATH_RUN, STEP, N, "both", SEED)
    gpqa_items = select_items(GPQA_RUN, STEP, N, "clean", SEED)
    v = {m: (saved(f"math_dev_{m}_both.json"), saved(f"gpqa_dev_{m}_clean.json"))
         for m in ("v0", "recompute", "recompute_thinking")}
    want_math = {(pid, c) for pid, _, _ in math_items for c in ("clean", "planted")}
    want_gpqa = {(pid, "clean") for pid, _, _ in gpqa_items}
    assert want_math == set(v["recompute"][0]), "MATH items differ from the saved V1 probe"
    assert want_gpqa == set(v["recompute"][1]), "GPQA items differ from the saved V1 probe"
    print(f"items match saved probes: MATH {len(want_math)} checks, GPQA {len(want_gpqa)} checks")

    sem = asyncio.Semaphore(4)
    calls = []

    async def ask(pid: str, st: ReasoningState, planted: str | None, cond: str, ds: str) -> dict:
        async with sem:
            r = await jev.noul(jev_state(st, planted if cond == "planted" else None), INSTRUCTIONS,
                               criteria=CRITERIA, question_name="step_correct")
        calls.append(r)
        if not r.ok:
            raise SystemExit(f"Jev error on {pid}/{cond}: {r.error}")
        return {"id": pid, "cond": cond, "dataset": ds, "p": r.p_true, "model": r.model,
                "input_tokens": r.input_tokens, "cost_usd": r.cost_usd, "latency_s": round(r.latency_s, 3)}

    async with jev:
        jobs = [ask(pid, st, pl, c, "math_dev") for pid, st, pl in math_items for c in ("clean", "planted")]
        jobs += [ask(pid, st, None, "clean", "gpqa_dev") for pid, st, _ in gpqa_items]
        res = await asyncio.gather(*jobs)
    m_res = [r for r in res if r["dataset"] == "math_dev"]
    g_res = [r for r in res if r["dataset"] == "gpqa_dev"]
    for name, rows in (("math_dev", m_res), ("gpqa_dev", g_res)):
        (SAVED / f"jev_noul_{name}.json").write_text(json.dumps({"instructions": INSTRUCTIONS,
                                                                  "criteria": CRITERIA, "items": rows}, indent=1))

    # threshold-free
    planted = [1 - r["p"] for r in m_res if r["cond"] == "planted"]
    clean = [1 - r["p"] for r in m_res if r["cond"] == "clean"]
    dist = {k: {"median": statistics.median(x), "min": min(x), "max": max(x)} for k, x in
            (("math_clean_p", [1 - c for c in clean]), ("math_planted_p", [1 - c for c in planted]),
             ("gpqa_clean_p", [r["p"] for r in g_res]))}

    # Jev alone (2-fold CV)
    cv_jev = cross_validate(m_res, g_res)

    # Cascade: Jev flags AND saved V1 verdict INCORRECT
    v1m, v1g = v["recompute"]

    def v1(it):
        return (v1m if it["dataset"] == "math_dev" else v1g)[(it["id"], it["cond"])]

    def cascade_flag(it, t):
        return it["p"] < t and v1(it)["verdict"] == "INCORRECT"

    cv_cas = cross_validate(m_res, g_res, flag_fn=cascade_flag)
    qwen_tok = []
    for k, fold in enumerate(cv_cas["folds"]):
        t = fold["t"]
        held = [i for i in m_res + g_res if fold_of(i["id"]) != k]      # held-out fold of this split
        qwen_tok += [v1(i)["verifier_tokens"] if i["p"] < t else 0 for i in held]
    cas_tokens = sum(qwen_tok) / len(qwen_tok) if qwen_tok else 0.0

    # Saved Qwen checkers on the same items (no threshold)
    def qwen_row(mode):
        mm, gg = v[mode]
        det = sum(mm[(pid, "planted")]["verdict"] == "INCORRECT" for pid, _, _ in math_items) / len(math_items)
        fa = sum(mm[(pid, "clean")]["verdict"] == "INCORRECT" for pid, _, _ in math_items) / len(math_items)
        fg = sum(x["verdict"] == "INCORRECT" for x in gg.values()) / len(gg)
        tok = statistics.mean([x["verifier_tokens"] for x in list(mm.values()) + list(gg.values())])
        return {"detection": det, "fa_math": fa, "fa_gpqa": fg, "j": det - fa, "mean_tokens": tok}

    hm, hc = cv_jev["heldout_mean"], cv_cas["heldout_mean"]
    jev_pass = hm["j"] >= 0.30 and hm["fa_math"] <= 0.10 and hm["fa_gpqa"] <= 0.15
    cas_pass = hc["j"] >= 0.30 and hc["fa_math"] <= 0.10 and hc["fa_gpqa"] <= 0.15 and cas_tokens <= 1000
    report = {
        "n_math_states": len(math_items), "n_gpqa_states": len(gpqa_items),
        "jev_calls": len(calls), "jev_cost_usd": round(sum(c.cost_usd for c in calls), 5),
        "jev_models": sorted({c.model for c in calls if c.model}),
        "math_auc_planted_vs_clean": auc(planted, clean), "p_distributions": dist,
        "jev_alone_cv": cv_jev, "cascade_cv": cv_cas, "cascade_mean_qwen_tokens": cas_tokens,
        "qwen_checkers_same_items": {m: qwen_row(m) for m in v},
        "decision": {"jev_alone_pass": jev_pass, "cascade_pass": cas_pass,
                     "selected": "jev_alone" if jev_pass else ("cascade" if cas_pass else "none")},
    }
    (SAVED / "jev_noul_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("jev_calls", "jev_cost_usd", "jev_models", "math_auc_planted_vs_clean",
                                              "p_distributions", "cascade_mean_qwen_tokens",
                                              "qwen_checkers_same_items", "decision")}, indent=1))
    print("jev alone held-out:", json.dumps(hm), "| folds t:", [f["t"] for f in cv_jev["folds"]])
    print("cascade held-out:  ", json.dumps(hc), "| folds t:", [f["t"] for f in cv_cas["folds"]])
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
