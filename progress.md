# Progress — `rl-grpo-controller` branch

Snapshot 2026-11-28. Sources: `notes/week_checkpoints.md` (full log), `revised_grpo_adaptive_reasoning_direction.md`
(plan), README "RL controller". Branch = 4 commits on top of `main` (`2c1350a` → `82f74f4`), ~4.8k lines.

## 1. Direction

The memory approach (Jev + retrieved experience, old B3/M) did not help on dev, so it is archived as a negative
ablation. The new direction replaces the Jev controller with **Qwen3-1.7B (thinking off, LoRA r=16) trained by
multi-turn GRPO**. The executor (Qwen3-8B-AWQ), frozen v2 actions (CONTINUE / BRANCH / BACKTRACK one_checkpoint /
ANSWER; VERIFY disabled), budgets, masks and the answer selector are unchanged.

Naming: the RL method IDs use an `rl_` prefix (`configs/methods/rl/`). In the new plan **B3 = LinUCB** and
**M = multi-turn GRPO**. They are not the old memory B3/M.

**Reference baseline = B2 v2 (Jev) rerun in the same session.** Don't use 69.9%, which was a winner's-curse pick.
Run-to-run noise is ±2–3 points on the domain mean.

## 2. What's on the branch (built)

| Area | Files |
|---|---|
| Controller prompt / policy | `src/egpc/rl/prompt.py`, `policy.py`: scores the action digits 1–5 under the eligibility mask, so every action is valid by construction. Optional checkpoint head (` A`..` H`, latest ≤ 8 checkpoints) |
| Reward | `src/egpc/rl/reward.py`: `1[correct] − 0.2·C/2000` (C = executor tokens incl. selector); `gated` variant |
| GRPO | `src/egpc/rl/grpo.py`, `trainer.py`, `rollout.py`: group advantages, zero-std groups dropped, 1/(G'·T_i) weights, clip 0.2, exact masked KL β=0.02 to the initial policy, optional `adv_std_floor` |
| LinUCB baseline | `src/egpc/rl/bandit.py`, `scripts/rl/train_linucb.py` |
| Scripts | `scripts/rl/{make_rl_splits,audit_interventions,paired_trials,train_grpo,train_linucb,compare_rl}.py`, `run_dev_suite.sh` |
| Configs | `configs/rl_train.yaml`; `configs/actions_frozen_ckpt.yaml`; methods `rl_b4_prompted`, `rl_b3_linucb`, `rl_b6_grpo_single`, `rl_m_grpo_multi`, `rl_m_ckpt`, `rl_a1_no_branch`, `rl_a2_no_backtrack`, `rl_a3_no_cost`, `rl_a4_fixed_ckpt` |
| Splits (write-once, leakage-checked) | `math_rl_train` 800 / `math_rl_cal` 100; `game24_rl_train` 300 / `game24_rl_cal` 50; **held-out (untouched)** `math_heldout` 500 (MATH test minus MATH-500), `game24_heldout` 100 (rows 1100–1199, harder than 900–999) |
| Tests | `tests/test_rl_{env,grpo,configs}.py`, `tests/rl_fakes.py` |

## 3. Experiments done

**P1: B2 v2 intervention audit.** BRANCH/BACKTRACK mostly fire on problems that fail anyway. Paired rollouts
(30 MATH + 30 Game24 prefixes, 4 rollouts per action) found **no individual benefit** of BRANCH or BACKTRACK vs
CONTINUE; every CI includes 0. Any gain has to come from *when* the controller intervenes.

**P2–P4 and the full M run, dev results** (B2 v2 rerun in the same session):

| Method | MATH pooled 300 | GPQA-dev | Game24-dev | Domain mean | Mean tok |
|---|---|---|---|---|---|
| B2 v2 (Jev, fresh) | 82.0% | 44.0% | 70.0% | **65.3%** | 1,505 |
| B4 prompted Qwen3-1.7B | 83.0% | 43.0% | 59.0% | 61.7% | 1,477 |
| B3 LinUCB | 72.3% | 46.0% | 61.0% | 59.8% | 1,027 |
| M iter40 (best cal) | 83.0% | 38.0% | 64.0% | 61.7% | 1,187 |
| M final (iter69) | 83.7% | 40.0% | 60.0% | 61.2% | 1,273 |

Findings:
- GRPO (one pass: 1,100 questions, G=4, 69 iters, `adv_std_floor 0.1`, 2h15m) **didn't change accuracy vs B4**
  (28 fixed / 28 broken). It cut executor tokens by **14–20%**.
- **No learned controller beats Jev.** All of them trail B2 v2 by ~4 pts on the domain mean. The gap is Game24,
  where the controller inherits B4's habit of **BRANCHing at the first decision on ~100% of problems**.
- **BACKTRACK was never learned** (≤ 0.1%). The sequential-coordination hypothesis has no support yet.
- Reward signal is weak: only about 6/16 groups per iteration have mixed correctness. In the pilots, ANSWER's share
  of decisions drifted up (18% → 28%).
- B6 single-intervention ran as a pilot only. Its sampled first actions were 94–98% BRANCH.
- Training mechanics are verified: ρ = 1 and KL = 0 on epoch 0, no NaNs, peak memory 7.9 GB.

> **Artifacts not on this machine:** `results/rl/` (adapters, the full-run directory), `results/logs/rl_pilot/`
> (audit, compare tables), the LinUCB state and B4 predictions aren't here. The branch ignores `results/rl` and
> expects it as a symlink to the `/workspace` volume. Get them back, or plan to retrain/re-evaluate.
> Only the memory-arm and B2 v2 11-27 runs are under `results/runs/`.

## 4. Experiments still to do

Listed in priority order. Plan §7–8: matched bandit, prompted, single-intervention and multi-turn comparisons
come before the optional variants.

### A. Fix M before scaling (it currently equals B4)
1. **Break the first-decision BRANCH prior.** Options: a higher controller temperature or entropy bonus early in
   training, or an **SFT/preference warm start (B5)** from the paired rollouts so training doesn't start from B4's
   stereotyped policy. B5 is in the plan's table and hasn't been run.
2. **Stronger reward signal.** Try `reward.kind gated`. Try **G = 8** to get more mixed-correctness groups.
   Consider filtering training questions to ones that aren't always solved / never solved. Keep tracking
   `mixed_correctness_groups` and the ANSWER share.
3. **More than one pass** over the training set, or more iterations. One pass gave flat calibration accuracy
   (70.0–74.0%). Speedups if needed: larger minibatch, fewer epochs, shared-prefix caching.
4. Pick λ on calibration (accuracy-cost tradeoff). Everything so far is λ = 0.2.

### B. Matched comparisons (core of the paper)
5. **B6 single-intervention GRPO, full run** at a matched number of executor tokens vs M, then the dev eval
   (`rl_b6_grpo_single.yaml`). So far it's a pilot only.
6. Greedy eval of every 5th adapter on `math_rl_cal` + `game24_rl_cal` to choose the checkpoint (done for full1;
   repeat for each new run).
7. Dev eval of the final M / B6 / B4 / LinUCB with **B2 v2 rerun in the same session**, paired bootstrap CIs, and
   **≥ 2 seeds per arm** where possible. A single dev run can't resolve effects under ~3–4 pts.

### C. Ablations (after M is stable)
8. **M-ckpt vs A4**: train with the checkpoint head (`use_frozen_actions: ckpt`, `rl_m_ckpt.yaml`) vs fixed v2
   checkpoints (`rl_a4_fixed_ckpt.yaml`).
9. **A1 (no BRANCH), A2 (no BACKTRACK)**: evaluation-time masking first. Retrained variants are optional.
   A2 matters little while M never uses BACKTRACK.
10. **A3 (no compute penalty)**: retrain with `reward.lam=0`.

### D. Final evaluation (only after configs are frozen)
11. Freeze configs. Evaluate on **`math_heldout` (500) and `game24_heldout` (100)** vs B4 / LinUCB / B2 v2 (B2 v2
    rerun in the same session), with paired bootstrap. GPQA Diamond / MATH-500 / Game24 900–999 are SEEN and
    secondary only.
12. Report the accuracy-cost frontier (budgets / λ), controller overhead (~840 prompt tok and 0.18 s per decision
    for 1.7B), action frequencies, checkpoint positions, rollback recovery and harm, budget-forced stops, and
    selector oracle vs selected accuracy.

### E. Open items carried over
- Literature check on novelty vs MetaCtrl (GRPO-trained external controller) and learned backtracking/search.
- Jev on natural errors (not just planted ones) is still unchecked. It matters only if VERIFY or a difficulty
  signal comes back.
- Using the Jev flag as a difficulty signal for BRANCH/BACKTRACK was suggested and never tested.
