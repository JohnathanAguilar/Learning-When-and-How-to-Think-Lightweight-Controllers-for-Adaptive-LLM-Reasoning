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

## 1b. Earlier phase: experience-guided control (Weeks 1–2, also on `main`)

Original plan: `experience_guided_adaptive_reasoning_4_week_plan.md`. A frozen Jev controller picks typed
interventions for a frozen Qwen3-8B executor. The question was whether **retrieved past experience** improves its
choices.
- **H1:** state memory beats no memory.
- **H2:** state memory beats question memory.
- **H3:** selective BRANCH beats fixed two paths.

### Week 1: setup and baselines
- **Jev feasibility: GO.** 100% valid choices and ~0.1 s latency, at about $0.03 per 1k decisions. Caveats: Jev
  ignores the budget field, rarely branches, and answers prematurely.
- **Benchmark switch:** B0b scored 96% on GSM8K-dev, above the 90% bar in the pre-registered rule, so the
  **primary benchmark became MATH** (B0b MATH-dev 80.0%). GPQA and Game24 were added as further domains.
- **Stepwise executor fidelity: PASS.** CONTINUE-only scored 80.7%, matching B0b's 80.0%. Smoke tests passed 8/8.
- **VERIFY disabled.** No Qwen checker met the rule (detection minus false alarm ≥ 0.30, with FA limits).
  - A Jev checker passed the planted-error probe (J = 0.64, AUC 0.94).
  - In B2 it was still **not adopted**: 3-domain mean −0.4 and GPQA −5. Its flags carry signal, but the in-trace
    note doesn't turn them into fixes.
- **ANSWER timing:** A1 soft finish frozen, after a pre-registered tie-break on `math_dev2`.
- **BACKTRACK one_checkpoint adopted** (actions_frozen v2, 2026-11-26): +4.4 pts on the 3-domain mean,
  +0.8% tokens, 28 fixed / 12 broken. Targeted backtrack (Jev-located) gave +1.3 and was not adopted.
- An exploratory run on test sets (MATH-500, AIME24, Game24 900–999, GPQA Diamond) means **those sets are now
  SEEN**. Pre-fix, B2 was below B0b on MATH-500 (−5.4) and GPQA (−12.2).

### Week 2: experience memory
- **Pools** (train only, leakage-checked): `math_memory` 600, `gpqa_memory` 248, `game24_memory` 300.
- **Pass 1** (frozen B2 v2) produced **7,306 decision records from 1,146 problems**.
- **Pass 2** ran paired counterfactual trials on 150 prefixes (417 trials, 1 rollout each) →
  `data/memory/memory_v1.jsonl`.
- **Indexes** (`bge-small`, k = 3, same domain, ≤ 500 chars per memory):
  - **B3 question memory:** problem cards.
  - **M state memory:** decision records, score = 0.5·question + 0.5·state.
  - **Random:** a control.
- **Leave-one-out retrieval check:** the signal is weak but above random. Outcome AUC is 0.52–0.62, against ~0.50
  for random. Neighbours' non-CONTINUE actions barely beat random.

### Memory results on dev (frozen v2 actions; `results/logs/memory_dev/compare.md`, present on this machine)

| Method | MATH pooled 300 | GPQA-dev | Game24-dev | 3-domain mean | Mean tok | Paired vs B2 v2 rerun (fixed / broken, p) |
|---|---|---|---|---|---|---|
| B0b CoT | 80.0%* | 38.0% | 58.0% | — | 1,358 | |
| B1 fixed 2 paths | 86.7%* | 46.0% | 70.0% | — | 2,760 | |
| B2 v2 (11-22, selected) | 83.7% | 50.0% | 76.0% | 69.9% | 1,475 | |
| **B2 v2 rerun (11-27), the reference** | 82.3% | 43.0% | 75.0% | **66.8%** | 1,547 | — |
| B3 question memory | 82.7% | 40.0% | 70.0% | 64.2% | 1,524 | +14 / −21, p = 0.31 |
| M state memory | 80.3% | 43.0% | 62.0% | 61.8% | 1,472 | **+16 / −35, p = 0.01** |
| Random memory | 81.0% | 47.0% | 71.0% | 66.3% | 1,486 | +19 / −23, p = 0.64 |

\* MATH-dev 150 only.

Conclusions:
- **H1 is not supported.** State memory is worse than no memory (−5.0 pts, p = 0.01), mostly on Game24
  (62% vs 75%).
- **H2 is not supported, and the direction is reversed:** M vs B3 is +19 / −31 (p = 0.12).
- **B3 and random memory are within noise** of no memory.
- **Likely mechanism:** ~75% of the shown records are CONTINUE records with noisy single-rollout outcomes. Early
  state keys are dominated by the restated problem. Jev reads "similar state → CONTINUE → wrong" and switches to
  BRANCH or ANSWER more often. Memory-caused divergences break more problems than they fix (M: 14 / 4).
- **H3:** B1 (always two paths) is the best on MATH-dev, but its gain didn't transfer to MATH-500 (82.8% = B0b).
  Jev branches rarely (~4% of decisions), so H3 remains inconclusive.
- **Method lessons:**
  - The executor isn't deterministic under fixed seeds: the reasoning text differs on ~45% of problems between
    runs.
  - The 69.9% was a winner's-curse pick out of four variants.
  - Single dev runs carry ±3 pts of noise. Rerun the reference arm in the same session, and use ≥ 2 seeds.

These results motivated the switch to the RL controller below. The memory arms are kept as a negative ablation.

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

## 3b. GRPO v2: more training signal (started 2026-11-28, in progress)

New machine: 2× RTX PRO 6000 Blackwell (96 GB). The executor (vLLM 0.34, Qwen3-8B-AWQ) runs alone on GPU 0 as the
supervisor service `vllm_executor` (`configs/executor_server_2gpu.yaml`, util 0.90, server-side only). The controller
trains on GPU 1. Hardware and vLLM version differ from the H200 runs, so B2 v2 must be rerun here for any comparison.

Changes, all in `configs/rl_train_v2.yaml` (the original `rl_train.yaml` is unchanged):
- **Bigger pool: 3,012 questions** (was 1,100). `math_rl_train_xl` 2,400 = `math_rl_train` + `math_memory` +
  a stratified fill. `game24_rl_train_xl` 612 = the whole RL Game24 range minus `game24_rl_cal`.
  Written by `scripts/rl/make_rl_splits_xl.py`, write-once, leakage-checked against every dev / test /
  calibration / held-out set. Note: 19 `game24_memory` puzzles sit in `game24_rl_cal`, so they stay out of training.
- **G = 8** (was 4).
- **Dynamic sampling** (`trainer.collect_dynamic`): rollout waves continue until the update has ≥ 16
  mixed-correctness groups. All-correct and all-wrong groups are logged but not trained on. The mixed-rate
  estimate is carried across updates so the first wave is sized right.
- One pass over the pool (`max_passes: 1`), `adv_std_floor 0.1`. Everything else is as in full1.
- **W&B tracking** (`src/egpc/rl/tracking.py`), project `cs260-grpo-controller`:
  - every training metric (flattened; per-epoch update stats; dynamic-sampling stats)
  - per-iteration reward / cost / decision histograms
  - calibration evals (per domain)
  - adapters at each eval plus the final one, as model artifacts
  - the run's JSONL logs as an artifact at the end

  The key is `WANDB_API_KEY` in `.env`.

Smoke run (16 questions, 2 iterations): ρ = 1.000 and KL = 0 on the first update, 16 GB peak on GPU 1, ~34% of
groups mixed at G = 8.

Full run: `results/rl/20261128-103341_rl_m_grpo_multi_multi_v2_full/`, log `results/logs/rl_v2/train_v2_full.log`.

## 3c. Phase III: CS269 plan GRPO factorial (2026-11-28 → 2026-11-29; all 6 cells done)

Follows `CS269_full_experiment_plan.md` §5; supersedes the v2 run in 3b (v2 changed several factors at once, used
the xl pools and dynamic sampling, so exposure was not matched across cells).

- **Common protocol** (`configs/rl_train_phase3.yaml`): `math_rl_train` + `game24_rl_train` (the fixed 1,100 IDs),
  seed 1 (same question order and episode seeds in every cell), dynamic sampling off, Q=16, 69 iterations (one
  pass), clip 0.2, beta 0.02, std floor 0.1, LoRA r16, lr 1e-5. Calibration (`math_rl_cal` + `game24_rl_cal`)
  eval every 5 iterations plus iteration 0 (prompted init = B4 on calibration) and the final adapter.
- **Predeclared checkpoint rule** (`trainer.select_best`): best = max calibration domain-mean accuracy among
  iter >= 1 checkpoints with tokens/question <= 2000; ties -> lower tokens, then earlier. Written to
  `selection.json`; `adapter_best/` + `adapter_final/` (+ optimizer state) are uploaded to a private HF repo
  `Johnathan-aguilar-350/<run_id>`. Every run is in `results/rl/run_manifest.jsonl` and W&B (`phase3_*` groups).
- **Executors**: Qwen3-8B/14B, both AWQ 4-bit (matched quantization), same sampling / non-thinking / 12,288
  context, served on GPU 0 (`scripts/rl/switch_executor.sh`). Controllers train on GPU 1; the 3 controllers of one
  executor train concurrently against the same server.
- **Recipe pilots** (E8-C17, 25 iterations each, one factor from T0): T0 (linear, G=4, tau 1.0), T3 (gated
  reward), T4 (G=8), T1 (tau 1.3). Freeze rule written before the pilots ran (`results/rl/pilots/freeze_rule.json`):
  default to the plan's §5.3 recipe (G=8, linear) unless a factor beats T0 by >=2 pts calibration accuracy, or is
  within 2 pts while cutting tokens >=10% or raising mixed-group fraction >=10 pts. Deferred: T2 warm start
  (needs Phase II counterfactual data), T5/T6 (post-grid ablations), T7 (optional).
- **Grid**: `rl_e{8,14}_c{17,06,4}_recipe_v2_trainseed01`, one training seed (user decisions 2026-11-28):
  the full 2 × 3 factorial (6 cells).
- **Pilot truncation**: pilots were launched with 25 iterations and stopped after their iteration-15 calibration
  eval (metric = mean of the iter-10/15 evals). Recorded in `results/rl/pilots/freeze_rule_amendment.json`, written
  before any iteration >= 10 eval existed.
- **Placement**: vLLM capped at 45% of GPU 0; 0.6B + 1.7B trainers on GPU 0, 4B trainer alone on GPU 1.
- Note: identical initial policies scored 70.7–72.7% (overall) at iteration 0 across the four pilots — executor
  sampling (T=0.7) noise on the 150-question calibration set, so differences of ~2 pts are not meaningful.
- Smoke tests (0.6B and 4B controllers vs 8B, 2 iterations) passed: rho = 1 / KL = 0 at the first update,
  selection + HF upload verified (smoke repos deleted). Trainable LoRA params: 0.6B 10.1M, 1.7B ~17M, 4B 33.0M.

- **Pilot outcome** (`results/rl/pilots/freeze.json`, mean of iter-10/15 cal evals): T0 66.0% / 1,186 tok, T3 68.0% /
  1,655, T4 64.0% / 975, T1 64.0% / 1,112. T3 adopted (cleared +2 pts exactly), T1 not adopted, T4 within 2 pts ->
  **frozen recipe v2: G=8, gated reward, tau 1.0**.
- **Grid results** (calibration only, domain-mean accuracy / tokens per question; 150 questions, SE ~4 pts, so the
  best-checkpoint numbers are optimistically selected — dev-suite evaluation is still to do). CONTINUE = share of
  controller decisions in the final training iteration.

| Run | Cal B4 (iter 0) | Best (iter) | Last (iter 69) | Best − B4 (pts) | CONTINUE | Wall h | HF (private) |
|---|---|---|---|---|---|---|---|
| `rl_e8_c06_recipe_v2_trainseed01` | 56.5% / 809 | 70.5% / 1300 (iter 60) | 65.5% / 1361 | +14.0 | 88% | 8.8 | [repo](https://huggingface.co/Johnathan-aguilar-350/rl_e8_c06_recipe_v2_trainseed01) |
| `rl_e8_c17_recipe_v2_trainseed01` | 64.0% / 1279 | 71.0% / 1520 (iter 15) | 66.0% / 1361 | +7.0 | 95% | 10.1 | [repo](https://huggingface.co/Johnathan-aguilar-350/rl_e8_c17_recipe_v2_trainseed01) |
| `rl_e8_c4_recipe_v2_trainseed01` | 70.0% / 1159 | 72.5% / 1103 (iter 55) | 68.0% / 1059 | +2.5 | 81% | 9.9 | [repo](https://huggingface.co/Johnathan-aguilar-350/rl_e8_c4_recipe_v2_trainseed01) |
| `rl_e14_c06_recipe_v2_trainseed01` | 56.0% / 743 | 71.5% / 1302 (iter 30) | 70.0% / 1157 | +15.5 | 91% | 10.1 | [repo](https://huggingface.co/Johnathan-aguilar-350/rl_e14_c06_recipe_v2_trainseed01) |
| `rl_e14_c17_recipe_v2_trainseed01` | 64.5% / 1260 | 75.0% / 1269 (iter 55) | 72.5% / 1357 | +10.5 | 90% | 11.6 | [repo](https://huggingface.co/Johnathan-aguilar-350/rl_e14_c17_recipe_v2_trainseed01) |
| `rl_e14_c4_recipe_v2_trainseed01` | 66.5% / 1070 | 73.0% / 971 (iter 50) | 70.5% / 1066 | +6.5 | 74% | 11.2 | [repo](https://huggingface.co/Johnathan-aguilar-350/rl_e14_c4_recipe_v2_trainseed01) |

- Observations: every cell improves over its own prompted start, with the weakest start (0.6B) gaining most; best
  checkpoints land within 70.5–75% for all cells, i.e. training mostly closes the gap between controller sizes.
  The 0.6B/1.7B controllers drift toward always-CONTINUE (88–95%), raising cost; the 4B keeps a mixed policy
  (ANSWER ~13–17%, BACKTRACK ~5–8%) and is the cheapest (~1,000–1,100 tok). Last trails best by 2.5–5 pts in every
  cell, so the predeclared selection matters. The 14B executor helps the 1.7B/4B controllers by ~0.5–4 pts best-vs-best
  (within noise for the 4B). Total wall time ~21.7 h for both blocks.

## 3d. Final evaluation Phase 1 (2026-11-29; done)

Experience-guided reasoning, Jev and static baselines on the five held-out splits (2,163 questions), eval seed 0
only (decided 2026-11-29), 15 arms (9 with 8B, 6 with 14B), 32,445 episodes, 0 errors. Full report with CIs,
fixes/breaks, actions and caveats: `results/final/phase1/report.md` (`scripts/final/phase1_report.py`; CSVs alongside).

| Arm | 8B macro | 14B macro |
|---|---:|---:|
| CoT | 54.6 | 52.1 |
| CONTINUE-only | 53.2 | 54.6 |
| Fixed two paths | 58.3 | 59.0 |
| Jev (no memory) | 56.8 | 58.1 |
| Jev no-BRANCH / no-BACKTRACK | 53.8 / 57.0 | 53.7 / 57.0 |
| Jev + question / state / random memory | 56.6 / 56.2 / 56.9 | — |

- Primary contrasts (Holm over 7): Jev beats CONTINUE-only at both sizes (+3.6, +3.5 pts) and CoT at 14B (+5.9);
  Jev vs CoT at 8B (+2.2) and Jev vs fixed two paths (−1.4, −0.9; fixed two paths uses ~1.6–1.8× the tokens) are not
  significant. State memory vs no memory at 8B: −0.6 [−2.5, +1.3], so the memory hypothesis stays negative on
  held-out; random memory matches real memory.
- BRANCH carries Jev's gain (no-BRANCH −3.0 / −4.4, mostly Game24 and Countdown); BACKTRACK adds nothing measurable.
- 14B CoT on Game24 (25%) is real model behaviour (uses numbers twice / invents them), not grading.
- Run notes: request concurrency raised 16 → 32 mid-run; from 17:32 UTC the 14B block ran on GPU 1
  (`vllm_executor_gpu1`, port 8001) alongside the 8B block.

## 3e. Final evaluation Phase 2 (2026-11-29 → 11-30; done)

Prompted Qwen (B4) and multi-turn GRPO (`adapter_best/`) controllers, 0.6B / 1.7B / 4B × 8B / 14B executors, five
held-out splits, eval seed 0, 12 arms, 25,956 episodes, 0 errors. Report: `results/final/phase2/report.md`
(`scripts/final/phase2_report.py`). Both blocks ran concurrently, each controller set on its executor's GPU (util 0.50).

| Controller | 8B prompted → GRPO | 14B prompted → GRPO | Jev (8B / 14B) |
|---|---:|---:|---:|
| 0.6B | 37.7 → 53.3 | 35.6 → 55.5 | 56.8 / 58.1 |
| 1.7B | 52.0 → 55.4 | 52.3 → 55.0 | |
| 4B | 54.7 → 53.7 | 53.8 → 55.1 | |

- Primary (Holm over 12): GRPO beats its prompted start for 0.6B at both executors (+15.7, +19.9) and 1.7B at 8B
  (+3.4); 1.7B at 14B (+2.8, Holm p 0.10) and 4B (−1.0, +1.3) are not significant. GRPO trails Jev by 1.4–3.5 pts
  in every cell (significant after Holm only for 8B/0.6B) while using ~300–800 fewer tokens per question.
- Training mostly fixes a broken prompted policy (0.6B answers early or branches on nearly everything) and converges
  to near-CONTINUE-only behaviour for 0.6B / 1.7B (87–96% CONTINUE, ≈ CONTINUE-only accuracy); the 4B keeps a mixed
  policy. The largest GRPO deficit vs Jev and fixed two paths is Game24/Countdown, i.e. under-branching.
- Controller size and executor size barely matter after GRPO (all six cells 53.3–55.5).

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
11. Freeze configs. Evaluate on the **expanded final evaluation set below** (~2,200 questions) vs B4 / LinUCB /
    B2 v2 (B2 v2 rerun in the same session), with paired bootstrap. GPQA Diamond / MATH-500 / AIME 2024 / Game24
    900–999 are SEEN and secondary only.

#### Expanded final evaluation set (decided 2026-11-29; supersedes plan §8's two-set held-out)
The plan's `math_heldout` (500) + `game24_heldout` (100) is too small and too narrow for final claims across 9
cells. Fresh data is limited: **Game24 is exhausted** (`24.csv` has all 1,362 solvable 1–13 puzzles and every row
is already in train/memory/dev/seen-test/held-out) and **GPQA is exhausted** (Diamond is seen; main and extended
went into memory/dev). MATH test still has ~4,000 problems outside MATH-500 and `math_heldout`.

| Split | Size | Source | Role |
|---|---:|---|---|
| `math_heldout` | 500 → **1,000** | MATH test minus MATH-500, MATH-500 strata (add 500 from the unused ~4,000, disjoint from the existing 500) | In-distribution; halves MATH CI width |
| `game24_heldout` | 100 | `24.csv` rows 1100–1199 (unchanged; harder than 900–999) | In-distribution search task |
| `compmath_heldout` (new) | ~150 | AIME 2025 + AIME 2026, HMMT Feb 2025 + Feb 2026, AMC 2023 | Hard competition math where BRANCH/BACKTRACK should matter most; 2026 contests postdate Qwen3's training data |
| `countdown_heldout` (new) | ~300–500 | Countdown, 3–4 numbers, new targets | Out-of-distribution sibling of Game24 (same search structure, fresh puzzles) |
| `olympiad_heldout` (new) | ~500 | OlympiadBench, math, text-only, English, open-ended answers only (`OE_TO_maths_en_COMP`, ~674 problems; sample 500 or use all after dedup); proof problems excluded | Larger hard-math set, so hard-problem CIs don't rest on ~150 contest problems |

Report per split, a macro mean over the five splits, and the original two-split macro mean (so the plan's
definition stays reportable). The new splits are transfer/OOD for every method: none is in RL training or
calibration, and no config may be tuned on them. Use the same question IDs and the same 2–3 predeclared eval
seeds for every arm.

**Built 2026-11-29** (`scripts/make_heldout_splits.py`, audit `data/splits/heldout_audit.json`, registered in
`configs/base.yaml`): `math_heldout_1000` 1,000 (frozen 500 + 500 new), `game24_heldout` 100, `compmath_heldout` 163
(AIME 2025 30, AIME 2026 30, HMMT Feb 2025 30, HMMT Feb 2026 33, AMC 2023 40), `olympiad_heldout` 500 (437 numerical,
51 expression, 8 tuple, 4 interval), `countdown_heldout` 400 (200 × 3 numbers, 200 × 4 numbers): **2,163 questions**.
Sources pinned to exact HF revisions. Exact id/text/multiset disjointness passed against every train, memory, cal,
dev, seen and held-out manifest. Word-trigram near-duplicate screen (Jaccard >= 0.5) removed 309 candidates from the
new MATH pool and 7 OlympiadBench items; the frozen `math_heldout` 500 has 42 flags vs MATH train, mostly MATH's
own template variants with different answers; 4 resemble `math_rl_train`/`_xl` items (Jaccard 0.74–0.83) and are
listed in the audit (kept, since that manifest is frozen). Still to do: Countdown/OlympiadBench domain wiring in the
eval scripts (`compare_rl.py` DOMAIN map) and a hand-checked grader sample on model outputs.

Before anything runs on these sets:
- [ ] Confirm each source dataset is available on Hugging Face (exact repo + revision) and loads with an answer
      checker. AIME/HMMT/AMC need integer/expression answer checking; Countdown needs an expression verifier like
      Game24's. OlympiadBench answers include expressions, intervals, tuples and units, so it needs a symbolic
      checker (e.g. its official judge or a math-verify-style equivalence check), validated on a hand-checked sample.
- [ ] Check disjointness against every train / memory / calibration / dev / seen split, including normalized-text
      near-duplicates (MATH vs AMC/AIME/OlympiadBench, and OlympiadBench vs the contest split) and equivalent Countdown/Game24 operand permutations. Record the overlap
      counts and drop any overlapping items.
- [ ] Write the split files to `data/splits/*_heldout.json` (seed, source, note, created date) and register them in
      `configs/base.yaml`. **Freeze them before any held-out result is viewed.** Never run them during development.
- [ ] Re-estimate final-eval compute: ~30 method arms × 2–3 seeds × ~2,200 questions, about 3.7× the original
      600-question set. OlympiadBench problems are long and hard, so expect more tokens per question than MATH.

Optional additions if compute allows: an Omni-MATH sample, and a non-math transfer set (MMLU-Pro STEM sample, SuperGPQA or ZebraLogic,
~300) to replace GPQA as the cross-domain check.

12. Report the accuracy-cost frontier (budgets / λ), controller overhead (~840 prompt tok and 0.18 s per decision
    for 1.7B), action frequencies, checkpoint positions, rollback recovery and harm, budget-forced stops, and
    selector oracle vs selected accuracy.

### E. Open items carried over
- Literature check on novelty vs MetaCtrl (GRPO-trained external controller) and learned backtracking/search.
- Jev on natural errors (not just planted ones) is still unchecked. It matters only if VERIFY or a difficulty
  signal comes back.
- Using the Jev flag as a difficulty signal for BRANCH/BACKTRACK was suggested and never tested.
