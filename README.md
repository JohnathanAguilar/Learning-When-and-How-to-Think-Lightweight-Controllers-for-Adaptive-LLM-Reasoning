# Learning When and How to Think: Lightweight Controllers for Adaptive LLM Reasoning

Course project for **UCLA CS 269 (COM SCI 269), Seminar: Current Topics in Artificial Intelligence**, taught by
Kai-Wei Chang. The seminar covers research topics in natural language processing and machine learning.

## Overview

A language model often reasons better when something outside it decides *how* it should reason. In this project a
frozen **executor** LLM (Qwen3-8B or Qwen3-14B, AWQ 4-bit, thinking off) solves a problem one step at a time. After
every step a separate **controller** reads a compact view of the state and picks one action:

| Action | Effect |
|---|---|
| **CONTINUE** | The executor writes the next step. |
| **BRANCH** | Start a second, independent solution path from the current step. At most 2 paths per problem. |
| **BACKTRACK** | Delete the last step and regenerate it with a new seed. At most once per path. |
| **ANSWER** | Stop and write the final answer. |

When two paths disagree, a fixed answer selector (one greedy executor call) picks the answer. Every controlled
method shares the same frozen action rules and budgets: 6,144 executor tokens per problem, 4,096 per path, and 8
decisions per path. The executor is never trained, so differences between methods come only from the controller's
decisions.

![Inference loop](figures/fig11_method_inference_diagram.png)

The project asks three questions:

1. **Experience:** does giving the controller retrieved past experience (question-level or state-level memory) help
   it choose?
2. **Adaptive control:** do step-level interventions beat static reasoning (chain-of-thought, or always running two
   paths)?
3. **Learned control:** can small open models (Qwen3-0.6B / 1.7B / 4B with LoRA) learn to be controllers through
   **multi-turn GRPO**, with the reward `R = 1[correct] − λ·C/B`, where `C/B` is the share of the token budget used?
   How do executor size and controller size interact?

Controllers compared:

- **Static baselines:** CoT, CONTINUE-only (the stepwise loop with no interventions), and fixed two paths (always
  branch).
- **Jev:** a hosted "System One" controller (`jev-1.14.0`). It is tested with and without experience memory, and with
  BRANCH or BACKTRACK masked.
- **Prompted Qwen:** an untrained Qwen3 controller, which is also the starting point for GRPO.
- **GRPO controllers:** the same Qwen3 models with a LoRA adapter trained by multi-turn GRPO.

A full description of the methods is in [`notes/project_methods_breakdown.md`](notes/project_methods_breakdown.md),
with a PDF version alongside it.

## Evaluation

All arms run on five held-out splits (2,163 problems). The splits are frozen before any result is viewed, use one
predeclared evaluation seed, and are checked for disjointness and near-duplicates against all training and
development data.

| Split | n | Role |
|---|---:|---|
| MATH-1000 (MATH test minus MATH-500) | 1,000 | in-distribution |
| Game of 24 (ToT rows 1100–1199) | 100 | in-distribution |
| Competition math (AIME 2025/26, HMMT Feb 2025/26, AMC 2023) | 163 | transfer |
| OlympiadBench (open-ended, text-only, competition math) | 500 | transfer |
| Countdown (3 and 4 numbers) | 400 | transfer |

Accuracy is reported per split and as a **macro mean** that weights each split equally. Cost is executor completion
tokens per problem, counting every path, discarded backtrack work and the selector call. Contrasts use 95% paired
bootstrap CIs over problem IDs, and the primary contrasts are Holm-adjusted.

## Results

### Static baselines, Jev, and experience memory (Phase 1)

| Executor | Arm | MATH | Game24 | Comp | Olymp. | Countdown | **Macro** | Tokens / q |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8B | CoT | 81.9 | 49.0 | 26.4 | 51.6 | 64.2 | **54.6** | 1796 |
| 8B | CONTINUE-only | 84.0 | 39.0 | 26.4 | 53.6 | 63.2 | **53.2** | 1841 |
| 8B | Fixed two paths | 85.1 | 57.0 | 26.4 | 54.8 | 68.0 | **58.3** | 3649 |
| 8B | Jev | 83.5 | 52.0 | 27.0 | 53.8 | 67.8 | **56.8** | 2332 |
| 8B | Jev no-BRANCH | 83.7 | 37.0 | 29.4 | 54.0 | 64.8 | **53.8** | 1772 |
| 8B | Jev no-BACKTRACK | 84.2 | 53.0 | 27.6 | 54.0 | 66.0 | **57.0** | 2419 |
| 8B | Jev + question memory | 83.8 | 51.0 | 27.6 | 53.2 | 67.5 | **56.6** | 2382 |
| 8B | Jev + state memory | 84.3 | 48.0 | 25.8 | 56.4 | 66.8 | **56.2** | 2399 |
| 8B | Jev + random memory | 83.2 | 50.0 | 28.2 | 53.8 | 69.5 | **56.9** | 2334 |
| 14B | CoT | 86.1 | 25.0 | 28.2 | 56.4 | 65.0 | **52.1** | 1678 |
| 14B | CONTINUE-only | 84.9 | 36.0 | 28.2 | 58.4 | 65.5 | **54.6** | 1596 |
| 14B | Fixed two paths | 88.5 | 47.0 | 29.4 | 60.4 | 69.5 | **59.0** | 3286 |
| 14B | Jev | 85.8 | 47.0 | 30.1 | 58.2 | 69.2 | **58.1** | 2117 |
| 14B | Jev no-BRANCH | 85.9 | 32.0 | 28.8 | 57.0 | 64.8 | **53.7** | 1595 |
| 14B | Jev no-BACKTRACK | 84.5 | 46.0 | 27.0 | 58.4 | 69.0 | **57.0** | 2155 |

- **Adaptive control helps.** Jev beats CONTINUE-only by +3.6 (8B) and +3.5 (14B) macro points, both significant after
  Holm adjustment. It beats CoT by +5.9 with the 14B executor; the +2.2 with the 8B executor is not significant.
- **Jev matches always branching** (−1.4 and −0.9 points, CIs include 0) while using about 36% fewer tokens.
- **BRANCH carries the benefit.** Masking BRANCH costs 3.0 to 4.4 points, mostly on Game24 and Countdown. Masking
  BACKTRACK changes little.
- **Experience memory does not help.** Question memory, state memory and random memory are all within ±0.7 points
  of Jev without memory.

### Prompted vs. multi-turn GRPO controllers (Phase 2)

Macro accuracy (%), with tokens per problem in parentheses. Each GRPO arm uses its run's `adapter_best/` checkpoint,
which was chosen on the calibration set.

| Executor | Controller | Prompted | GRPO | Δ (95% CI) |
|---|---|---:|---:|---|
| 8B | Qwen3-0.6B | 37.7 (868) | 53.3 (2015) | +15.7 [+13.1, +18.3] |
| 8B | Qwen3-1.7B | 52.0 (1877) | 55.4 (2024) | +3.4 [+1.1, +5.7] |
| 8B | Qwen3-4B | 54.7 (1483) | 53.7 (1497) | −1.0 [−3.0, +1.0] |
| 14B | Qwen3-0.6B | 35.6 (831) | 55.5 (1827) | +19.9 [+17.2, +22.6] |
| 14B | Qwen3-1.7B | 52.3 (1753) | 55.0 (1717) | +2.8 [+0.5, +5.1] |
| 14B | Qwen3-4B | 53.8 (1382) | 55.1 (1354) | +1.3 [−1.0, +3.6] |

For reference, Jev scores 56.8 with the 8B executor and 58.1 with the 14B.

- GRPO's gain over the prompted controller **shrinks as the controller grows**: very large at 0.6B, small at 1.7B,
  and none at 4B.
- Every GRPO controller **trails Jev** by 1.4 to 3.5 points.
- GRPO mostly learns to CONTINUE and rarely backtracks. The 0.6B and 1.7B policies almost never choose BACKTRACK.

### Follow-up: smaller token penalty and an entropy bonus

Retraining with `λ = 0.05` and an entropy coefficient of 0.005 (both picked on calibration) raises all four cells by
+0.3 to +2.3 points, though none of the three primary contrasts is significant after Holm adjustment. This is
**exploratory**, because these test splits had already been seen in the Phase 1 and 2 reports.

| Executor | Controller | Phase 2 GRPO | New GRPO | Δ | Jev |
|---|---|---:|---:|---:|---:|
| 8B | Qwen3-1.7B | 55.4 | **57.1** | +1.7 | 56.8 |
| 8B | Qwen3-4B | 53.7 | **55.9** | +2.3 | 56.8 |
| 14B | Qwen3-1.7B | 55.0 | **57.2** | +2.2 | 58.1 |
| 14B | Qwen3-4B | 55.1 | **55.4** | +0.3 | 58.1 |

The new 1.7B controllers are statistically level with Jev. The 8B one gets there by branching far more often: 91% of
problems use BRANCH, compared with 12% before.

Full tables, paired contrasts and action statistics are in `results/final/{phase1,phase2,intervention}/report.md`.
Figures are in [`figures/`](figures/).

**Caveats:** each cell has one training seed and one evaluation seed, so the CIs cover problem sampling only.

## Running the code

```bash
# Main environment
uv pip install -e '.[dev,rl]'
pytest

# Executor server (separate venv for vLLM)
scripts/setup_vllm_env.sh            # one time
scripts/serve_vllm.sh                # 127.0.0.1:8000

# Jev access (hosted controller): set JEV_API_KEY in .env (never commit it)
cp .env.example .env

# Train a multi-turn GRPO controller
python scripts/rl/train_grpo.py --mode multi --train-config configs/rl_train_phase3.yaml

# Final held-out evaluation and reports
scripts/run_final_phase1.sh          # static baselines, Jev, memory arms
scripts/run_final_phase2.sh e8       # prompted + GRPO controllers (e8 / e14 block)
scripts/run_final_intervention.sh    # follow-up GRPO runs
python scripts/final/phase1_report.py
python scripts/final/phase2_report.py
python scripts/final/make_figures.py
```

Configs are in `configs/`. The frozen action rules are in `configs/actions_frozen.yaml`, method arms in
`configs/methods/`, and GRPO settings in `configs/rl_train*.yaml`. Each run writes
`results/runs/<timestamp>_<method>/` with `predictions.jsonl`, `summary.json` and `config.json`.
