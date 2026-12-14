# Final test: GRPO with a smaller token penalty and an entropy bonus

Five held-out splits (2,163 questions), eval seed 0, same method config, budgets and splits as Phase 2 (`scripts/run_final_intervention.sh`). New arms use each run's predeclared `adapter_best/` (training: reward lambda 0.05, entropy coefficient 0.005; both picked on calibration, `results/rl/intervention/pick_*.json`). Other arms are the Phase 1/2 runs of the same executor. Accuracy in %; 95% paired bootstrap CIs over problem IDs; the macro mean weights each split equally.

**Caveat:** these splits were already used in the Phase 1/2 reports that motivated this follow-up, so the results are an exploratory follow-up, not an independent confirmation. One training seed and one eval seed per cell.

## 1. Accuracy and cost

| Executor | Arm | MATH-1000 | Game24 | Comp math | Olympiad | Countdown | **5-split macro** | Tokens / q (macro) | Truncated % | Errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8B | CONTINUE-only | 84.0 | 39.0 | 26.4 | 53.6 | 63.2 | **53.2** | 1841 | 14.9 | 0 |
| 8B | Jev (no memory) | 83.5 | 52.0 | 27.0 | 53.8 | 67.8 | **56.8** | 2332 | 12.8 | 0 |
| 8B | Prompted 1.7B | 83.4 | 34.0 | 25.8 | 51.6 | 65.2 | **52.0** | 1877 | 3.7 | 0 |
| 8B | Phase 2 GRPO 1.7B (iter 15) | 84.7 | 44.0 | 27.6 | 54.8 | 65.8 | **55.4** | 2024 | 12.3 | 0 |
| 8B | **New GRPO 1.7B (iter 20)** | 86.2 | 49.0 | 27.6 | 56.2 | 66.2 | **57.1** | 2836 | 10.4 | 0 |
| 8B | CONTINUE-only | 84.0 | 39.0 | 26.4 | 53.6 | 63.2 | **53.2** | 1841 | 14.9 | 0 |
| 8B | Jev (no memory) | 83.5 | 52.0 | 27.0 | 53.8 | 67.8 | **56.8** | 2332 | 12.8 | 0 |
| 8B | Prompted 4B | 83.0 | 48.0 | 23.9 | 53.0 | 65.5 | **54.7** | 1483 | 4.3 | 0 |
| 8B | Phase 2 GRPO 4B (iter 55) | 83.8 | 42.0 | 25.2 | 51.6 | 65.8 | **53.7** | 1497 | 5.1 | 0 |
| 8B | **New GRPO 4B (iter 69)** | 83.4 | 49.0 | 25.8 | 54.0 | 67.5 | **55.9** | 1666 | 6.0 | 0 |
| 14B | CONTINUE-only | 84.9 | 36.0 | 28.2 | 58.4 | 65.5 | **54.6** | 1596 | 10.7 | 0 |
| 14B | Jev (no memory) | 85.8 | 47.0 | 30.1 | 58.2 | 69.2 | **58.1** | 2117 | 9.2 | 0 |
| 14B | Prompted 1.7B | 84.6 | 25.0 | 28.8 | 57.6 | 65.2 | **52.3** | 1753 | 2.5 | 0 |
| 14B | Phase 2 GRPO 1.7B (iter 55) | 85.3 | 35.0 | 29.4 | 59.4 | 66.0 | **55.0** | 1717 | 9.8 | 0 |
| 14B | **New GRPO 1.7B (iter 5)** | 86.8 | 40.0 | 30.7 | 59.0 | 69.5 | **57.2** | 2280 | 5.5 | 0 |
| 14B | CONTINUE-only | 84.9 | 36.0 | 28.2 | 58.4 | 65.5 | **54.6** | 1596 | 10.7 | 0 |
| 14B | Jev (no memory) | 85.8 | 47.0 | 30.1 | 58.2 | 69.2 | **58.1** | 2117 | 9.2 | 0 |
| 14B | Prompted 4B | 85.5 | 33.0 | 28.8 | 54.6 | 67.0 | **53.8** | 1382 | 2.9 | 0 |
| 14B | Phase 2 GRPO 4B (iter 50) | 84.2 | 37.0 | 30.1 | 56.8 | 67.2 | **55.1** | 1354 | 3.7 | 0 |
| 14B | **New GRPO 4B (iter 20)** | 85.1 | 36.0 | 30.7 | 58.4 | 66.8 | **55.4** | 1420 | 4.2 | 0 |

## 2. Paired contrasts

Per-split cells: Δ points, then fixes / breaks; the exact McNemar p is shown when < 0.05 (unadjusted).

### 2a. Primary (fixed before results, Holm-adjusted over 3)

| Executor | Contrast | Δ macro (pts) | 95% CI | p (perm.) | p Holm | Δ tokens / q | Δ MATH-1000 (fix/brk) | Δ Game24 (fix/brk) | Δ Comp math (fix/brk) | Δ Olympiad (fix/brk) | Δ Countdown (fix/brk) |
|---|---|---:|---|---:|---:|---:|---|---|---|---|---|
| 8B | New GRPO 1.7B − Phase 2 GRPO 1.7B | +1.7 | [-0.4, +3.7] | 0.1063 | 0.1171 | +812 | +1.5 (35/20) | +5.0 (12/7) | +0.0 (7/7) | +1.4 (19/12) | +0.5 (9/7) |
| 8B | New GRPO 4B − Phase 2 GRPO 4B | +2.3 | [+0.4, +4.2] | 0.0234 | 0.0702 | +168 | -0.4 (24/28) | +7.0 (13/6) | +0.6 (4/3) | +2.4 (26/14) | +1.8 (12/5) |
| 14B | New GRPO 1.7B − Phase 2 GRPO 1.7B | +2.2 | [+0.0, +4.4] | 0.0585 | 0.1171 | +563 | +1.5 (34/19) | +5.0 (13/8) | +1.2 (11/9) | -0.4 (21/23) | +3.5 (21/7, p=0.013) |

### 2b. Exploratory (unadjusted)

| Executor | Contrast | Δ macro (pts) | 95% CI | p (perm.) | Δ tokens / q | Δ MATH-1000 (fix/brk) | Δ Game24 (fix/brk) | Δ Comp math (fix/brk) | Δ Olympiad (fix/brk) | Δ Countdown (fix/brk) |
|---|---|---:|---|---:|---:|---|---|---|---|---|
| 8B | New GRPO 1.7B − Jev (no memory) | +0.2 | [-1.7, +2.1] | 0.8071 | +504 | +2.7 (49/22, p=0.002) | -3.0 (6/9) | +0.6 (7/6) | +2.4 (31/19) | -1.5 (8/14) |
| 8B | New GRPO 1.7B − Prompted 1.7B | +5.0 | [+2.9, +7.2] | 0.0001 | +959 | +2.8 (38/10, p=0.000) | +15.0 (20/5, p=0.004) | +1.8 (7/4) | +4.6 (37/14, p=0.002) | +1.0 (9/5) |
| 8B | New GRPO 1.7B − CONTINUE-only | +3.8 | [+1.8, +5.9] | 0.0005 | +995 | +2.2 (38/16, p=0.004) | +10.0 (16/6) | +1.2 (7/5) | +2.6 (27/14) | +3.0 (15/3, p=0.008) |
| 8B | New GRPO 4B − Jev (no memory) | -0.9 | [-3.3, +1.6] | 0.4837 | -666 | -0.1 (26/27) | -3.0 (13/16) | -1.2 (7/9) | +0.2 (23/22) | -0.2 (15/16) |
| 8B | New GRPO 4B − Prompted 4B | +1.2 | [-0.8, +3.3] | 0.2313 | +183 | +0.4 (38/34) | +1.0 (10/9) | +1.8 (7/4) | +1.0 (28/23) | +2.0 (14/6) |
| 8B | New GRPO 4B − CONTINUE-only | +2.7 | [+0.6, +4.8] | 0.0141 | -176 | -0.6 (22/28) | +10.0 (16/6) | -0.6 (6/7) | +0.4 (22/20) | +4.2 (24/7, p=0.003) |
| 14B | New GRPO 1.7B − Jev (no memory) | -0.9 | [-3.0, +1.3] | 0.4326 | +163 | +1.0 (32/22) | -7.0 (7/14) | +0.6 (7/6) | +0.8 (31/27) | +0.2 (14/13) |
| 14B | New GRPO 1.7B − Prompted 1.7B | +4.9 | [+3.1, +6.9] | 0.0001 | +527 | +2.2 (31/9, p=0.001) | +15.0 (16/1, p=0.000) | +1.8 (8/5) | +1.4 (25/18) | +4.2 (24/7, p=0.003) |
| 14B | New GRPO 1.7B − CONTINUE-only | +2.6 | [+0.4, +4.9] | 0.0255 | +684 | +1.9 (38/19, p=0.016) | +4.0 (14/10) | +2.5 (9/5) | +0.6 (27/24) | +4.0 (22/6, p=0.004) |
| 14B | New GRPO 4B − Jev (no memory) | -2.7 | [-5.1, -0.3] | 0.0284 | -697 | -0.7 (19/26) | -11.0 (10/21) | +0.6 (5/4) | +0.2 (23/22) | -2.5 (9/19) |
| 14B | New GRPO 4B − Prompted 4B | +1.6 | [-0.4, +3.7] | 0.1263 | +38 | -0.4 (31/35) | +3.0 (11/8) | +1.8 (6/3) | +3.8 (37/18, p=0.014) | -0.2 (13/14) |
| 14B | New GRPO 4B − CONTINUE-only | +0.8 | [-1.4, +2.9] | 0.4857 | -176 | +0.2 (25/23) | +0.0 (12/12) | +2.5 (6/2) | +0.0 (23/23) | +1.2 (17/12) |

### 2c. Added cell, trained after the first results were read (unadjusted)

| Executor | Contrast | Δ macro (pts) | 95% CI | p (perm.) | Δ tokens / q | Δ MATH-1000 (fix/brk) | Δ Game24 (fix/brk) | Δ Comp math (fix/brk) | Δ Olympiad (fix/brk) | Δ Countdown (fix/brk) |
|---|---|---:|---|---:|---:|---|---|---|---|---|
| 14B | New GRPO 4B − Phase 2 GRPO 4B | +0.3 | [-1.5, +2.2] | 0.7337 | +65 | +0.9 (27/18) | -1.0 (7/8) | +0.6 (5/4) | +1.6 (22/14) | -0.5 (9/11) |

## 3. Controller actions (all splits)

| Executor | Arm | Decisions / q | CONTINUE | BRANCH | BACKTRACK | ANSWER | Q with BRANCH | Q with BACKTRACK |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8B | Jev (no memory) | 6.24 | 83.7 | 3.3 | 5.5 | 7.5 | 20.7 | 23.0 |
| 8B | Prompted 1.7B | 7.71 | 76.5 | 12.3 | 0.2 | 11.1 | 94.7 | 1.2 |
| 8B | Phase 2 GRPO 1.7B | 5.68 | 96.0 | 2.2 | 0.0 | 1.8 | 12.3 | 0.2 |
| 8B | New GRPO 1.7B | 9.02 | 86.8 | 10.0 | 0.0 | 3.2 | 90.6 | 0.4 |
| 8B | Jev (no memory) | 6.24 | 83.7 | 3.3 | 5.5 | 7.5 | 20.7 | 23.0 |
| 8B | Prompted 4B | 5.72 | 69.6 | 4.8 | 11.4 | 14.3 | 27.2 | 55.8 |
| 8B | Phase 2 GRPO 4B | 5.46 | 76.9 | 3.2 | 6.5 | 13.4 | 17.7 | 30.4 |
| 8B | New GRPO 4B | 5.95 | 78.4 | 3.4 | 7.9 | 10.3 | 20.4 | 38.2 |
| 14B | Jev (no memory) | 5.99 | 83.3 | 3.3 | 5.7 | 7.7 | 20.0 | 22.3 |
| 14B | Prompted 1.7B | 7.33 | 75.5 | 12.9 | 0.1 | 11.4 | 94.5 | 1.0 |
| 14B | Phase 2 GRPO 1.7B | 5.50 | 93.8 | 3.2 | 0.2 | 2.8 | 17.7 | 1.2 |
| 14B | New GRPO 1.7B | 8.40 | 83.4 | 11.1 | 0.2 | 5.3 | 92.9 | 1.3 |
| 14B | Jev (no memory) | 5.99 | 83.3 | 3.3 | 5.7 | 7.7 | 20.0 | 22.3 |
| 14B | Prompted 4B | 5.49 | 69.2 | 5.1 | 11.2 | 14.5 | 27.8 | 52.9 |
| 14B | Phase 2 GRPO 4B | 5.30 | 81.8 | 3.1 | 3.4 | 11.7 | 16.4 | 16.8 |
| 14B | New GRPO 4B | 5.42 | 79.8 | 3.3 | 6.1 | 10.8 | 17.9 | 29.2 |

Per-split action rates are in `actions.csv`.
