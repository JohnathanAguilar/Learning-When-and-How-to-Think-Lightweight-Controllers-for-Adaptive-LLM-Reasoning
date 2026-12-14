# Final evaluation: experiment phases

Every arm runs on the five final held-out splits (2,163 questions; built by `scripts/make_heldout_splits.py`,
audit in `data/splits/heldout_audit.json`), with identical question IDs and one predeclared evaluation seed
(seed 0, decided 2026-11-29). Configurations are frozen before any held-out result is viewed.

| Split | Size |
|---|---:|
| `math_heldout_1000` | 1,000 |
| `game24_heldout` | 100 |
| `compmath_heldout` | 163 |
| `olympiad_heldout` | 500 |
| `countdown_heldout` | 400 |

## Phase 1: Experience-guided reasoning, Jev and static baselines

| Family | Configurations | Arms |
|---|---|---:|
| Experience-guided (8B executor) | Jev with no memory, question memory, state memory and random memory | 4 |
| Static baselines | CoT, CONTINUE-only and fixed two paths, each with the 8B and 14B executors | 6 |
| Jev | Full v2 with the 8B and 14B executors, plus no-BRANCH and no-BACKTRACK versions | 2 + 4 |

## Phase 2: Prompted Qwen and multi-turn GRPO

| Family | Configurations | Arms |
|---|---|---:|
| Prompted Qwen (B4) | 8B and 14B executors × 0.6B, 1.7B and 4B controllers | 6 |
| Multi-turn GRPO | The same 6 combinations, using each run's `best/` adapter | 6 |

## Phase 3: Everything else

| Family | Configurations | Arms |
|---|---|---:|
| LinUCB (B3) | One with the 8B executor, one with the 14B | 2 |
| Single-intervention GRPO (B6) | Minimum: the 1.7B controller with both executors; ideally all 6 cells | 2–6 |
| Ablations | Run on 8B/1.7B and on the best configuration chosen on calibration. A1: no BRANCH. A2: no BACKTRACK. A3: no compute penalty. A4: fixed vs. learned rollback checkpoint. A5: CONTINUE/ANSWER only. A6: single vs. multi-turn (from B6). A7: warm-start only (B5) vs. warm-start + GRPO | ~7–14 |
| Drift check | A fresh Jev anchor in every evaluation session, across all three phases | per session |
