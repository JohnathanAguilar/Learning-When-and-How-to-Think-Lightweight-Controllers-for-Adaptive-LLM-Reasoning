# Week checkpoints

## Week 1 — Jev feasibility check (2026-11-08): **GO**

Run: `results/runs/20261108-090222_jev_feasibility/` (`report.json`, `calls.jsonl`; gitignored).
Command: `python scripts/check_jev_access.py --n 10` — 24 states from 10 GSM8K **train** reference
solutions (prefixes cut early/mid/late; ~half with one planted wrong number). 116 calls, $0.003 total.

| Check | Result |
|---|---|
| Auth / version | OK. Pinned `jev-1.14.0`; `jev-latest` currently also serves `jev-1.14.0`. |
| 5-way `choice` | 24/24 valid, in-set choices. |
| Action masks | 15/15 choices inside the masked subset (incl. single-option `ANSWER`). |
| Latency | p50 0.10 s, p95 0.15 s (concurrency 1); same at concurrency 4; 0 retries, no 429/529. Negligible vs a Qwen segment. |
| Cost | ~618 input tokens/decision without memory ($0.026 / 1k decisions); ~1,037 with 3 memories ($0.044 / 1k). |
| Long context | >64k-token state → clean `400 max_tokens_exceeded`, no retry. |

Findings to carry forward (not pass/fail):
- **Not exactly deterministic:** identical requests give the same top choice but probabilities vary by up to ~0.02. Log every decision; don't assume bitwise reruns.
- **Option-order sensitivity:** top choice changed in 2/10 reordered requests. Fix the criteria order (`criteria_for` uses canonical order) across all methods.
- **Ignores the budget field:** P(ANSWER) barely moves as `remaining_budget_tokens` drops 2000 → 20 (rose in 2/5). Budget must be enforced by our hard rules (forced `ANSWER`), not left to Jev; may need clearer state wording.
- **Never picks `BRANCH`:** max P(BRANCH) = 0.02 across five-way calls. Adaptive branching (H3) may be inert without memory evidence or better criteria wording — check early in Week 2.
- **Responds to errors:** planted-error states drew `VERIFY`/`BACKTRACK` (4/10); clean states never did (CONTINUE 9, ANSWER 5).
- **Premature `ANSWER`:** some clean *mid* prefixes got ANSWER at p≈0.93. Needs an eligibility/minimum-steps rule or better state serialization.
- Probabilities are not treated as calibrated (plan §6.6).

## Week 1 — Benchmark decision rule (pre-registered 2026-11-08, before any pilot ran)

- Deciding baseline: **B0b** (prompted CoT, thinking off) — the controller will steer non-thinking
  step-wise reasoning (plan §4.3). B0a reported for reference only.
- Rule: if B0b GSM8K-dev accuracy **≥ 90%**, switch the primary benchmark to **MATH-500**, provided
  B0b MATH-dev accuracy is in **[35%, 85%]** and truncation **≤ 5%**. Otherwise keep GSM8K.
- Data: GSM8K-dev = 150 GSM8K **train** IDs; MATH-dev = 150 MATH **train** IDs stratified by
  level × subject. MATH-500 (⊂ MATH test) and GSM8K test are not touched.
- Already-seen test items: GSM8K test_0000–test_0049 (B0a smoke run, 2026-11-03) →
  `data/splits/gsm8k_test_seen.json`.

## Week 1 — Benchmark pilot result (2026-11-08): **switch primary benchmark to MATH-500**

Qwen3-8B-AWQ, seed 0, 150 dev items each (train-split manifests only; 0 test ids; verified).
Runs: `results/runs/20261108-16{1610,1646,1917,2619}_*` (gitignored). Log: `results/logs/pilot_step2.log`.

| Run | Accuracy [Wilson 95%] | Truncated | Mean out tokens | Median latency |
|---|---|---|---|---|
| **B0b GSM8K-dev** (max 2048) | **96.0%** [91.5, 98.2] | 0% | 252 | 2.5 s |
| **B0b MATH-dev** (max 4096) | **80.0%** [72.9, 85.6] | 3.3% | 988 | 7.6 s |
| B0a GSM8K-dev (thinking, max 8192) | 96.0% [91.5, 98.2] | 0.7% | 2,415 | 31 s |
| B0a MATH-dev (thinking, max 8192) | 80.7% [73.6, 86.2] | 21.3% | 4,846 | 104 s |

B0b MATH by level: L1 100%, L2 96%, L3 87%, L4 77%, **L5 62%** (n = 11/27/31/39/42).

**Decision (pre-registered rule):** B0b GSM8K 96% ≥ 90% → switch; B0b MATH 80% ∈ [35, 85] ✓;
truncation 3.3% ≤ 5% ✓ → **MATH-500 is the primary benchmark.** Memory/dev data come from MATH train.

Grader audit: all 30 B0b-MATH rejections reviewed by hand — all genuinely wrong (incl. near misses
0.416 vs 2−π/2, √54 vs 5√2). All 25 accepted-but-textually-different answers across both MATH
runs are genuine equivalents (\dfrac/\frac, 90^\circ/90, `p(x) = …`). No string fallback was needed.

Caveats / follow-ups:
- 80% is close to the 85% upper bound, and MATH *train* may be partly memorized by Qwen3, so
  MATH-500 (test) accuracy could differ. Headroom is concentrated in Levels 4–5.
- Thinking mode (B0a) gives no accuracy gain at ~5× the tokens and ~14× latency, and truncates 21%
  on MATH (> the 10% threshold). If B0a stays in the paper, raise its budget (needs max_model_len
  > 12,288) or report it as budget-limited.
- B0b uses only ~1k tokens on MATH, which leaves room for VERIFY/BRANCH interventions under a matched budget.
