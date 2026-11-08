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

## Week 1 — Stepwise executor fidelity rule (pre-registered 2026-11-08, before the run)

CONTINUE-only stepwise policy (same B0b prompt/sampling, paragraph-level `/v1/completions` calls,
steps of ≥120 tokens, 4096-token budget) on the 150 MATH-dev items must reproduce B0b:
accuracy within **±5 points of 80.0%** and mean completion tokens within **±15% of 988**.
Also reported: steps/problem (target median 6–10), calls, uncached prompt tokens, wall-clock overhead.
Plus go/no-go: `scripts/smoke_test.py` resume / rollback / fork checks must all pass.

## Week 1 — Stepwise executor result (2026-11-08): **PASS (go)**

Smoke test (`scripts/smoke_test.py`, live server): **8/8 PASS** — header == Qwen3 chat template;
every call's prompt == header + exact prefix (sha1); lossless serialize/reload + resume; rollback to
checkpoint 1; fork at checkpoint 2 with independent continuations. Resume prefix 784/793 tokens cached.

Fidelity (`results/runs/20261108-172531_stepwise_continue_only_math`, 150 MATH-dev):

| | B0b (single call) | Stepwise CONTINUE-only | Rule |
|---|---|---|---|
| Accuracy | 80.0% [72.9, 85.6] | **80.7%** [73.6, 86.2] | ±5 pts ✓ |
| Mean completion tokens | 988 | **952** (−3.7%) | ±15% ✓ |
| Truncated (4096 budget) | 3.3% | 4.7% | — |
| Wall clock (150 items, conc. 16) | 148 s | 186 s (+26%) | — |

Paired: both correct 110, stepwise-only 11, B0b-only 10 → symmetric disagreement (sampling noise).
Calls ≈ 44/problem; 98.9% of prompt tokens served from prefix cache (71k uncached of 6.35M).
Steps/problem: median **5** (max 31) — below the 6–10 target; step ends: 929 boundary, 143 eos, 7 budget,
0 forced. Hand-read 5 states: boundaries fall between paragraphs, never mid-sentence/equation;
joined steps == generated text in all records.

Follow-ups: tune `step_tokens` (e.g. 80–100) on dev if more decision points are wanted
(`max_decisions_per_path: 8` already caps long solutions); report cost as completion + uncached prompt tokens.

## Week 1 — Action audit rules (pre-registered 2026-11-08, before the run)

`configs/methods/action_audit.yaml` (scripted: decision 1 VERIFY, 2 BRANCH, 4 ANSWER on path 0) on the
first 30 MATH-dev items. Pass if: verifier verdict parse rate ≥ 95%; ANSWER finalizations (chosen or
budget-forced) produce a closed, extractable \boxed{} ≥ 95%; 0 executor errors; selector always returns
one of the candidate answers. Then hand-audit 10 VERIFY outputs, 5 branches, 5 ANSWER finalizations.
The audit's accuracy is NOT a method result (ANSWER at decision 4 truncates reasoning on purpose).

## Week 1 — Actions, answer selector, B1 (2026-11-08)

**Action audit: PASS** (`results/runs/20261108-174456_action_audit_math`, 30 MATH-dev, scripted policy).
Verdict parse 100% (30/30); ANSWER closed/extractable 100% (22: 20 chosen, 2 budget-forced); 0 errors;
selector always returned a candidate (agree 18, judged 12); all 30 problems branched (2 paths).
Live `scripts/smoke_test.py --actions`: 15/15 PASS. 87 offline tests pass.

**B1 fixed two-path (`results/runs/20261108-174615_b1_fixed_parallel_math`, 150 MATH-dev):**

| | Accuracy [Wilson 95%] | Mean completion tokens | Wall clock |
|---|---|---|---|
| B0b (single call) | 80.0% [72.9, 85.6] | 988 | 148 s |
| Stepwise CONTINUE-only | 80.7% [73.6, 86.2] | 952 | 186 s |
| **B1 (2 paths + selector)** | **86.0%** [79.5, 90.7] | 1,973 | 337 s |

Path 0 alone 81.3%, path 1 alone 78.7%, oracle (either path correct) 90.7%. Paths agreed on 108/150;
42 went to the judge: 32 had exactly one correct path and the judge picked it in 25 (78%); the other 10
had both paths wrong (genuine disagreements — no missed equivalences). By level: L5 69% (B0b 62%).
B1 = +6.0 points over B0b at ~2× generated tokens — the bar adaptive methods must beat per token.

**Findings to carry forward:**
- **VERIFY is close to a rubber stamp.** Audit: 30/30 CORRECT (all on step 0, mostly problem restatement).
  Probe (`scripts/probe_verifier.py`, 20 real step-2 states from the B1 run, clean vs one planted wrong
  number): detected 3/20 planted errors (15%), false alarm 1/20 (5%). Some planted numbers may not be
  load-bearing, but clear errors (wrong discriminant, expansion) were passed. Before relying on VERIFY
  (and BACKTRACK, which depends on it): try a stronger checker (recompute-the-step prompt, thinking-mode
  checker, or step shown in isolation) and re-run the probe. Decide before the Week 2 freeze.
- **BRANCH by plain resampling adds little late in short solutions:** in the audit, branches at
  checkpoint 2 of easy problems produced near-identical continuations. B1's gain comes from independent
  paths from checkpoint 0. Consider `branch_mode: steer` or earlier branch points; matters for H3.
- ANSWER finalization bug found in audit and fixed: when the model writes `\boxed{2(a+b+c)} = … = \boxed{2}`
  the last complete box is now used (regression test added).

## Week 1 — B2 (Jev, no memory) pilot rules (pre-registered 2026-11-08, before the run)

`configs/methods/b2_jev_adaptive.yaml` on the first 30 MATH-dev items. Go if: ≥ 99% of Jev decisions
valid/in-set; Jev fallback rate ≤ 2%; 0 executor errors; Jev latency < 10% of summed problem latency.
Report action mix (overall / by step), branch rate, ANSWER timing and accuracy, Jev cost; hand-audit 10
decision traces. No controller mitigations are applied (premature ANSWER etc. is measured, not fixed).
Then run all 150 MATH-dev and compare with B0b 80.0%, CONTINUE-only 80.7%, B1 86.0%.

## Week 1 — B2 (Jev, no memory) result (2026-11-08): pipeline GO; no gain over baselines

Pilot (30 MATH-dev, `results/runs/20261108-180239_b2_jev_adaptive_math`): **PASS** — 113/113 Jev
decisions valid, 0 fallbacks, 0 errors, Jev latency 7.1% of problem latency.

Full run (150 MATH-dev, `results/runs/20261108-180324_b2_jev_adaptive_math`):

| MATH-dev (150) | Accuracy [Wilson 95%] | Mean / median tokens | Wall |
|---|---|---|---|
| B0b | 80.0% [72.9, 85.6] | 988 / — | 148 s |
| Stepwise CONTINUE-only | 80.7% [73.6, 86.2] | 952 / 594 | 186 s |
| B1 (2 paths + selector) | 86.0% [79.5, 90.7] | 1,973 | 337 s |
| **B2 (Jev, no memory)** | **78.0%** [70.7, 83.9] | 1,013 / 533 | 199 s |

Paired vs CONTINUE-only: B2-only correct 7, CONTINUE-only correct 11 (difference within noise).
Paired vs B1: 5 vs 17. Jev: 753 calls (5.0/problem), $0.031 total, 0 fallbacks, 3.8% of latency.
Choices: CONTINUE 602, VERIFY 63, ANSWER 76, BRANCH 12 (branch rate 8%).

Findings:
- **Premature ANSWER is B2's main failure mode.** 72 voluntary ANSWERs came before the model had boxed
  an answer; vs CONTINUE-only on the same problems B2 lost 10 and gained 4 (net −6 ≈ the whole gap).
  Median tokens fall (533 vs 594) but accuracy does not improve.
- **VERIFY on real states fires more INCORRECT** (27/63) than on the planted-error probe — it's not
  silent, but its precision is unknown (some flagged problems still ended correct). Mean tokens rise
  (1,013) because verifier calls and post-verification rework are charged to the budget.
- **Jev does branch on real MATH states** (12/150), unlike the feasibility check; too rare to matter.
- This is the expected no-memory baseline: B2 ≈ CONTINUE-only < B1. The paper's question is whether
  question-level (B3) or state-level (M) retrieved experience improves on B2 — Week 2.
- Any mitigation (e.g. minimum steps or a "final value computed" condition before ANSWER) must be chosen
  on dev only and applied to every controller (B2/B3/M/A2) identically.

**Week 1 status: complete.** All go/no-go items passed (Jev access; Qwen resumes saved prefixes;
Jev's typed choices execute end to end). Open risks for Week 2: weak verifier, premature ANSWER,
rare BRANCH, B1 sets a high bar (+6 pts at 2× tokens).

## Exploratory benchmark run on test sets (2026-11-08) — test data now SEEN

Requested by the project owner before the Week 2 freeze: current systems **B0b, B1, B2** on
**MATH-500 (all 500), AIME 2024 (30), Game of 24 (ToT test rows 900–999), GPQA Diamond (198, once HF
access is granted)**. Manifests: `data/splits/{math500_seen,aime2024_seen,game24_test,gpqa_diamond_seen}.json`.
Rules: these results are **exploratory** and must be disclosed as pre-freeze in the paper; no prompt,
budget, rule or action change may be selected using them (dev data only). Final Week 3 numbers are
re-run under the frozen configuration.
Budgets: MATH-500 / Game24 / GPQA use the standard configs (B0b 4096; B1 4096 per path; B2 6144 total,
4096 per path). AIME 2024 uses `--path-tokens 8192` for all three (B0b 8192; B1 8192 per path;
B2 12288 total, 8192 per path) because AIME needs longer reasoning.

### Results — exploratory pre-freeze benchmark (test sets, SEEN) — 2026-11-08

Run log: `results/logs/benchmark_seen.log`. 0 executor errors across all 12 runs. Jev total ≈ $0.24.

| Benchmark (n) | B0b | B1 (2 paths) | B2 (Jev, no memory) |
|---|---|---|---|
| MATH-500 (500) | 82.8% [79.2, 85.9] · 905 tok | 82.8% [79.2, 85.9] · 1,753 tok | 77.4% [73.5, 80.8] · 912 tok |
| AIME 2024 (30), 8192/path | 30.0% [16.7, 47.9] · 4,171 tok | 36.7% [21.9, 54.5] · 6,697 tok | 23.3% [11.8, 40.9] · 4,883 tok |
| Game of 24 (100) | 56.0% [46.2, 65.3] · 1,940 tok | 61.0% [51.2, 70.0] · 4,344 tok | 60.0% [50.2, 69.1] · 3,213 tok |
| GPQA Diamond (198) | 46.0% [39.2, 52.9] · 1,476 tok | 44.4% [37.7, 51.4] · 3,011 tok | 33.8% [27.6, 40.7] · 1,860 tok |

Observations:
- **B2 (Jev, no memory) is below B0b on MATH-500 (−5.4), AIME (−6.7, n=30), GPQA (−12.2)**; it is
  close to B1 on Game24 at ~25% fewer tokens. Consistent with MATH-dev (B2 78.0% vs B0b 80.0%).
- **B1 gives no gain on MATH-500** (82.8% = B0b) despite +6 on MATH-dev — the dev gain did not transfer;
  small gains on AIME/Game24 are within noise.
- **GPQA B2 diagnosis:** (1) the ANSWER injection (`Therefore, the final answer is $\boxed{`) is
  math-specific — 21/120 GPQA finalizations wrote a value instead of a letter, all graded wrong;
  (2) Jev chose VERIFY 488 times and the checker said INCORRECT 268 times (55%), injecting "let me fix
  it" notes into mostly-correct reasoning. 22 of B2's 42 losses vs B0b ended by a voluntary ANSWER.
- Game24 is call-heavy for stepwise methods (many one-line paragraphs): B1 took 40 min wall.
- AIME: 2-path runs at 8192/path saturate the 16 GB GPU KV cache (B1 41 min); B0b truncated 8/30.

Implications (fixes must be validated on dev data, not on these test results):
- Make ANSWER finalization format-aware (task-specific answer stem, e.g. "the correct choice is
  $\boxed{" for multiple choice) — a generic bug fix, disclosed.
- The verifier is unreliable in both directions (misses planted math errors; flags 55% of GPQA steps):
  it is the top pre-freeze fix, together with the premature-ANSWER rule.
