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

## Pre-freeze fixes (started 2026-11-08) — selection rules pre-registered before any comparison

Dev sets added: `gpqa_dev` (100 of the 250 GPQA-main questions not in Diamond; 0 text overlap) and
`game24_dev` (rows 800–899). Test manifests are never used for these choices.

1. **Format-aware ANSWER** (bug fix): answer stems per grader. Forced-ANSWER check (decision 2, 30 dev
   items): Game24 30/30 parseable; GPQA 14/29 letters with "the correct choice is $\boxed{" → changed to
   "the letter of the correct choice (A, B, C, or D) is $\boxed{" → **29/29 letters**. PASS (≥ 95%).
2. **Verifier selection rule:** candidates V0 (current), V1 recompute (non-thinking, ≤ 512 tok), V2
   recompute with thinking (≤ 1536 tok). Probe: 50 MATH-dev states, error planted in the number after the
   last "=" of step 2 (clean vs planted); plus clean-only false alarms on 50 gpqa_dev states. Choose max
   (detection − false alarm) on MATH subject to MATH FA ≤ 10%, GPQA FA ≤ 15%, mean checker tokens
   ≤ 1,000; ties within 0.05 → cheaper. If no candidate reaches J ≥ 0.30 → VERIFY disabled in the frozen
   action set.
3. **ANSWER timing rule:** candidates A0 (forced stem), A1 (soft finish ≤ 256 tok, then stem), A2
   (ANSWER needs ≥ 3 reasoning steps). B2 on MATH-dev (150), gpqa_dev (100), game24_dev (100) with the
   selected verifier. Choose the highest mean dev accuracy; if the top two are within 1.5 points, the
   one with fewer mean tokens.

**Verifier selection result (rule applied mechanically):** logs `results/logs/probe_verifier/`,
`results/logs/probe_verifier_selection.log`.

| Candidate | MATH detection | MATH FA | J | GPQA FA (≤15%) | mean tokens MATH / GPQA (≤1000) | parse MATH / GPQA | eligible |
|---|---|---|---|---|---|---|---|
| V0 current | 30% | 8% | 0.22 | 18% ✗ | 39 / 39 | 98% / 96% | no |
| V1 recompute | 38% | 6% | 0.32 | 34% ✗ | 157 / 60 | 88% / 98% | no |
| V2 recompute + thinking | 46% | 8% | 0.38 | 10% | 938 / 1,174 ✗ | 81% / 44% | no |

→ **No candidate satisfies all constraints → VERIFY is disabled in the frozen action set** (Stage A =
CONTINUE / BRANCH / ANSWER; BACKTRACK stays masked). V2 was the near-miss: its GPQA false-alarm rate is
low only because 56% of its GPQA outputs had no parseable verdict (thinking exhausted the limit). Not
relaxed post hoc. Implication for the paper: the frozen Qwen3-8B cannot serve as a reliable step
checker under a bounded cost; VERIFY/BACKTRACK are reported as a negative finding.

**ANSWER-timing result on the 3 dev sets** (`results/logs/prefreeze_answer_timing.log`):

| Candidate | MATH-dev | gpqa_dev | game24_dev | mean acc | mean tok | MATH early-ANSWER lost / gained vs CONTINUE-only |
|---|---|---|---|---|---|---|
| A0 forced stem | 78.0% | 41.0% | 70.0% | 63.0% | 1,774 | 10 / 2 |
| A1 soft finish | 81.3% | 42.0% | 70.0% | 64.4% | 1,817 | 2 / 0 |
| A2 min 3 steps | 74.0% | 42.0% | 67.0% | 61.0% | 1,820 | 13 / 1 |

Pre-registered rule → A1 leads A0 by 1.44 pts (< 1.5) → tie-break on tokens → **A0**. Because A1 cuts
the targeted early-ANSWER losses from 10 to 2, the project owner chose (2026-11-09) to resolve the
near-tie with more dev data instead of overriding. **Fresh rule, written before the run:** A0 vs A1 on a
new disjoint MATH-train slice `math_dev2` (150, stratified like math_dev; excluded from the memory pool);
the candidate with the higher **pooled MATH accuracy over math_dev ∪ math_dev2 (300)** is frozen; an
exact tie goes to fewer mean tokens.

**Tie-break result (fresh rule):** math_dev2 — A0 119/150, A1 124/150. Pooled MATH (300): A0 236/300 = 78.7%,
A1 246/300 = 82.0% → **A1 (soft finish) frozen.** (A1 also led on each slice by 5 problems.)

## ACTION FREEZE — `configs/actions_frozen.yaml` v2026-11-09

Frozen: B0b prompt + sampling; 120-token paragraph steps; actions **CONTINUE / BRANCH / ANSWER**
(VERIFY disabled — no checker met the rule; BACKTRACK masked); ANSWER = soft finish (≤256 tok) then a
task-specific stem (math / letter / Game24 expression); BRANCH = resample; shared answer selector; per-
path budget 4096. All stepwise methods load it via `use_frozen_actions: true`; a differing method value
is a load error. Week 2 memory traces must be generated against exactly this configuration.

**Frozen dev reference** (`results/logs/frozen_dev_reference.log`; 0 errors; 26 pre-freeze/frozen dev
runs checked: 0 test-manifest ids):

| Dev set | B0b | B1 (2 paths) | B2 (Jev, no memory) |
|---|---|---|---|
| MATH-dev (150) | 80.0% [72.9, 85.6] · 997 tok | 86.7% [80.3, 91.2] · 2,017 tok | 82.0% [75.1, 87.3] · 1,076 tok |
| gpqa_dev (100) | 38.0% [29.1, 47.8] · 1,446 tok | 46.0% [36.6, 55.7] · 2,924 tok | 46.0% [36.6, 55.7] · 1,595 tok |
| game24_dev (100) | 58.0% [48.2, 67.2] · 1,810 tok | 70.0% [60.4, 78.1] · 3,709 tok | 68.0% [58.3, 76.3] · 2,758 tok |

Frozen B2 now ≥ B0b on all three dev sets (+2.0 / +8.0 / +10.0) at roughly B0b's token cost on MATH and
GPQA, and matches or nearly matches B1 on GPQA/Game24 with 25–45% fewer tokens; B1 still leads on MATH.
Pre-fix B2 on MATH-dev was 78.0%. Jev branches more on Game24 (80 choices) than MATH (8).
These are the no-memory references that B3 (question memory) and M (state memory) must beat in Week 2.

## Jev-as-verifier probe — rule pre-registered 2026-11-12, before the run

Same 50 MATH-dev states (clean + planted error after the last "=" of step 2, seed 0) and 50 gpqa_dev clean
states as V0–V2 (item-for-item; the probe asserts identical ids/conditions). Jev `noul` question
"step_correct" (pinned jev-1.14.0); a step is flagged when p_true < t.
Threshold: 2-fold cross-validation with folds by a fixed hash of problem id — choose t on one fold
(maximize MATH detection − false alarm subject to MATH FA ≤ 10%, GPQA FA ≤ 15% on that fold), score on
the other, swap, average held-out numbers. Also report MATH AUC (threshold-free).
**Jev-alone passes** if held-out J ≥ 0.30 with held-out MATH FA ≤ 10% and GPQA FA ≤ 15%.
**Cascade** (Jev flags AND saved V1-recompute verdict INCORRECT) passes under the same rule plus mean
Qwen checker tokens ≤ 1,000. Both pass → prefer Jev-alone. Neither → VERIFY stays disabled.
Caveat: 25 pairs per fold (~±0.15 on J); narrow outcomes are reported as narrow.

### Jev-as-verifier probe — result (2026-11-12): **Jev alone PASSES**

`scripts/probe_jev_verifier.py`; outputs `results/logs/probe_verifier/jev_noul_{math_dev,gpqa_dev,report}.json`.
150 Jev calls, $0.0069, all served by jev-1.14.0; items verified identical to the saved V0–V2 probes.

| Checker (same items) | MATH detection | MATH FA | J | GPQA FA | cost per check |
|---|---|---|---|---|---|
| V0 Qwen direct | 30% | 8% | 0.22 | 18% | 39 Qwen tok |
| V1 Qwen recompute | 38% | 6% | 0.32 | 34% | 125 Qwen tok |
| V2 Qwen recompute + thinking | 46% | 8% | 0.38 | 10% | 1,017 Qwen tok |
| **Jev noul, 2-fold CV held-out** | **65.5%** | **1.9%** | **0.64** | **11.5%** | ~$0.00005, ~0.1 s |
| Jev → V1 cascade, CV held-out | 29.8% | 0.0% | 0.30 (fails, just below) | 5.8% | 37 Qwen tok |

MATH AUC (planted vs clean) = **0.94**. Median p_correct: MATH clean 0.945, MATH planted 0.065, GPQA clean
0.575. Fold thresholds 0.10 / 0.22; one threshold on all dev under the same rule: **t ≈ 0.15** (flag
p_correct ≤ 0.15) → detection 72%, MATH FA 0%, GPQA FA 12%. Every t in [0.10, 0.22] passes.

Hand audit: catches visible inconsistencies; misses some end-of-chain arithmetic (36/−1 = −39, 8 − 3 = 7)
— Jev does not compute. Several GPQA "false alarms" are plausibly real errors (e.g. "phenol (2-naphthol)"):
"clean" means un-planted, not correct, so GPQA FA is an upper bound.
Caveats: planted errors are synthetic single-number edits; natural reasoning errors may be harder.
**Next (not done):** check Jev on natural errors (steps from wrong vs right dev solutions), then — if it
holds — re-enable VERIFY with the Jev checker as a new frozen version and re-run the dev references.

## B2 + Jev VERIFY on dev — rule pre-registered 2026-11-12, before the run

Candidate `configs/methods/prefreeze/b2_jev_verify.yaml` = frozen B2 + VERIFY re-enabled with the Jev
checker (p_correct ≤ 0.15 → "may contain an error" note; no reasoner tokens). Same seeds as frozen B2.
Reference (frozen B2, VERIFY off): MATH pooled 300 = math_dev 123 + math_dev2 124 → 82.3%; gpqa_dev 46.0%;
game24_dev 68.0%; three-domain mean 65.4%.
**Adopt as actions_frozen v2** iff three-domain mean accuracy (MATH pooled 300, gpqa_dev, game24_dev)
improves by ≥ 1.5 points, no domain drops by > 3 points, and mean completion tokens rise ≤ 10%.
Otherwise VERIFY stays disabled.

### B2 + Jev VERIFY on dev — result (2026-11-12): **NOT adopted; VERIFY stays disabled**

`results/logs/b2_jev_verify_dev.log`; same seeds as frozen B2; 0 errors.

| Dev set | Frozen B2 | B2 + Jev VERIFY | fixed / broken (paired) | Jev VERIFY checks (flagged) | problems with a flag: frozen-B2 wrong / fixed / broken |
|---|---|---|---|---|---|
| MATH pooled (300) | 82.3% | 82.0% | 5 / 6 | 107 (26) | 13: 5 / 0 / 1 |
| gpqa_dev (100) | 46.0% | 41.0% | 8 / 13 | 214 (102) | 31: 23 / 3 / 4 |
| game24_dev (100) | 68.0% | 72.0% | 7 / 3 | 6 (1) | 1: 1 / 0 / 0 |
| **3-domain mean** | **65.4%** | **65.0% (−0.4)** | | | |

Mean tokens 1,463 → 1,494 (+2.1%). Rule: +1.5 pts ✗, no domain drop > 3 ✗ (GPQA −5.0), tokens ✓ → not adopted.

Interpretation:
- **Most changes are not caused by VERIFY.** Game24 gained +4 with only 6 checks; on MATH, 0 of 11 changed
  problems were fixed on flagged problems. Making VERIFY available changes Jev's decision sequence, so trajectories
  diverge — this is run-to-run noise of roughly ±4 points per 100–150-item dev set.
- **Jev's flags carry signal but the note does not convert it into fixes.** Flagged problems are mostly ones frozen
  B2 also gets wrong (GPQA 23/31 = 74% vs a 54% base error rate; MATH 5/13 = 38% vs ~18%), yet on flagged
  problems the note fixed 3 and broke 5 in total.
- **On real GPQA states Jev flags 48% of checks** (102/214), far above the 12% false-alarm rate on clean probe steps —
  consistent with genuinely more errors on GPQA, and with "may contain an error" notes derailing some answers.
- Implication: the flag is better used as a **difficulty signal** (e.g. for BRANCH or BACKTRACK) than as an
  in-trace note. Any such variant needs its own pre-registered dev test; the noise level above means a single
  100–150-item dev comparison cannot resolve effects smaller than ~4 points.

## BACKTRACK (Stage B) — rule pre-registered 2026-11-22 (confirmed by the project owner), before any run

Implementation: `jev_backtracking_method.md`; code `egpc.actions_exec.backtrack_path` / `locate_error`.
Variants: **one_checkpoint** (roll back the latest reasoning step) and **targeted** (reuse an INCORRECT
VERIFY, else a Jev `noul` scan of every own reasoning step, earliest p_correct ≤ 0.15; else fall back to one
checkpoint, logged as `fallback`). Rollback never removes the first own reasoning step (no restart, never
into a branch's shared prefix). Regeneration = `resample` (same prefix, new seed salt `/bt{n}`); `steer`
(fixed note, `prompts/actions/backtrack.txt`) is an ablation. ≤ 1 backtrack per path; CONTINUE is forced
right after a rollback. Discarded work stays in `call_log` / `completion_tokens` and is also reported as
`discarded_completion_tokens`. Gold answers are never used to choose a checkpoint.

1. **Locator probe** (`scripts/probe_backtrack_locator.py`, dev only, 5-step prefixes, one planted error in
   step 1–4): report exact / within-1 / early / late / none on MATH-dev planted, and the false-flag rate on
   MATH-dev and GPQA-dev clean prefixes. *Gate:* targeted goes to the dev comparison only if
   MATH within-1 ≥ 50% and the clean false-flag rate ≤ 20% on MATH-dev; otherwise only one_checkpoint is
   compared and targeted is reported as a negative localization result.
2. **Dev comparison** (same seeds as frozen B2; MATH pooled 300, gpqa_dev, game24_dev):
   `prefreeze/b2_jev_backtrack_one.yaml` and `prefreeze/b2_jev_backtrack_targeted.yaml` vs frozen B2
   (3-domain mean 65.4%). *Rule* (same as the VERIFY test): a variant is adopted as actions_frozen v2
   iff the 3-domain mean improves by ≥ 1.5 points, no domain drops by > 3 points, and mean completion tokens
   rise ≤ 10%. Targeted over one_checkpoint needs the same ≥ 1.5-point margin, else the cheaper one_checkpoint
   wins. Fallback cases are reported separately from Jev-located rollbacks. Given ±4-point dev noise, a result
   below the bar is reported as "no detectable effect", not re-argued.

### BACKTRACK — results (2026-11-22)

Locator probe (`results/logs/probe_backtrack/locator.json`): MATH planted exact 78% / within-1 78% / early 4% /
none 18%; clean false flag MATH 4%, GPQA 30%; ~$0.0002 per locate (5 Jev calls). Gate ✓ → targeted run on dev.
Audit (`backtrack_audit`, 5 MATH-dev): rollbacks resume from the identical prefix (same prompt hashes) with new
seeds; 1/4 regenerated steps was byte-identical anyway (near-deterministic algebra).
Dev (`results/logs/b2_jev_backtrack_dev.log`, `results/logs/b2_jev_backtrack_compare.md`; same seeds; 0 errors):

| Method | MATH pooled 300 | gpqa_dev | game24_dev | 3-domain mean | mean tok |
|---|---|---|---|---|---|
| B2 (frozen) | 82.3% | 46.0% | 68.0% | 65.4% | 1,463 |
| B2 + Jev VERIFY | 82.0% | 41.0% | 72.0% | 65.0% | 1,494 |
| **B2 + BACKTRACK one_checkpoint** | **83.7%** | **50.0%** | **76.0%** | **69.9% (+4.4)** | 1,475 (+0.8%) |
| B2 + BACKTRACK targeted | 82.3% | 44.0% | 74.0% | 66.8% (+1.3) | 1,490 (+1.8%) |

Rule: one_checkpoint ✓ (+4.4 ≥ 1.5; no domain drop; tokens +0.8%) → **meets the adoption rule**. Targeted ✗
(+1.3) and is not better than one_checkpoint. Paired vs frozen B2, one_checkpoint fixes 28 / breaks 12 problems
(sign test two-sided p ≈ 0.02); gains concentrate on backtracked problems (Game24: 32/49 vs B2 24/49 on the same
problems). Targeted mostly fell back (Jev flags nothing on most MATH/Game24 states); where Jev did locate
(GPQA, 37 rollbacks) results were worse — consistent with the 30% GPQA clean false-flag rate in the probe.
Pending owner decision: freeze one_checkpoint as actions_frozen v2 (requires re-generating Week 2 memory traces).

## actions_frozen v2 (2026-11-26): BACKTRACK one_checkpoint adopted

Owner decision on the pending item above. `configs/actions_frozen.yaml` is now `_version: 2026-11-26-v2`:
CONTINUE / BRANCH / BACKTRACK / ANSWER, with `backtrack_mode: one_checkpoint`, `backtrack_regen: resample` and
`max_backtracks_per_path: 1` (values copied from `prefreeze/b2_jev_backtrack_one.yaml`; VERIFY still disabled).
Reason (disclosed): it met the pre-registered adoption rule on dev (3-domain mean +4.4, no domain drop, tokens
+0.8%). v1 is archived unchanged in `configs/actions_frozen_v1.yaml`. Frozen B2 (`b2_jev_adaptive`) is now identical
to `b2_jev_backtrack_one`, so its dev references are the 2026-11-22 backtrack_one runs (MATH pooled 83.7%,
gpqa_dev 50.0%, game24_dev 76.0%). B1 and the fixed-policy stepwise methods also load v2, but their policies
never choose BACKTRACK. **Week 2 memory is generated under v2 only** (`build_memory.py` refuses other versions).

## Week 2 — experience memory: pools and pipeline (2026-11-26)

Pools (train only; `scripts/make_memory_splits.py`; leakage-checked against every dev and test manifest by id,
normalized question text, GPQA stem and Game24 number multiset; `src/egpc/data/leakage.py`):
- `math_memory` 600: MATH train minus math_dev/math_dev2, level × subject strata from MATH-500 × level weight
  (L1–L5: 19 / 61 / 97 / 177 / 246).
- `gpqa_memory` 248: (GPQA main minus Diamond) + (extended minus main), minus gpqa_dev.
- `game24_memory` 300: 24.csv rows 600–799 + 1000–1099 (nearest in difficulty to test rows 900–999).

Pipeline (all JSONL; memory files are write-once):
1. Pass 1: frozen B2 v2 via `run_baseline.py --dataset <d>_memory` → `results/runs/*_memory/predictions.jsonl`.
2. `build_memory.py transitions` → `data/memory/transitions_<d>.jsonl`: one `MemoryRecord`
   (`src/egpc/memory/schema.py`) per Jev-called decision, with the prefix as it was at decision time (pre-backtrack
   decisions get the original steps back from `discarded`). Check on the 2026-11-22 backtrack_one runs: 2,359/2,359
   CONTINUE prefixes match the logged executor prompt hash.
3. `run_branch_trials.py select|run` → `data/memory/trial_prefixes_<d>.json`, `trials_<d>.jsonl`: forced
   CONTINUE / BRANCH / BACKTRACK from path-0, pre-branch/backtrack prefixes (balanced solved/failed, then
   early/mid/late), then frozen Jev to the end; trial seeds `<pid>/trial/<k>/<action>/<r>`. `rebuild` checks the
   prompt hash (after CONTINUE/BRANCH) and the remaining budget (always): 1,818/1,818 rebuilds pass on the 11-22 runs.
4. `build_memory.py merge` → `data/memory/memory_v1.jsonl` (counterfactual_trials attached; source
   `paired_rollouts`). Read-only input for the B3/M retrieval indexes.

Smoke test (math_memory first 20, scratch outputs, not kept): 19/20, 68 transitions; 5 prefixes × eligible actions =
13 trials, 0 errors, resume and write-once guards checked.

### Week 2 memory — generated (2026-11-26)

Pass 1 (frozen B2 v2; `results/logs/memory_pass1.log`): MATH 492/600 (82.0%), GPQA 99/248 (39.9%; 1 context-overflow
error, `gpqa_ext_356`, excluded), Game24 201/300 (67.0%). Transitions: MATH 2,917, GPQA 1,598, Game24 2,791 =
**7,306 records from 1,146 problems**.

Pass 2 paired trials (`results/logs/memory_pass2_trials.log`; 150 prefixes, half from solved problems; 1 rollout
per eligible action; 0 errors; 355/417 prompt-hash checked, the rest budget-checked):

| Domain (prefixes) | CONTINUE | BRANCH | BACKTRACK |
|---|---|---|---|
| MATH (90) | 51/90 | 52/90 | 40/75 |
| GPQA (30) | 13/30 | 13/30 | 10/22 |
| Game24 (30) | 11/30 | 15/30 | 11/20 |

Single rollouts per action, so these are noisy comparative evidence, not action labels. Merged:
`data/memory/memory_v1.jsonl` (7,306 records; 150 with `paired_rollouts`, 417 trials attached).

### Week 2 retrieval indexes — B3 / M (2026-11-26)

`python scripts/build_index.py` → `data/indexes/memory_v1_bge-small/` (write-once; meta pins memory sha256 and
encoder `BAAI/bge-small-en-v1.5@5c38ec7c`, CPU, 384-d, float16 on disk, 6.4 MB). Config: `configs/retrieval.yaml`.
- **Question index (B3)**: 1,146 problem vectors (`question_key_text`). 22 long problems (GPQA) exceed 512 tokens and
  are embedded from their first 512 tokens. B3 shows a **problem card**: stem, path-0 controller actions
  (e.g. `CONTINUE×4, BACKTRACK@s3→s1, ANSWER@s6`), solved?, tokens.
- **State index (M)**: 7,306 record vectors of the state-only text (600-char trace tail + previous actions + budget
  bucket; max 475 tokens, none truncated). Score = 0.5·cos(question) + 0.5·cos(state); M shows the decision record
  (trace tail, action taken → path/final outcome, tokens after, paired trials when present).
- Both (and the seeded random control): same domain only, ≤1 memory per source problem, k = 3, ≤500 chars per
  memory, never the memory's answer fields. Query keys come from `trajectory_builder.query_from_state`, unit-tested
  to equal the stored keys. Query latency on CPU: ~70 ms median (first call loads the model, ~7 s).

Leave-one-problem-out over the memory (`scripts/inspect_retrieval.py loo`; every record queried against the other
problems, k = 3). Outcome AUC = neighbours' mean final success predicting the query's final success:

| Domain | B3 outcome AUC | M outcome AUC | random AUC | M action agree (non-CONTINUE) | random action agree (non-CONTINUE) |
|---|---|---|---|---|---|
| MATH | 0.515 | **0.608** | 0.487 | 0.794 (0.100) | 0.759 (0.086) |
| GPQA | **0.560** | 0.525 | 0.504 | 0.640 (0.109) | 0.554 (0.120) |
| Game24 | **0.624** | 0.563 | 0.509 | 0.627 (0.174) | 0.498 (0.137) |

Weak but above-random signal in both indexes. M predicts outcome better on MATH, while B3 does better on GPQA and
Game24 (problem difficulty is mostly a property of the question there). Neighbour action agreement is barely
above random for non-CONTINUE actions. These are offline proxies, not evidence that Jev will use the memories;
B3 and M on dev are the real test. Next: wire `controller.memory: question|state|random` into
`make_jev_policy` (view slot `retrieved_experiences`; log neighbour ids/scores) and fill the B3/M/random configs.

### B3 / M / random memory wired into Jev (2026-11-26)

`controller.memory: none | question | state | random` in `make_jev_policy`. Only when Jev is actually called
(≥ 2 eligible actions), the retriever is queried with `query_from_state` (same key as the stored records), the
k = 3 snippets go into the view's `retrieved_experiences`, and the decision's `controller_log` entry records
`memory = {mode, domain, hits [{id, score}], chars, latency_s}`. The current problem id is always excluded. The
domain comes from the dataset kind (`run_baseline.py` sets `controller.domain`). The index and encoder are loaded
once per process and warmed up before timing; records gain `retrieval_calls` / `retrieval_latency_s`.
Configs: `b3_jev_question_memory`, `m_jev_state_memory`, `abl_random_memory`. A test checks that they equal B2
except for `controller.memory` (same frozen v2 actions, budget, Jev, executor).

Smoke runs (3 + 3 + 3 + 2 dev problems; scratch, deleted): 0 errors and 0 Jev fallbacks. Memories reach Jev at
~1,500 chars per decision, which raises Jev input from ~1,060 tokens per call (B2, Game24 dev) to ~1,500 (≈ $0.00002
per call). Retrieval ≈ 0.1 s per call on CPU for B3/M, ≈ 5 ms for random.

### B3 / M / random memory — dev results (2026-11-26)

Same dev sets and seeds as the v2 adoption (`math`, `math_dev2`, `gpqa_dev`, `game24_dev`), frozen v2 actions,
k = 3, ≤ 500 chars per memory, 0 errors. Table: `results/logs/memory_dev/compare.md` (spec `compare_spec.json`,
`scripts/compare_runs.py`). MATH/GPQA ran the three methods concurrently; Game24 concurrently thrashed the vLLM
KV cache (~65 tok/s), so it was aborted (partial runs deleted, logs in `results/logs/memory_dev/aborted/`)
and re-run one method at a time. Contention changes speed only, not budgets or controller inputs.

| Method | MATH pooled (300) | GPQA-dev | Game24-dev | 3-domain mean | mean tok | Jev in-tok/call |
|---|---|---|---|---|---|---|
| B2 v2 (no memory) | **83.7%** | **50.0%** | **76.0%** | **69.9%** | 1,475 | 1,030 |
| B3 question memory | 82.7% | 40.0% | 70.0% | 64.2% (−5.7) | 1,524 | 1,369 |
| M state memory | 80.3% | 43.0% | 62.0% | 61.8% (−8.1) | 1,472 | 1,587 |
| Random memory | 81.0% | 47.0% | 71.0% | 66.3% (−3.6) | 1,486 | 1,569 |

Paired vs B2 v2 (fixed / broken, all 500): M +12/−43 (p < 0.001), B3 +15/−34 (p = 0.01), random +16/−32
(p = 0.03). M vs B3 +19/−31 (p = 0.12); M vs random +19/−34 (p = 0.05).

**[Superseded 2026-11-27 — see "Correction: B2 v2 rerun" below; only the M deficit survives the rerun.]**
**H1/H2 not supported on dev: every memory condition is worse than no memory, and state memory is the worst.**
Memories shift Jev away from CONTINUE (Game24: 72% → 67% under M) toward BACKTRACK/ANSWER (8.2% → 11.8%,
10.7% → 12.4%). The M memories shown are mostly CONTINUE records with bad outcomes: 74–78% of them are CONTINUE
records, and 44% (Game24) / 61% (GPQA) of them end with a wrong final answer. A plausible reading is that Jev treats
"similar state → CONTINUE → wrong" as a reason to stop or redo work. Caveats: one run per condition. Same-seed
reruns are not exactly reproducible (B2 v1 MATH-dev was 78% and 82% on two runs), and B2 v2 is from 11-22, not
rerun today. A fresh B2 v2 rerun would size the run-to-run noise before any redesign.

### Correction: B2 v2 rerun (2026-11-27)

The 11-22 B2 v2 numbers were the best of four action variants picked on these same dev sets (winner's curse),
and the executor is not deterministic under fixed seeds: same config, same server, yet the reasoning text differs
on ~45% of problems between runs (9% already at step 0, before any Jev decision). So B2 v2
(`b2_jev_adaptive`, frozen v2) was rerun today, one dataset at a time, 0 errors (`results/logs/memory_dev/b2_v2_rerun_*.log`).

| Method | MATH pooled (300) | GPQA-dev | Game24-dev | 3-domain mean | mean tok |
|---|---|---|---|---|---|
| B2 v2 (11-22, selected) | 83.7% | 50.0% | 76.0% | 69.9% | 1,475 |
| **B2 v2 rerun (11-27)** | **82.3%** | **43.0%** | **75.0%** | **66.8%** | 1,547 |
| B3 question memory | 82.7% | 40.0% | 70.0% | 64.2% (−2.6) | 1,524 |
| M state memory | 80.3% | 43.0% | 62.0% | 61.8% (−5.0) | 1,472 |
| Random memory | 81.0% | 47.0% | 71.0% | 66.3% (−0.5) | 1,486 |

Paired (fixed / broken, 500 problems): B2 v2 rerun vs 11-22 +11/−23 (p = 0.06): same config, 3.1 points
lower, which is the size of pure run-to-run noise plus selection. Vs the rerun: **M +16/−35 (p = 0.01)**, B3 +14/−21
(p = 0.31), random +19/−23 (p = 0.64).

Revised reading:
- B3 and random memory are **within noise of no memory** (no evidence of help or harm).
- **M is still worse** (−5.0 points, p = 0.01), concentrated on Game24 (62% vs 75%; +3/−16) and MATH-dev (+3/−7);
  GPQA is a tie (43% vs 43%). H1 (state memory helps) is not supported. H2 (state beats question) is not
  supported, and the direction is reversed (M vs B3 +19/−31, p = 0.12).
- Attribution (vs 11-22 B2 v2, first decision where Jev's choice differed while the prefix text was still identical):
  most flips happen with identical Jev choices (sampling). Memory-caused divergences hurt more than they help
  (M 14 broken / 4 fixed, p ≈ 0.03; B3 11 / 3; random 6 / 2), mostly CONTINUE → BRANCH/ANSWER switches.
- Likely mechanism for M: ~75% of shown records are CONTINUE, outcomes are single noisy rollouts, and early-step
  state keys are dominated by the restated problem, so M is a noisy question match whose snippets add little
  action signal. On Game24 (near-identical early states, neighbour scores ≈ 0.98) it shows many "CONTINUE → wrong"
  records and Jev backtracks or answers more often.
- Method note: single dev runs carry ±3-point noise; future adoption decisions should use paired reruns or
  ≥ 2 seeds per arm, and the reference arm must be rerun in the same session.

## RL controller — revised direction (2026-11-27)

Direction: `revised_grpo_adaptive_reasoning_direction.md`. Replace Jev with Qwen3-1.7B (thinking off, LoRA r=16)
trained by multi-turn GRPO. The executor (Qwen3-8B-AWQ), frozen v2 actions, budgets, masks and selector are
unchanged. Memory (old B3/M) is archived as a negative ablation. New IDs are in `configs/methods/rl/` (`rl_` prefix;
the doc's B3 = LinUCB and M = multi-turn GRPO are not the old memory arms). **Reference B2 v2 = the 11-27 rerun
(66.8% domain mean)**, not the doc's 69.9% (winner's curse, see the correction above).

Infrastructure (`src/egpc/rl/`, README "RL controller"):
- The controller scores fixed action digits 1–5 after `Action: ` under the eligibility mask (no generation, so it is
  100% valid by construction). An optional checkpoint head scores ` A`..` H` over the latest ≤ 8 eligible
  checkpoints (`use_frozen_actions: ckpt` → `configs/actions_frozen_ckpt.yaml`; v2 = A4 fixed checkpoints).
- Reward `1[correct] − 0.2·C/2000`, C = executor completion tokens incl. selector. GRPO as documented in
  `src/egpc/rl/grpo.py`: group advantages, zero-std groups dropped, 1/(G'·T_i) weights, clip 0.2, exact masked KL
  (β 0.02) to the adapter-disabled initial policy. Old log-probs are re-scored in the training minibatches, so
  epoch 0 has ρ = 1 exactly. The rollout-vs-trainer bf16 gap is logged (mean 0.04–0.05 nats, max up to 1.4).
- Setup notes: `/workspace` refuses chmod, so venvs live on `/` (`/venv/main`, `/opt/venvs/vllm`). vLLM is at
  `gpu_memory_utilization 0.55` (server-side only). Training must use `model.train()` (gradient checkpointing is
  off in eval mode, which OOM'd at 55 GB). Peak is now 7.9 GB.

Fresh splits (`scripts/rl/make_rl_splits.py`, leakage-checked on id / text / Game24 multiset): `math_rl_train`
800 and `math_rl_cal` 100 (MATH train minus dev, MATH-500 strata); `game24_rl_train` 300 and `game24_rl_cal` 50.
24.csv already contains all 1,362 solvable 1–13 puzzles, so "generated" Game24 = unused 24.csv rows 400–799,
1000–1099, 1200–1361. Held-out test (untouched): `math_heldout` 500 (MATH test minus MATH-500) and `game24_heldout`
100 (rows 1100–1199; **harder than the seen 900–999**: human solve rate 75.0% vs 85.9%). GPQA has no unseen pool,
so Diamond stays SEEN/secondary.

### P1 — B2 v2 intervention audit
- Observational (memory_v1, 7,306 Jev decisions; `results/logs/rl_pilot/audit_b2v2_memory.md`): BRANCH/BACKTRACK
  are used mostly on problems that fail anyway (Game24: 48% final accuracy with a backtrack vs 88% without; MATH
  31% vs 87%). Selector: branched Game24 problems have 61.3% oracle vs 60.0% selected; GPQA 41.5% vs 30.2%
  (6 correct paths rejected).
- Paired rollouts (`scripts/rl/paired_trials.py`; 30 MATH + 30 Game24 training prefixes; random path-0 decision
  k ∈ 0..4; forced first action then frozen Jev; 4 rollouts per action; 596 rollouts, 0 errors;
  `results/logs/rl_pilot/audit_b2v2_trials_r4.md`). Difference vs CONTINUE at identical prefixes:

| Domain | BRANCH | BACKTRACK |
|---|---|---|
| MATH | −2.5 pts [−7.5, +1.7] (30) | −3.1 pts [−15.6, +6.2] (16) |
| Game24 | +1.7 pts [−5.8, +9.2] (30) | −1.9 pts [−9.6, +5.8] (13) |

  **No individual benefit of BRANCH or BACKTRACK at random prefixes** (all CIs include 0; the old 1-rollout trials
  hinted at a Game24 gain, which did not replicate). Any learned gain must come from *when* to intervene, not
  from the interventions per se. That makes a learned policy useful only if it can find the rare good timing.

### P2 — B4 prompted controller (dev; `results/logs/rl_pilot/compare.md`)
| Method | MATH pooled | GPQA-dev | Game24-dev | domain mean | mean tok | ctrl calls / s per call |
|---|---|---|---|---|---|---|
| B2 v2 rerun (Jev) | 82.3% | 43.0% | 75.0% | 66.8% | 1,547 | — |
| B4 prompted (Qwen3-1.7B) | 83.0% | 43.0% | 59.0% | 61.7% | 1,477 | 7.05 / 0.18 s (843 in-tok) |
| B3 LinUCB (300 train q) | 72.3% | 46.0% | 61.0% | 59.8% | 1,027 | 4.67 / 0.28 s |

Gate: valid 100% by construction, overhead ≈ 840 prompt tokens and 0.18 s per decision (18–28% of wall-clock
under load). Not collapsed, but **stereotyped**: B4 branches at its first decision on 88% of problems (100% on
Game24), then mostly CONTINUEs, and almost never BACKTRACKs (0.5%). The Game24 deficit (59% vs 75%) is that
policy. No SFT warm start needed by the gate rule; GRPO starts from B4. Since B2 predictions.jsonl are not on this
machine, B2 contributes accuracy and tokens only (no paired stats vs B2).

### P3 — LinUCB (B3)
Trained online on 150 MATH + 150 Game24 training questions (α 1.0, one episode each; updates C 647 / BT 162 /
BR 230 / A 359), then evaluated greedily. It is cheaper (−450 tokens/problem vs B4) but answers early much more
(26% of decisions). MATH drops to 72.3%; vs B4 it is +34 / −61 problems (sign p = 0.007), domain mean −1.9 pts
[−6.6, +2.6]. It is an accuracy-for-cost operating point, not a better controller at λ = 0.2.

### P4 — GRPO pilots (`results/rl/*_pilot/`)
Multi-turn M: 48 questions (24 + 24), G = 4, 3 iterations × 16 questions. B6: 32 start states, G = 4, 2 iterations.
Gates:
- Loss masking / log-probs: ρ = 1.000 and KL = 0 on epoch 0 of the first update. Epoch 1: clip fraction ≈ 0.10,
  KL ≤ 0.033, grad norm 4–6. No NaN, 0 rollout errors, peak memory 7.9 GB.
- Early stopping: first-decision ANSWER ≤ 3%, budget-forced ≤ 1.6%. But ANSWER's share of all decisions rose
  18% → 24% → 28% over 3 iterations (watch).
- **Reward signal: only 6/16, 0/16, 6/16 groups per iteration had mixed correctness.** zero_adv_frac = 0 only
  because the cost term breaks ties. Plain std normalization then turns tiny token gaps in all-correct groups
  into ±1 advantages, a likely driver of the ANSWER drift. An optional `adv_std_floor` was added (default 0 = doc
  formula; suggest 0.1 for the full run) plus a `mixed_correctness_groups` metric.
- B6: the sampled first actions are 94–98% BRANCH (inherited B4 prior). Entropy is 0.20 vs 0.28–0.32 for multi-turn decisions.
- Throughput (shared executor, 3–4 jobs at once): 650–2,200 executor tok/s; per iteration ≈ 30–120 s rollout +
  100–145 s update (~350 decisions). Full M (1,100 questions × G=4 ≈ 4.6M executor tokens per pass ≈ 69 iterations)
  ≈ 3–4 h per pass on this H200, dominated by the update. Speedups: larger minibatch, fewer epochs, shared-prefix
  caching.

No accuracy claim from the pilots (3 iterations, different batches per iteration).

Next (scripted, not run): full M with `adv_std_floor 0.1` (and test `reward.kind gated`); greedy eval of every
5th adapter on `math_rl_cal`/`game24_rl_cal`; B6 at a matched number of executor tokens; then M-ckpt vs A4,
A1–A3, and the held-out eval with paired bootstrap vs B4 / LinUCB / B2 v2 (B2 rerun in the same session).

### Full multi-turn GRPO (M), one pass — dev results (2026-11-27)

Run `results/rl/20261127-121209_rl_m_grpo_multi_multi_full1` (`--set iterations=69 adv_std_floor=0.1`; all other
settings from `configs/rl_train.yaml`): 1,100 training questions, G=4, 69 iterations × 16 questions, 2h15m, 0 errors.
Calibration (150 = math_rl_cal 100 + game24_rl_cal 50, greedy) vs B4 on the same questions (73.3%, ~1,390 tok):
iter10 70.0% / 1,042 tok · iter20 72.7% / 1,102 · iter30 73.3% / 1,093 · iter40 74.0% / 1,140 · iter50 72.7% / 982 ·
iter60 73.3% / 1,309. Accuracy stayed flat, the policy got cheaper, it never learned BACKTRACK (≤ 0.1%), and late
in the run it drifted toward CONTINUE.

Dev (B2 v2 rerun fresh in this session, so paired stats are available; `results/logs/rl_pilot/compare_full1.md`):

| Method | MATH pooled | GPQA-dev | Game24-dev | domain mean | mean tok | Δ vs B2 v2 [95% CI] | Δ vs B4 [95% CI] |
|---|---|---|---|---|---|---|---|
| B2 v2 (Jev, fresh) | 82.0% | 44.0% | 70.0% | 65.3% | 1,505 | — | +3.7 [−0.3, +8.0] |
| B4 prompted | 83.0% | 43.0% | 59.0% | 61.7% | 1,477 | −3.7 [−7.6, +0.4] | — |
| B3 LinUCB | 72.3% | 46.0% | 61.0% | 59.8% | 1,027 | −5.6 [−10.0, −0.9] | −1.9 [−6.6, +2.6] |
| M iter40 (best cal) | 83.0% | 38.0% | 64.0% | 61.7% | 1,187 | −3.7 [−7.7, +0.3] | +0.0 [−3.8, +3.7] |
| M final (iter69) | 83.7% | 40.0% | 60.0% | 61.2% | 1,273 | −4.1 [−8.1, −0.1] | −0.4 [−3.7, +2.7] |

Reading:
- **GRPO did not change accuracy vs its initialization** (M vs B4: 28 fixed / 28 broken for iter40, 22 / 22 for final).
  It bought **~14–20% fewer executor tokens** (−290 / −204 per problem vs B4) at equal accuracy.
- **No learned controller beats B2 v2 (Jev).** All sit ~4 points below on the domain mean. The gap is Game24
  (70% vs 59–64%) and it comes from B4's prior: M still BRANCHes at its first Game24 decision on 98–100% of problems.
  One pass of GRPO did not unlearn that.
- BACKTRACK was never adopted (0.0% on dev), consistent with the paired trials (no individual BACKTRACK benefit).
  The doc's sequential-coordination hypothesis has no support from this run.
- B2 v2 fresh (65.3%) vs the morning rerun (66.8%) shows the ±2–3 pt run-to-run noise again.
