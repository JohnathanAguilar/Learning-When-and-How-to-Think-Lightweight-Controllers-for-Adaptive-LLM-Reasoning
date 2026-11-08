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
