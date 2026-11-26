# Research Notes: Problems Encountered and How We Fixed Them

**Project:** Experience-Guided System-One Control for Adaptive LLM Reasoning (CS269)
**Period covered:** 2026-11-03 → 2026-11-09 (Week 1 + pre-freeze fixes)
**Companion files:** `experience_guided_adaptive_reasoning_4_week_plan.md` (the plan), `notes/week_checkpoints.md` (dated log with every number), `configs/actions_frozen.yaml` (the frozen action setup)

This file records each problem we hit, how we diagnosed it, what we changed, and whether it is closed. Exact run folders and per-candidate numbers are in `notes/week_checkpoints.md`.

---

## Principles we adopted along the way

These came out of the problems below and now govern every decision:

1. **Choose on dev data only, using a rule written down before the run.** Selection rules go into `notes/week_checkpoints.md` *before* the comparison runs and are then applied mechanically. When a result was a near-tie, we did not override the rule; we collected more dev data under a new, pre-written rule (§3.6).
2. **Test sets are recorded the moment they are touched.** Every test problem that has been seen is listed in an immutable manifest in `data/splits/` (`*_seen.json`). No prompt, rule or budget may be tuned on those results.
3. **Check the infrastructure before trusting a method result.** Pausing and resuming generation was checked against the single-call baseline (B0b) before any controller result was trusted (§2.1).
4. **Log every token.** Each model call is logged on the reasoning state with a hash of its exact prompt; cost totals come only from that log.
5. **One frozen action setup for every method.** Methods load `configs/actions_frozen.yaml`, and a method config that changes a frozen value fails to load.

---

## 1. Setup and data problems

### 1.1 The code used the old action vocabulary
- **Problem:** the repo still used the retired DECOMPOSE / DERIVE / CALCULATE / CONCLUDE operations (`prompts/operations/`, `operations.py`, `*fork*` files), while the revised plan uses CONTINUE / VERIFY / BACKTRACK / BRANCH / ANSWER.
- **Fix:** renamed everything to the plan's actions (`prompts/actions/`, `src/egpc/actions.py`, `fork` → `branch`) and updated the README.
- **Status:** closed.

### 1.2 The GSM8K smoke run used the test set
- **Problem:** `configs/base.yaml` had `split: test`, so the first B0a smoke run used GSM8K test problems 0–49.
- **Fix:** pilots now default to dev manifests sampled from train. Added split manifests that refuse to be overwritten (`src/egpc/data/splits.py`). The 50 seen problems are recorded in `data/splits/gsm8k_test_seen.json` so they can be excluded or disclosed later.
- **Status:** closed.

### 1.3 GSM8K was too easy
- **Problem:** B0a scored 98% on the smoke run and B0b scored 96% on GSM8K dev, leaving almost no room to measure improvement.
- **Fix:** applied the plan's rule (switch if the baseline is at 90–95% or above), written down before the pilot ran. Built a MATH loader and grader. MATH-500 is drawn from MATH *test*, so the pilot used a stratified slice of **MATH train** (`math_dev`). B0b scored 80.0% there, inside the target band, so **MATH-500 became the primary benchmark.**
- **Status:** closed. **Open risk:** Qwen3 may have memorized parts of MATH train, so test accuracy may differ from dev.

### 1.4 Grading MATH answers
- **Problem:** the GSM8K grader only compares numbers. MATH answers are LaTeX: fractions, radicals, intervals, units, tuples.
- **Fix:** `math-verify` checks equivalence, with a labelled string fallback (`src/egpc/selection/math_grader.py`). We read all 30 rejections and all 25 accepted-but-differently-written answers by hand. All were judged correctly.
- **Status:** closed. (A small invalid escape, `"\;"`, was fixed along the way.)

### 1.5 Thinking mode (B0a) ran out of tokens on MATH
- **Problem:** B0a cut off 21% of MATH answers at 8,192 tokens and gained no accuracy over B0b (80.7% vs 80.0%), at ~5× the tokens and ~14× the latency.
- **Fix:** B0a is kept only as a reference. The controlled methods all build on B0b (thinking off).
- **Status:** closed for the method design. If B0a appears in the paper, report it as budget-limited.

### 1.6 Extra benchmarks needed new graders and access
- **Problem:** AIME 2024, Game of 24 and GPQA Diamond each needed their own answer format. GPQA is a gated dataset: the HF token worked, but the account first had to accept the terms.
- **Fix:** added loaders (`src/egpc/data/benchmarks.py`), a Game24 checker (uses each number exactly once, only + − × ÷, equals 24), a multiple-choice letter grader, and GPQA choice order shuffled with a fixed seed per question. The user accepted the GPQA terms on huggingface.co.
- **Status:** closed. **Licence note:** do not publish GPQA questions or prediction files.

### 1.7 No dev data for the non-math benchmarks
- **Problem:** fixes driven by GPQA and Game24 problems would otherwise have been tuned on test.
- **Fix:** `gpqa_dev` = 100 questions from GPQA-main minus Diamond, matched on question text (0 overlap). `game24_dev` = rows 800–899 (the test set is rows 900–999). Tests check that every dev manifest is disjoint from its test manifest.
- **Status:** closed.

---

## 2. Engineering problems

### 2.1 Pausing generation without changing the model's behaviour
- **Problem:** the controller needs Qwen to stop at step boundaries and resume from a saved prefix. B0b outputs use inconsistent step formats (`### Step`, `**Step 1:**`, none), so headers can't mark boundaries. Re-tokenizing the prefix as text could also shift the model's sampling.
- **Fix:** use the raw text completions endpoint with an explicit Qwen3 chat header, checked byte-for-byte against the tokenizer's template. Generate one paragraph per call (stop at `\n\n`, kept in the text); a step is ≥120 tokens of paragraphs. A CONTINUE-only policy then had to match B0b under a rule written in advance.
- **Result:** 80.7% vs 80.0% accuracy and 952 vs 988 tokens, with errors split evenly between the two (11 vs 10). Smoke test 8/8: resume, reload, rollback and fork all reproduce the exact prefix.
- **Status:** closed. Median steps per problem is 5, below the 6–10 we aimed for; `step_tokens` can be tuned on dev if needed.

### 2.2 Re-sending the whole prefix on every call costs too much
- **Problem:** paragraph-level calls re-send the growing prefix about 44 times per problem.
- **Fix:** enabled vLLM prefix caching and cached-token reporting, and log cached and uncached prompt tokens separately.
- **Result:** 98.9% of prompt tokens are served from cache (71k uncached out of 6.35M).
- **Status:** closed. Cost is reported as completion plus uncached prompt tokens.

### 2.3 Running out of budget left problems with no answer
- **Problem:** 7 of 150 CONTINUE-only runs ended without an answer.
- **Fix:** running out of budget now forces an `ANSWER`, paid from a small token reserve that is still counted in cost and logged as `budget_forced`.
- **Status:** closed.

### 2.4 Two bookkeeping bugs found by the live checks and hand audit
- **Double counting:** after a branch, the new path copies the steps before the fork point, so its `VERIFY` notes were counted twice. **Fix:** counts now include only the steps each path generated itself.
- **Wrong final box:** Qwen sometimes writes `\boxed{2(a+b+c)} = … = \boxed{2}`, and the parser took the first box. **Fix:** take the last complete box. A regression test covers it.
- **Status:** closed.

### 2.5 Throughput on long or call-heavy benchmarks
- **Problem:** AIME B1 (two 8,192-token paths) took 41 minutes because it filled the 16 GB GPU's cache memory. Game24 B1 took 40 minutes because trial-and-error lists produce many one-line paragraphs, so many calls.
- **Fix:** none needed for correctness. Plan for the time, and use `--path-tokens` to give each benchmark its budget.
- **Status:** known cost.

### 2.6 Smaller tooling problems
- **`httpx` missing:** `openai` 3.44 no longer depends on `httpx`. Added it as an explicit dependency for the Jev client and its offline mock tests.
- **`pkill` killed its own shell:** `pkill -f "vllm serve"` matched the shell running it. Restarted the server and checked readiness with a wait loop.
- **B0b defaulted to 2,048 tokens:** this cut off most Game24 searches in the sanity check. Added `--path-tokens` and use 4,096 everywhere (8,192 for AIME).
- **Config drift:** methods duplicated action settings. Added `configs/actions_frozen.yaml` with a drift check that raises at load time.

---

## 3. Research and method problems

### 3.1 Jev feasibility (Week 1 go/no-go)
- **Checked:** pinned version `jev-1.14.0`, 24/24 valid five-way choices, restricted action lists respected, p95 latency 0.15 s, about $0.03 per 1,000 decisions → **GO**.
- **Problems found, and how each was handled:**
  - **Option order mattered** (the top choice changed in 2 of 10 reorders) → all controllers send options in one fixed order (`criteria_for`).
  - **Probabilities vary slightly between identical calls** (up to ±0.02) → every decision is logged; reruns aren't assumed to be identical, and probabilities are never treated as calibrated.
  - **Jev ignored the remaining-budget field** → the budget is enforced by hard rules (forced `ANSWER`), not left to Jev.
  - **Jev never chose `BRANCH` in the feasibility test** → on real MATH and Game24 states it does branch (8 times on MATH-dev, 80 on Game24-dev), so this concern is resolved.

### 3.2 The verifier is unreliable (VERIFY)
- **Symptom:** in the scripted audit the checker said CORRECT 30 times out of 30. A probe caught only 3 of 20 planted errors. On GPQA it said INCORRECT for 55% of steps, adding "let me fix it" notes that derailed correct reasoning.
- **Fix attempted:** a better probe that plants the error in the result after the last `=` (so it matters), 50 MATH-dev pairs, plus a GPQA-dev false-alarm check. Three checkers were tested under a rule written in advance: V0 (current), V1 (recompute the step), V2 (recompute with thinking).
- **Outcome:** none met every condition. V2 came closest (detection − false alarm = 0.38), but it cost too many tokens, and its low GPQA false-alarm rate came from 56% of its GPQA outputs having no readable verdict. **VERIFY is switched off in the frozen action set; BACKTRACK stays off.**
- **Research takeaway (negative result):** the frozen Qwen3-8B cannot check its own steps reliably at a bounded cost.
- **Update (2026-11-12): Jev as the checker.** Jev's yes/no (`noul`) question was probed on the same items under a new rule written in advance. **It passes:** MATH AUC 0.94; cross-validated held-out detection 65.5%, MATH false alarm 1.9%, GPQA false alarm 11.5% (detection − false alarm = 0.64, against the 0.30 bar), at ~$0.00005 per check. A two-stage check (Jev flag then V1 recompute) narrowly fails (0.298), because V1 misses errors. Remaining limits: the errors were planted single-number edits; Jev misses some end-of-chain arithmetic because it doesn't compute; and GPQA "false alarms" include real errors, since "clean" only means no planted error. `VERIFY` stays off until Jev is checked on natural errors and a new frozen version is re-validated on dev.
- **End-to-end test (2026-11-12): B2 + Jev `VERIFY` — not adopted.** Three-domain dev mean 65.0% vs frozen B2 65.4%: MATH-300 82.0% vs 82.3%, GPQA 41% vs 46% (fails the ≤ 3-point drop rule), Game24 72% vs 68%. Two lessons:
  - **Jev's flags are informative but the note doesn't fix anything.** Flagged problems are mostly ones B2 also gets wrong (74% on GPQA), yet the note fixed 3 and broke 5.
  - **Dev noise is about ±4 points.** Game24 moved +4 with only 6 checks, just because making `VERIFY` available changes the decision sequence. A flag-triggered `BRANCH` or `BACKTRACK` would need its own pre-written test, on more dev data.

### 3.3 Late branches added little
- **Problem:** in the audit, branches started late in easy problems produced near-identical continuations. B1's gain comes from two independent paths from the start.
- **Fix:** kept `branch_mode: resample`, since `BRANCH` is too rare on MATH to tell the modes apart. The `steer` option stays available as an ablation.
- **Status:** open for H3. Jev branches far more often on Game24.

### 3.4 B2 answered too early
- **Problem:** B2 (Jev, no memory) scored 78.0% on MATH-dev, below CONTINUE-only (80.7%). 72 voluntary `ANSWER`s came before Qwen had written a final answer, for a net loss of 6 problems (10 lost, 4 gained). An example: the forced answer `A × B × C × D` when the correct answer was 19440.
- **Fix:** compared three options under a rule written in advance (§3.6):
  - **A0:** the original behaviour, forcing the final answer straight away
  - **A1 "soft finish":** let Qwen wrap up for ≤ 256 tokens before forcing the answer
  - **A2:** require at least 3 reasoning steps before `ANSWER`
- **Result:** A1 was selected. It cut early-answer losses on MATH-dev from 10 to 2.

### 3.5 The `ANSWER` prompt assumed a math answer
- **Problem:** the finalization text `Therefore, the final answer is $\boxed{` made Qwen write values like `1.38` instead of a letter on GPQA. 21 of 120 GPQA finalizations, all graded wrong.
- **Fix:** each grader supplies its own final-answer wording (math, letter, or Game24 expression). The first letter wording ("the correct choice is") gave only 48% letters in a forced-answer check on dev; the explicit one, "the letter of the correct choice (A, B, C, or D) is", gave **29/29**. Game24: 30/30.
- **Status:** closed.

### 3.6 A near-tie under the pre-written rule
- **Problem:** A1 led A0 by 1.44 points of mean dev accuracy, under the 1.5-point tie threshold, so the rule picked the cheaper A0, even though A1 fixed the targeted failure.
- **How we handled it:** we did not override the rule after seeing the results. Instead, a new disjoint dev slice (`math_dev2`, 150 MATH-train problems) and a **new rule written beforehand**: the higher pooled MATH accuracy over 300 problems wins.
- **Result:** A1 **246/300 (82.0%)** vs A0 **236/300 (78.7%)**, ahead on both slices by 5 problems. **A1 frozen.**
- **Lesson:** a tie threshold on a small dev set can be noisier than the effect it's meant to detect. When the evidence points different ways, collect more dev data rather than re-arguing the rule.

### 3.7 Test sets were run before the freeze (by choice)
- **Situation:** the project owner chose to run B0b, B1 and B2 on MATH-500, AIME 2024, Game24 and GPQA Diamond before the freeze, as an exploratory benchmark.
- **Handling:** all four test sets are recorded as seen. The results are marked exploratory and pre-freeze, to be disclosed. They revealed the `ANSWER`-format and verifier problems (§3.2, §3.5), but every **fix was chosen on dev data**. Final Week 3 numbers will be re-run with the frozen setup.
- **Finding:** B1's +6 points on MATH-dev **did not carry over** to MATH-500 (82.8% = B0b). Dev gains of this size can be noise.

### 3.8 Secrets
- **Problem:** the Jev API key and the HF token were pasted into the chat, so they're in the session transcript.
- **Fix:** both live only in `.env` (gitignored, owner-only permissions), with placeholders in `.env.example`. Every commit was checked for both. **Recommended: rotate both keys.**

---

## 4. Where things stand (dev, frozen setup, 2026-11-09)

| Dev set | B0b | B1 (2 paths) | B2 (Jev, no memory) |
|---|---|---|---|
| MATH-dev (150) | 80.0% · 997 tok | **86.7%** · 2,017 tok | 82.0% · 1,076 tok |
| GPQA-dev (100) | 38.0% · 1,446 tok | **46.0%** · 2,924 tok | **46.0%** · 1,595 tok |
| Game24-dev (100) | 58.0% · 1,810 tok | **70.0%** · 3,709 tok | 68.0% · 2,758 tok |

Frozen action set: **CONTINUE / BRANCH / ANSWER** (soft finish). VERIFY is off; BACKTRACK is masked.

## 5. Open issues carried into Week 2

1. **Does memory help?** B3 (question memory) and M (state memory) must beat B2, which now beats B0b, and B1 is a strong bar on MATH.
2. **Possible memorization of MATH train** may inflate dev accuracy compared with MATH-500.
3. **VERIFY and BACKTRACK** stay out unless a cheap, reliable checker is found. Report as a negative result.
   - *Update (2026-11-22):* BACKTRACK is now implemented (one-checkpoint and Jev-targeted rollback; see
     `jev_backtracking_method.md` and `notes/week_checkpoints.md`). It is still **off** in the frozen set; the
     candidates are `configs/methods/prefreeze/b2_jev_backtrack_{one,targeted}.yaml`. A subtle bug avoided:
     after a rollback the regenerated step has the same index, so the old seed key would replay the identical
     text. The seed key gets a `/bt{n}` salt after the n-th backtrack; without backtracks the keys are unchanged.
4. **AIME (30 problems) is too small** to separate methods. Treat it as exploratory, with confidence intervals and several seeds.
5. **The memory traces must be generated with the frozen config** (`configs/actions_frozen.yaml`, version 2026-11-09). Any change after that needs a new version and a disclosed reason.
   - *Update (2026-11-26):* frozen config is now **v2** (`2026-11-26-v2`, BACKTRACK one_checkpoint enabled; v1 archived in `configs/actions_frozen_v1.yaml`). Memory traces are generated under v2; see `notes/week_checkpoints.md`.
6. **Before each run:** the vLLM server stops when the Claude Code session exits. Restart it with `scripts/serve_vllm.sh`.
