# Project methods breakdown (no results)

How the project works, from data to final evaluation. This covers what was built, how each method works,
how GRPO training was run, and the order of the experiments. Final numbers are in `results/final/phase{1,2}/report.md`
and `progress.md`. They are left out here on purpose.

---

## 1. The idea in one paragraph

A frozen **executor** LLM (Qwen3-8B or Qwen3-14B) solves a problem one reasoning step at a time. After every step, a
separate **controller** looks at the state so far and picks one of four **actions**:
- **CONTINUE**: write the next step;
- **BRANCH**: start a second solution path;
- **BACKTRACK**: delete the last step and regenerate it;
- **ANSWER**: stop and give the answer.

If two paths exist at the end, an **answer selector** picks the final answer.

The project asks three things:
1. Does showing the controller past experience (memory) help it choose?
2. Do these interventions help at all compared with plain reasoning?
3. Can a small open model be trained with **multi-turn GRPO** to be a good controller, and how do executor size
   and controller size interact?

The executor itself is never trained. Only the controller's decisions change.

---

## 2. Models

| Role | Model | Details |
|---|---|---|
| Executor (frozen) | Qwen3-8B-AWQ, Qwen3-14B-AWQ | Both AWQ 4-bit, so quantization matches across sizes. Served with vLLM. Thinking mode **off**. Sampling T = 0.7, top-p 0.8, top-k 20 (Qwen's non-thinking defaults). Context 12,288. |
| Controller A: **Jev** | `jev-1.14.0` (TypeSafe "System One" hosted API) | Frozen, pinned version. One API call per decision. It is asked a single `choice` question (`next_action`) over the eligible actions only. Input costs $0.042 per 1M tokens; output is free. If a call fails, the predeclared fallback is CONTINUE. |
| Controller B: **Qwen3 + LoRA** | Qwen3-0.6B / 1.7B / 4B | Thinking off. With no adapter it is the **prompted** baseline (B4); with a GRPO-trained LoRA adapter it is the **GRPO controller**. |
| Memory encoder | `BAAI/bge-small-en-v1.5` | Pinned revision, runs on CPU. Used only for the memory arms. |

**Hardware for the final runs:** 2× RTX PRO 6000 Blackwell (96 GB each). The 8B executor ran on GPU 0 (port 8000)
and the 14B executor on GPU 1 (port 8001), as supervisor services. The controllers ran on the same GPU as their
executor.

---

## 3. The stepwise reasoning loop (shared by every controlled method)

The rules below are frozen in `configs/actions_frozen.yaml` (version `2026-11-26-v2`). Every method that uses the
loop loads this file, and the loader refuses any config that tries to change it.

### 3.1 One step
- The prompt is the problem plus "Solve this problem step by step. Write each step on its own line. At the end,
  put your final answer within \boxed{}." (`prompts/baselines/standard_cot.txt`)
- The executor generates until a blank line (`"\n\n"`), up to 512 tokens. That paragraph is one **step**.
- Each step boundary is a **checkpoint**: the trace can be cut back to it.

### 3.2 What the controller sees (the "controller view")
- The problem text.
- The **last 1,500 characters** of the reasoning so far, with steps labelled `[Step i]`.
- Status:
  - steps on this path;
  - previous actions;
  - number of active paths and branches left;
  - backtracks left;
  - decisions left;
  - remaining token budget.
- Only the **eligible** actions. Ineligible ones are masked out and never offered.

### 3.3 The four actions (VERIFY exists in the code but is disabled)

| Action | What it does | Limits |
|---|---|---|
| CONTINUE | The executor writes the next step on this path. | — |
| BRANCH | Starts a second, independent path from the current checkpoint, re-sampled with a different seed. Both paths are kept to the end. | At most 2 paths per question (one fork). |
| BACKTRACK | "one_checkpoint" rollback: deletes the latest step and regenerates it from the kept prefix with a new seed. | At most 1 per path. At least one of the path's own steps is always kept. |
| ANSWER | "Soft finish": up to 256 tokens of wrap-up, then a short answer stem (≤ 48 tokens) if no answer was produced yet. | — |

### 3.4 Budgets (same for every controlled method)
- **6,144** executor completion tokens per question, and **4,096** per path.
- At most **8** controller decisions per path and at most 64 steps per path.
- 64 tokens are reserved so an answer can always be written.
- When the budget runs out, the path is forced to finish.

### 3.5 Answer selector (shared by every two-path method)
- If both paths give the same answer, that answer is used.
- If one path has no answer, the other path's answer is used.
- If they disagree, the executor gets one greedy call to judge (`prompts/verifier/answer_selector.txt`). It sees
  both solutions, in a random order seeded per problem, and replies `CHOICE: A|B`.

### 3.6 Cost accounting
"Tokens" in every table means **executor completion tokens** for the whole episode:
- every path;
- discarded BACKTRACK work;
- the answer wrap-up;
- the selector call.

Controller tokens are logged separately and are not in this number.

### 3.7 Why these design choices (decided during development, Weeks 1–2)
- **VERIFY was disabled.** No Qwen checker passed the predeclared detection rule. A Jev checker could detect
  planted errors, but adding VERIFY did not improve accuracy.
- **BACKTRACK one_checkpoint was adopted in v2.** It passed a predeclared dev adoption rule. A "targeted" backtrack,
  where Jev chooses the step, was tried and not adopted.
- **ANSWER "soft finish"** was chosen by a predeclared tie-break on a dev set.
- **The stepwise loop matches plain CoT.** CONTINUE-only matched plain CoT on MATH-dev, so pausing at step
  boundaries does not change the executor's behaviour.

---

## 4. Methods (arms) compared

### 4.1 Static baselines (no controller decisions)

| Arm | Name in code | How it works |
|---|---|---|
| **CoT** (B0b) | `b0b_prompted_cot` | One ordinary generation with the same prompt, thinking off, max 4,096 tokens. No stepwise loop. |
| **CONTINUE-only** | `stepwise_continue_only` | The stepwise loop, but the policy always says CONTINUE. Budget 4,096. This checks that splitting into steps is harmless and is the "no intervention" reference. |
| **Fixed two paths** (B1) | `b1_fixed_parallel` | Always two independent CONTINUE-only paths from the start, then the answer selector. Budget 8,192 (4,096 per path). This is "always branch", the static counterpart of BRANCH. |

### 4.2 Jev arms (hosted controller)

| Arm | What changes |
|---|---|
| **Jev** (B2, full v2) | Jev picks among all four actions at each step. No memory. |
| **Jev no-BRANCH** | Same, with BRANCH masked at evaluation time. |
| **Jev no-BACKTRACK** | Same, with BACKTRACK masked at evaluation time. |
| **Jev + question memory** (B3) | Before each decision, 3 retrieved training-problem "cards" are added to Jev's view (see §6). |
| **Jev + state memory** (M) | Same, but the 3 retrieved items are decision records from similar reasoning states. |
| **Jev + random memory** | Same format and length as state memory, but the records are random (from the same domain). This is the control. |

Masking an action at evaluation time measures how much the existing policy relies on that action. It is not
the best possible policy without it, because Jev was not retrained.

### 4.3 Open-weight controller arms

| Arm | What it is |
|---|---|
| **Prompted Qwen** (B4) | Qwen3-0.6B / 1.7B / 4B with no adapter. It reads the same view plus a short system prompt explaining the actions, and scores the action digits (see §7.1). Greedy. It is also the **starting point** of GRPO training. |
| **GRPO controller** (M) | The same Qwen3 model plus the LoRA adapter from multi-turn GRPO, using the `adapter_best/` checkpoint (§7.5). Greedy at evaluation. |

The plan also lists LinUCB (B3 in the RL naming), single-intervention GRPO (B6), warm-start (B5) and further
ablations. These are Phase 3 and were not part of the final Phases 1–2.

---

## 5. Data

### 5.1 Final held-out test sets (2,163 questions)
Built by `scripts/make_heldout_splits.py`. The audit is in `data/splits/heldout_audit.json`.

| Split | n | Origin | Grader |
|---|---:|---|---|
| MATH-1000 (`math_heldout_1000`) | 1,000 | MATH test (Hendrycks et al. 2021) minus MATH-500. Sampled in MATH-500's subject × level proportions. HF `DigitalLearningGmbH/MATH-lighteval`. | math-verify (symbolic equivalence of the last `\boxed{}`) |
| Game24 (`game24_heldout`) | 100 | Tree of Thoughts `24.csv` (Yao et al. 2023), rows 1100–1199. These are harder than the usual ToT test rows 900–999. | Expression checker: uses each given number exactly once and evaluates to 24 |
| Comp math (`compmath_heldout`) | 163 | AIME 2025 (30), AIME 2026 (30), HMMT Feb 2025 (30), HMMT Feb 2026 (33), AMC 2023 (40). AIME and HMMT from MathArena, AMC from `math-ai/amc23`. Every eligible problem is used. The 2026 contests postdate Qwen3's training data. | math-verify |
| OlympiadBench (`olympiad_heldout`) | 500 | OlympiadBench (He et al. 2024), `OE_TO_maths_en_COMP` (open-ended, text-only, English, competition math). Only single-answer, no-unit items. Sampled to keep the answer-type mix: 437 numerical, 51 expression, 8 tuple, 4 interval. | math-verify |
| Countdown (`countdown_heldout`) | 400 | `Jiayi-Pan/Countdown-Tasks-3to4` (TinyZero). 200 puzzles with 3 numbers and 200 with 4. All solvable, target ≠ 24. | Expression checker for the target |

**Checks done before anything was run on these sets:**
- **Pinned versions.** Every HF dataset is pinned to an exact revision hash.
- **Gold answer self-check.** A question is kept only if its gold answer is graded correct by the split's own grader.
- **Exact disjointness.** No overlap by ID, by normalized text, or for number puzzles by the multiset of numbers.
  This was checked against every train, memory, calibration, dev, seen-test and held-out set, and between the five
  sets.
- **Near-duplicate screen.** Word-trigram Jaccard ≥ 0.5 against MATH train, MATH-500 and AIME 2024. Near-duplicates
  were removed before sampling (309 from the new MATH pool, 7 from OlympiadBench).
- **Frozen before use.** The sets were frozen before any result on them was viewed and were never used for tuning.

**Roles:**
- MATH-1000 and Game24 are **in-distribution**: the same sources as the training data.
- Comp math, OlympiadBench and Countdown are **transfer / out-of-distribution** for every method.
- The macro mean weights the five splits equally. The **two-split macro** (MATH + Game24 only) is also reported so
  the original plan's definition stays available.

### 5.2 Development and training data (all from training sources, never from the test pools)

| Split | n | Source | Used for |
|---|---:|---|---|
| `math_memory`, `gpqa_memory`, `game24_memory` | 600 / 248 / 300 | MATH train, GPQA main/extended, `24.csv` | Building the experience memory |
| `math_rl_train`, `game24_rl_train` | 800 / 300 | MATH train (minus dev), `24.csv` rows outside dev/test/held-out | GRPO training (the fixed 1,100 IDs) |
| `math_rl_cal`, `game24_rl_cal` | 100 / 50 | Same sources | GRPO checkpoint selection and the recipe pilots |
| MATH pooled dev, GPQA-dev, Game24-dev | 300 / 100 / 100 | MATH train, GPQA, `24.csv` rows 800–899 | Development comparisons (Weeks 1–3) |

**Seen sets.** MATH-500, AIME 2024, GPQA Diamond and Game24 rows 900–999 were run once early as an exploratory
benchmark. They are therefore marked **SEEN** and only usable as secondary results. This is why fresh held-out
sets were built.

**Exhausted sources:**
- **Game24:** `24.csv` holds all 1,362 solvable puzzles, and every row is assigned.
- **GPQA:** Diamond is seen, and main/extended went to memory and dev.

This is why Countdown was added as Game24's sibling and GPQA has no held-out split.

---

## 6. Experience memory (the original hypothesis)

**Hypotheses:**
- **H1:** state memory beats no memory.
- **H2:** state memory beats question memory.

### 6.1 Building the memory bank (training problems only)
1. **Pass 1: on-policy traces.** Jev (frozen v2, no memory) solved the memory pools (1,146 problems), and every
   decision was saved as a **decision record**, giving 7,306 records. Each record holds:
   - the state Jev saw (problem, prefix steps, recent 1,500-character trace, previous actions, budget, eligible
     actions);
   - the action taken and Jev's probabilities;
   - the outcome downstream (path correct, final correct, tokens spent after the decision).
2. **Pass 2: paired counterfactual trials.** From 150 saved prefixes, the alternative actions were forced from
   the same state and run to the end (417 trials, one rollout each). Comparing outcomes from the same prefix is
   stronger evidence than the single on-policy outcome.
3. The result is `data/memory/memory_v1.jsonl` (schema `mem-v1`), read-only.

### 6.2 Retrieval (`configs/retrieval.yaml`)
- **Encoder:** bge-small. There are two indexes:
  - a **question index**, with one vector per training problem;
  - a **state index**, with one vector per decision record. Its text is the trace tail, previous actions and a
    budget bucket; the problem is kept out so long problems don't crowd out the trace.
- **Question memory (B3):** retrieves by question similarity and shows a **problem card**: that training problem's
  controller actions and outcome.
- **State memory (M):** scores each record as 0.5 · cos(question) + 0.5 · cos(state) and shows the **decision
  record**: state, action taken, outcome, paired trials.
- **Random memory:** random records from the same domain, rendered the same way (seed 20261126).
- **Same settings for all three:**
  - k = 3 memories per decision;
  - at most 500 characters each, so all three arms get the same amount of retrieved text;
  - at most one memory per source problem;
  - always the same domain;
  - answers are never shown;
  - forced decisions retrieve nothing.
- **Domain mapping at test time:** Countdown uses the Game24 memory, and Comp math and OlympiadBench use the MATH
  memory.
- The memories go into Jev's view as `retrieved_experiences`.

### 6.3 Process history
- Memory was tested first on dev. It did not help, and an analysis pointed to likely reasons:
  - about 75% of the records shown are CONTINUE records with noisy single-rollout outcomes;
  - early states are dominated by the restated problem;
  - Jev reacts to "similar state → CONTINUE → wrong" by switching actions, which breaks more problems than it
    fixes.
- Because of this, the project moved to learned controllers (GRPO). The memory arms were kept as a **negative
  ablation** and confirmed once on the held-out set, at 8B only.
- **Retrieval quality check:** a leave-one-out test showed only weak signal (outcome AUC 0.52–0.62 vs 0.50 for
  random).

---

## 7. Multi-turn GRPO controller

### 7.1 How the Qwen controller makes a decision (`src/egpc/rl/prompt.py`, `policy.py`)
- **Prompt:** Qwen3 chat template, thinking disabled. It has:
  - a system prompt explaining the actions and that "every generated token costs compute";
  - the controller view (§3.2);
  - a numbered list of eligible actions with **fixed numbers** (CONTINUE = 1 … ANSWER = 5).
- The prompt ends with `Action: `.
- **No text is generated.** The model's logits for the single tokens "1"–"5" at that position are read, masked to
  the eligible actions, and softmaxed. Every decision is therefore valid by construction.
- **Action selection:** sampled at temperature τ = 1.0 during training, argmax (greedy) at evaluation.
- **Batching:** many episodes run concurrently, and an async batch scorer groups their decisions into one forward
  pass.

### 7.2 Episode reward (`src/egpc/rl/reward.py`)
- C = executor completion tokens for the episode (§3.6), with λ = 0.2 and B = 2,000.
- **Linear:** R = 1[correct] − λ · C / B.
- **Gated (adopted):** R = 1 − λ · C / B if correct, else 0. A cheap wrong answer is never rewarded over an
  expensive wrong answer.
- Errored episodes get the failure reward at the full budget cost.

### 7.3 GRPO objective (`src/egpc/rl/grpo.py`, `trainer.py`)
- **Group:** G episodes of the same question with the same controller (G = 8).
- **Advantage:** A_i = (R_i − mean) / max(std, 0.1). The 0.1 floor exists because most groups are all-correct or
  all-wrong. Their spread then comes only from small token differences, and plain normalization would blow those
  up to ±1. Groups with zero spread carry no signal and are **dropped**.
- **Credit:** every decision in an episode gets that episode's advantage. This is coarse, episode-level credit, and
  is why the method is "multi-turn".
- **Loss:** a PPO-style clipped objective, averaged per episode then per group:
  - formula: −(1/G′) Σ_i (1/T_i) Σ_t [ min(ρA, clip(ρ, 0.8, 1.2)A) − β · KL_t ];
  - T_i = scored decisions in episode i;
  - forced decisions (only one eligible action) are not scored.
- **KL term:** the **exact** KL between the current and the reference policy over the small action set, with
  β = 0.02. The reference is the starting prompted model (adapter off).
- **Update:** 2 epochs per iteration. The gradient is accumulated over minibatches of 16 decisions, sorted by
  length, with one AdamW step per epoch. Epoch 0 is exactly on-policy (ρ = 1), and epoch 1 exercises the clip.
- **LoRA:** r = 16, α = 32, dropout 0, on all attention and MLP projections. Trainable parameters: 0.6B ≈ 10M,
  1.7B ≈ 17M, 4B ≈ 33M.
- **Optimizer settings:** learning rate 1e-5, no weight decay, gradient-norm clip 1.0.

### 7.4 Training data and schedule (`configs/rl_train_phase3.yaml`)
- **Same data for every cell:** the same **1,100 training IDs** (800 MATH + 300 Game24), the same order and the
  same seed (seed 1).
- **Schedule:** 16 questions per iteration × 8 rollouts = 128 episodes per iteration. 69 iterations is one pass
  over the 1,100 questions.
- **No dynamic sampling,** so every cell sees exactly the same questions and the same number of groups.
- **The executor is frozen** and served by vLLM. Rollouts run 128 at a time.
- **Tracking:** everything is logged to W&B (project `cs260-grpo-controller`).

### 7.5 Checkpoint selection (predeclared, calibration only)
- **Calibration schedule:** greedy evaluation on calibration (`math_rl_cal` + `game24_rl_cal`, 150 questions)
  every 5 iterations, plus iteration 0 (the untrained prompted model) and the final iteration.
- **Rule, fixed before training:**
  - best = highest calibration domain-mean accuracy among checkpoints from iteration ≥ 1 with ≤ 2,000 tokens per
    question;
  - ties go to fewer tokens, then to the earlier iteration.
- **Outputs:** the decision is written to `selection.json`. `adapter_best/` is what gets evaluated.
  `adapter_final/` plus the optimizer state is also saved.
- **Upload:** each run's best and last adapters went to a private HF repo, `Johnathan-aguilar-350/<run_id>`, and
  each run has a row in `results/rl/run_manifest.jsonl`.

### 7.6 Choosing the recipe: pilots before the grid
- **Anchor cell:** the 8B executor with the 1.7B controller.
- **Pilots:** each changed **one factor** from the anchor T0 (linear reward, G = 4, τ = 1.0):
  - **T3:** gated reward;
  - **T4:** G = 8;
  - **T1:** controller temperature 1.3.
- **Freeze rule, written before the pilots ran** (`results/rl/pilots/freeze_rule.json`): a factor is adopted if it
  either
  - beats T0 by ≥ 2 points calibration accuracy, or
  - is within 2 points while cutting tokens ≥ 10% or raising the share of mixed-correctness groups ≥ 10 points.
- **Shortened pilots.** The pilots were stopped after their iteration-15 evaluation, and the metric became the mean
  of the iteration-10 and iteration-15 evaluations. This amendment was written down before those evaluations
  existed (`freeze_rule_amendment.json`).
- **Frozen recipe:** **G = 8, gated reward, τ = 1.0.**
- **Deferred:** T2 (warm start from counterfactual data), T5 (more passes), T6 (λ sweep) and T7 (difficulty
  sampling).

### 7.7 The training grid
- **Full 2 × 3 factorial:** executor {8B, 14B} × controller {0.6B, 1.7B, 4B}, giving 6 separate training runs with
  IDs `rl_e{8,14}_c{06,17,4}_recipe_v2_trainseed01`.
- **One training seed** (user decision).
- **Each controller is trained against its own executor.** A controller trained on 8B is never used on 14B.
- **Concurrency:** the three controllers of one executor trained at the same time against the same executor server.
- **Wall time:** about 9–12 h per run, about 22 h for both blocks.

### 7.8 History: why the recipe looks like this
- An earlier pilot (8B + 1.7B, G = 4, linear reward) found three problems:
  - training barely changed accuracy over the prompted start;
  - BACKTRACK was never learned;
  - the prompted 1.7B model BRANCHes at the first decision on almost every Game24 problem.
- A paired audit (30 MATH + 30 Game24 prefixes, 4 rollouts per action) found no clear benefit of any single
  intervention over CONTINUE. Any gain therefore has to come from **when** to intervene.
- A "v2" run with a bigger pool and dynamic sampling changed several factors at once and gave each cell different
  training exposure. It was replaced by the controlled Phase III recipe above.

---

## 8. Final evaluation process

### 8.1 Protocol
- **Same inputs for every arm:** the five held-out splits and the same question IDs.
- **One predeclared evaluation seed (seed 0)** for every arm (user decision). Seeds are never picked after the fact.
- **Frozen beforehand:** every configuration and adapter was fixed before any held-out result was viewed. Nothing
  was tuned on these results.
- **Request concurrency:** 32 per arm. Phase 1 started at 16 and was raised to 32 mid-run; this changes speed,
  not results.
- **Error checking:** every episode was checked for errors.

### 8.2 Phases

| Phase | Arms | Executors |
|---|---|---|
| **Phase 1** | CoT, CONTINUE-only, fixed two paths, Jev, Jev no-BRANCH, Jev no-BACKTRACK (both executors); Jev + question / state / random memory (8B only) | 8B: 9 arms; 14B: 6 arms (15 arms, 32,445 episodes) |
| **Phase 2** | Prompted Qwen and GRPO (best adapter) for each of the 3 controller sizes | 8B and 14B (12 arms, 25,956 episodes) |
| Phase 3 (not run) | LinUCB, single-intervention GRPO (B6), warm start (B5), retrained ablations | — |

The 8B and 14B blocks ran in parallel, one executor per GPU. Phase 2's vLLM memory share was lowered to 0.50
after a 4B controller ran out of GPU memory. The partial runs were discarded and restarted; no completed episode
was affected.

### 8.3 Statistics (`scripts/final/phase1_report.py`, `phase2_report.py`)
- **Accuracy:** per split, plus the five-split macro mean (equal weight per split).
- **95% confidence intervals:** paired bootstrap over question IDs, resampled within each split and jointly
  across the two arms being compared (B = 10,000).
- **p-value for a macro difference:** paired sign-flip permutation test (20,000 draws).
- **Multiple comparisons:** Holm correction over the **predeclared primary contrasts** only.
  - **Phase 1, 7 contrasts:** Jev vs CoT, Jev vs CONTINUE-only and Jev vs fixed two paths at each executor, plus
    state memory vs no memory at 8B.
  - **Phase 2, 12 contrasts:** GRPO vs prompted and GRPO vs Jev, for each of the 6 cells.
  - Everything else (ablations, other memory arms, GRPO vs static baselines) is **exploratory**, with uncorrected
    p-values.
- **Per split:** fixes / breaks (questions one arm gets right and the other wrong) and an exact McNemar test.
- **Also reported:**
  - tokens per question;
  - truncation and no-answer rates;
  - Jev API cost;
  - action frequencies (share of CONTINUE / BRANCH / BACKTRACK / ANSWER, decisions per question, first decision).
- **Known caveats recorded in the reports:**
  - one MATH item is a grader false negative ("70, 110" vs gold "70,110"); it was left as graded, and a
    sensitivity check without the flagged items changed nothing;
  - 14B CoT's low Game24 score is real model behaviour (it reuses or invents numbers), not a grading bug.

---

## 9. Likely questions and short answers

**Why a separate controller instead of letting the model reason natively?**
It makes search and rollback explicit and budgeted. A small policy can then be studied and trained on its own,
while the executor stays fixed.

**Why turn thinking off?**
The executor's thinking mode would hide its own search inside one long generation. Turning it off makes the
step-level interventions the only source of branching and backtracking, and keeps the cost comparable across arms.

**Why is "Jev" the reference?**
It is a strong, frozen, off-the-shelf controller with no training. It is the bar a trained small model should clear.

**How is the controller restricted to valid actions?**
It never generates text. Only the logits of the eligible action digits are scored, and masked actions get
probability 0.

**What exactly does GRPO optimize?**
The expected episode reward: correct, minus a small token cost, with the cost applied only to correct episodes. It
is optimized relative to the other 7 rollouts of the same question, with a KL leash to the starting prompted model.

**Why one evaluation seed?**
A user decision to fit compute. Run-to-run noise was measured on dev at about ±2–3 points, so the paired bootstrap
CIs and Holm-corrected tests carry the uncertainty claims.

**How do you know the test sets weren't seen?**
- They were built from untouched pools with exact and near-duplicate screens.
- Their versions are pinned.
- They were frozen before any result was viewed.
- The earlier exploratory test sets are labelled SEEN and are not used for claims.

**Why are some p-values Holm-corrected and others not?**
Only the comparisons declared before seeing results are corrected (7 in Phase 1, 12 in Phase 2). Everything else is
labelled exploratory.

**Was the executor ever trained?**
No. Only the controller's LoRA adapter is trained, and the executor is the same frozen AWQ model throughout.

**How is the checkpoint chosen without peeking at test data?**
A rule fixed before training picks the best calibration accuracy under a 2,000-token cap. Calibration questions
come from the training sources and are disjoint from both training and test.

**Why is the memory bank so noisy?**
Most records are CONTINUE decisions labelled by a single rollout's outcome. A correct final answer does not mean
the action was the best one. Paired trials exist for only 150 prefixes.

**Where is everything?**

| What | Where |
|---|---|
| Configs | `configs/` (frozen actions, methods, training) |
| Code | `src/egpc/` (executor loop, Jev controller, memory, RL) |
| Scripts | `scripts/` (split building, training, final runs, reports, figures) |
| Reports | `results/final/phase{1,2}/report.md` |
| Figures | `figures/` |
| Full development log | `notes/week_checkpoints.md` |
