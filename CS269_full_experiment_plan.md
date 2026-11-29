# CS 269 — Adaptive Reasoning: Complete Experimental Plan

**Revision:** November 28, 2026 | **Target:** workshop-level research paper

**Sources:** `progress(1).md` (current implementation and results) and `experience_guided_adaptive_reasoning_4_week_plan.md` (original protocol). This document expands the existing work into the requested executor/controller scaling study. Proposed experiments are not completed results.

## 1. Research questions

1. Does retrieving historical state–action–outcome experience improve inference-time reasoning control over question retrieval, random retrieval, and no memory?
2. Does executor capacity (Qwen3-8B, 14B) change the effectiveness of Jev-controlled reasoning and the utility of branching/backtracking?
3. How do executor capacity and controller capacity (Qwen3-0.6B, 1.7B, 4B) interact in multi-turn GRPO training?
4. Does multi-turn learning improve intervention selection beyond prompting, contextual bandits, single-intervention learning, and simple static policies?
5. Which configurations improve the end-to-end accuracy–compute frontier, and why do others fail?

**Primary contribution to test:** learned coordination of explicit search and rollback operations under a finite budget, including how executor capacity affects intervention value and controller learning. Do not claim external GRPO controllers, branching, or backtracking are themselves novel. The experience-memory study is a separate earlier hypothesis, not a component of the new RL controller.

## 2. Shared experimental protocol

### 2.1 Models and action interface

- Frozen executors: Qwen3-8B, Qwen3-14B. Existing executor is Qwen3-8B-AWQ. Verify availability and pin exact checkpoints, quantization, chat templates, thinking mode and serving versions. Use equivalent quantization across sizes for the main comparison; if not feasible, document the confound and rerun an anchor in matched precision.
- Controllers: Jev (frozen API), prompted or LoRA-trained Qwen3-0.6B, 1.7B, 4B with thinking disabled; LinUCB as a lightweight learned baseline.
- Shared v2 actions: CONTINUE, BRANCH (one fork, at most two paths), BACKTRACK (one checkpoint), ANSWER (soft finish). VERIFY remains disabled in the main study because the earlier verifier did not improve outcomes. Preserve the action masks, segment boundaries, stop conditions, answer selector and hard budgets across all matched methods.
- All GRPO controllers are trained separately against their designated frozen executor. Do not treat a controller trained on 8B and transferred to 14B as a substitute for the 14B-trained configuration.
- Log the actual executor and controller input/output tokens, cached tokens, calls, latency, GPU time, selector overhead, retrieval overhead and Jev API cost. Distinguish executor generation savings from end-to-end savings. Report total work and wall-clock time separately.

### 2.2 Data and split protocol

| Split | Size | Use |
|---|---:|---|
| math_memory | 600 | Historical experience construction |
| gpqa_memory | 248 | Historical experience construction |
| game24_memory | 300 | Historical experience construction |
| math_rl_train | 800 | RL training |
| game24_rl_train | 300 | RL training |
| math_rl_cal | 100 | Checkpoint and hyperparameter selection |
| game24_rl_cal | 50 | Checkpoint and hyperparameter selection |
| MATH pooled dev | 300 | Comparative development evaluation |
| GPQA-dev | 100 | Development / cross-domain transfer |
| Game24-dev | 100 | Comparative development evaluation |
| math_heldout | 1,000 (expanded from 500) | Locked final evaluation |
| game24_heldout | 100 | Locked final evaluation |
| compmath_heldout | ~150 | Locked final evaluation (AIME 2025/2026, HMMT Feb 2025/2026, AMC 2023) |
| countdown_heldout | ~300–500 | Locked final evaluation (OOD sibling of Game24) |
| olympiad_heldout | ~500 | Locked final evaluation (OlympiadBench math, text-only, English, open-ended) |

**Expanded final evaluation set (added 2026-11-29).** The original two held-out splits (600 questions, two domains) are too small and too narrow for final claims across six cells, so three new splits were added and `math_heldout` was doubled. Fresh data is limited: Game24 is exhausted (`24.csv` holds all 1,362 solvable 1–13 puzzles and every row is already assigned), and GPQA is exhausted (Diamond is seen; main and extended went into memory/dev). MATH test still has ~4,000 problems outside MATH-500 and the original `math_heldout`.

- `math_heldout`: add 500 problems from the unused MATH test pool, same MATH-500 strata, disjoint from the existing 500. In-distribution; halves the MATH CI width.
- `compmath_heldout`: hard competition math where BRANCH/BACKTRACK should matter most. The 2026 contests postdate Qwen3's training data and are the least contaminated.
- `countdown_heldout`: Countdown with 3–4 numbers and new targets; the same search structure as Game24 with fresh puzzles.
- `olympiad_heldout`: OlympiadBench `OE_TO_maths_en_COMP` (~674 problems), open-ended answers only, proof problems excluded; sample 500, or use all after deduplication. Gives hard-math power beyond ~150 contest problems.
- The new splits are transfer/OOD for every method: none is used in RL training or calibration, and no configuration may be tuned on them.
- Before freezing: confirm exact Hugging Face repos and revisions; build and validate answer checkers (integer/expression for contests, an expression verifier for Countdown, a symbolic equivalence checker for OlympiadBench's expressions, intervals, tuples and units, validated on a hand-checked sample); check disjointness against all train/memory/calibration/dev/seen splits, including normalized-text near-duplicates (MATH vs AMC/AIME/OlympiadBench, OlympiadBench vs the contest split) and equivalent Countdown/Game24 operand permutations; record and drop overlaps; write `data/splits/*_heldout.json` and register them in `configs/base.yaml`.
- Optional if compute allows: an Omni-MATH sample, and a non-math transfer set (MMLU-Pro STEM sample, SuperGPQA or ZebraLogic, ~300) to replace GPQA as the cross-domain check.

MATH-500, AIME 2024, GPQA Diamond and Game24 rows 900–999 have previously been inspected; report only as secondary/seen benchmarks. The final held-out Game24 rows are 1100–1199 and may be harder. Verify exact IDs, normalized text/near-duplicate overlap (including equivalent Game24 operand permutations), and training/calibration/dev/held-out disjointness before launching. Verify whether historical memory and RL pools overlap; disclose any overlap and keep all training evidence out of evaluation. GPQA is not in RL training; describe it as cross-domain development transfer, not untouched OOD testing.

Use at least two evaluation seeds per arm (three preferable), shared question IDs and predeclared seed lists. Use at least two independent training seeds for key GRPO comparisons, ideally all six cells. Never select the best test seed. Choose checkpoints on calibration only. Reserve held-out results until every final configuration is frozen.

### 2.3 Existing results to retain

- Original memory study: 7,306 decision records from 1,146 problems; 417 paired trials on 150 prefixes; retrieval outcome AUC 0.52–0.62.
- Jev memory dev: no memory rerun 66.8%, question memory 64.2%, state memory 61.8%, random memory 66.3% (macro domain mean). State memory versus no memory: 16 fixed / 35 broken, reported paired p=0.01. Do not present the selected 69.9% as an unbiased baseline.
- Latest RL dev session: Jev 65.3% / 1,505 executor tokens; prompted 1.7B 61.7% / 1,477; LinUCB 59.8% / 1,027; GRPO iter40 61.7% / 1,187; GRPO iter69 61.2% / 1,273.
- The 8B × 1.7B initial GRPO run is a completed pilot, not automatically a final matrix result: G=4, one pass, linear reward, 69 iterations. BACKTRACK ≤0.1%; nearly universal first-decision BRANCH on Game24. The earlier paired audit (60 prefixes, four rollouts/action) found no statistically clear intervention benefit.
- Recover missing `results/rl/`, `results/logs/rl_pilot/`, adapters, LinUCB state and B4 predictions from the `/workspace` volume, or rerun. Existing 150-question MATH baseline results must not be compared as though they were evaluated on pooled 300.

## 3. Phase I — Experience-guided reasoning (original study first)

Keep Qwen3-8B fixed for this phase. This isolates memory rather than mixing memory quality with model scaling. Preserve the original results as historical findings even if reruns disagree.

| ID | Experiment | Status / required work |
|---|---|---|
| EG-01 | Standard prompted CoT (B0b) | Existing; rerun on common split |
| EG-02 | Fixed two paths (B1), same selector | Existing; rerun on common split |
| EG-03 | Jev no memory, frozen v2 | Existing; fresh matched rerun |
| EG-04 | Jev question-level memory | Existing; repeat seeds |
| EG-05 | Jev state-level memory | Existing; repeat seeds |
| EG-06 | Jev random memory, matched length | Existing; repeat seeds |
| EG-07 | Jev no BRANCH | Pending matched ablation |
| EG-08 | Jev no BACKTRACK | Repeat under frozen v2 if prior adoption comparison is not identical |
| EG-09 | CONTINUE-only executor | Existing fidelity test; repeat on common split |
| EG-10 | Retrieval quality / action divergence audit | Existing partial; extend analysis |
| EG-11 | Counterfactual-quality memory (optional) | Test paired evidence rather than predominantly single-rollout CONTINUE records |

### Execution checklist

- [ ] Recover memory index and predictions; reproduce BGE-small, same-domain retrieval, k=3, ≤500 chars/item, state similarity 0.5 question + 0.5 state.
- [ ] Verify every displayed memory record originates from training data; match context lengths and prompts across memory arms as closely as possible.
- [ ] Run EG-01–09 on MATH pooled 300, GPQA-dev 100, Game24-dev 100 using common seeds and fresh EG-03 reference.
- [ ] Report paired accuracy and cost deltas, per-domain and macro mean, retrieval relevance, action frequencies, memory-induced divergence, fixes/breaks and paired uncertainty.
- [ ] Examine whether noisy action labels, question-dominated embeddings, and the predominance of CONTINUE records explain the negative result. Treat these as hypotheses unless experimentally isolated.
- [ ] If EG-11 is run, compare with the original state memory at matched retrieval length and disclose the smaller paired evidence pool. Do not tune memory on held-out data.
- [ ] Freeze the original memory method; include its held-out confirmation in Phase VI.

**Deliverable:** Memory comparison table, action-divergence analysis, and defensible negative or positive finding. Do not discard the original study just because its hypothesis failed.

## 4. Phase II — Jev executor scaling (8B, 14B)

### 4.1 Required baseline matrix

| Method | 8B | 14B |
|---|---|---|
| Standard CoT | J8-COT | J14-COT |
| CONTINUE-only segmented executor | J8-C | J14-C |
| Fixed two paths | J8-F2 | J14-F2 |
| Jev full v2, no memory | J8-FULL | J14-FULL |
| Jev no BRANCH | J8-NBR | J14-NBR |
| Jev no BACKTRACK | J8-NBT | J14-NBT |
| Jev CONTINUE/ANSWER only | J8-CA | J14-CA |

All 14 cells are required development comparisons; reuse Phase I runs only when split, seed, model, and configuration match exactly. Run a small smoke test first (e.g., 20 per domain) and then the full dev suite. This phase does not require GRPO training.

### 4.2 Counterfactual intervention audit (critical before RL scaling)

- [ ] Build a common training-only sample of 30 MATH + 30 Game24 problems initially; expand if precision is inadequate.
- [ ] Generate native prefixes separately using each executor under identical collection rules. Sample early/late and promising/error-prone states; log sampling strata. Do not select prefixes based only on eventual failure.
- [ ] From each saved eligible prefix, force CONTINUE, BRANCH, BACKTRACK, and ANSWER where applicable, then resume a fixed, declared continuation policy. Use ≥4 independent rollouts per action initially; compare within prefix, holding remaining budget and selector fixed.
- [ ] Additionally run a shared-prefix cross-executor audit to isolate continuation capability from prefix quality. Label it as a transfer experiment, since prefixes may be unnatural for another executor. Do not mix these estimates with native-prefix estimates.
- [ ] Report mean action benefit versus CONTINUE, recovery/harm, conditional benefit by problem difficulty and prefix position, token cost, branch diversity and selector oracle gap. Cluster uncertainty at problem level; rollouts within one prefix are not independent problems.
- [ ] Compare intervention effectiveness across executor sizes using paired problem-level contrasts and confidence intervals.

**Decision interpretation:** A larger model may improve intervention execution, but it may also reduce the need for interventions. If all sizes show weak intervention value, inspect checkpoint semantics, alternative-generation prompts and selector quality before attributing failure to controller capacity. Negative audit results do not cancel the requested scaling matrix.

**Deliverable:** Accuracy–cost plots by executor size; intervention-value table for both sizes; fresh Jev anchor for later RL comparisons.

## 5. Phase III — Multi-turn GRPO scaling (full 2 × 3 factorial)

### 5.1 All six required trained configurations

| Frozen main reasoner | Qwen3-0.6B controller | Qwen3-1.7B controller | Qwen3-4B controller |
|---|---|---|---|
| Qwen3-8B | RL-E8-C06 | RL-E8-C17 | RL-E8-C4 |
| Qwen3-14B | RL-E14-C06 | RL-E14-C17 | RL-E14-C4 |

Each cell is a separate LoRA multi-turn GRPO training run followed by evaluation. All six are required, not just the diagonal or best controller at each scale. The old E8-C17 run serves as a pilot and must be rerun if the final recipe changes.

### 5.2 Stabilize the training recipe before launching the grid

Use E8-C17 as the initial diagnostic anchor, then validate the selected recipe on E14-C17 using short calibration pilots. Change one factor at a time where feasible; do not compare a fully changed recipe against the old run and attribute improvement to one factor.

| ID | Change from anchor | Question |
|---|---|---|
| T0 | Existing linear reward, G=4, prompted initialization | Reproduce failure mode |
| T1 | Higher rollout temperature or entropy bonus | Can exploration overcome first-action BRANCH bias? |
| T2 | Counterfactual SFT/preference warm start (B5) | Does better initialization improve policy diversity? |
| T3 | Correctness-gated reward | Does avoiding reward for cheap wrong answers improve learning? |
| T4 | G=8 vs G=4 | Does group diversity improve usable advantages? |
| T5 | Additional pass(es) | Does training progress beyond the one-pass plateau? |
| T6 | Cost coefficient sweep (suggested 0, 0.1, 0.2, 0.4) | Which operating points are Pareto-efficient? |
| T7 | Difficulty-stratified training (optional) | Does sampling solvable-but-challenging problems improve reward signal? |

- [ ] Construct warm-start examples using repeated, paired action outcomes from training-only prefixes. Label action preference using expected correctness and cost, not a single successful rollout. Exclude or downweight ambiguous ties; log coverage across actions. Prefer native executor-specific evidence for each final cell if warm-starting.
- [ ] Inspect action logits, entropy, eligibility and sampling at the first decision. Confirm ANSWER and BACKTRACK semantics and masks.
- [ ] Compare calibration accuracy, cost, BRANCH/BACKTRACK use, mixed-correctness groups, advantage variance, KL, clip fraction, premature ANSWER share and budget-forced stops.
- [ ] Freeze a shared recipe after pilots (or predeclare and disclose any size-specific adjustment). Do not force backtracking frequency upward as a success metric; useful interventions are the goal.

### 5.3 Proposed common training recipe to validate

- LoRA rank 16 as the starting point, shared target-module policy and optimizer settings; log trainable parameter counts. Controller thinking off, masked action logits, frozen executor, fixed reference policy.
- Existing implementation: clip 0.2, exact masked KL beta=0.02, per-trajectory normalized decision weighting, drop zero-standard-deviation groups, optional advantage std floor (existing 0.1). Preserve these unless calibration demonstrates a reason to change them.
- Existing reward: `R = 1[correct] - lambda * C / 2000`, where C is executor token cost including selector under the existing accounting convention. Proposed gated alternative for comparison: `R = 1[correct] * (1 - lambda * C / 2000)`. Verify the actual implemented gated formula before using this description; use a consistent bounded cost convention if needed. Incorrect trajectories receive no length-dependent bonus in the proposed gated variant.
- Start with G=8 and identical 1,100 training problem IDs, order and number of rollout groups across configurations, subject to calibration results. Match training exposure and inference budgets; record actual executor tokens and GPU-hours. If matching exposure and training compute yields different rankings, report a separate compute-matched comparison rather than claiming both are controlled simultaneously.
- Greedy evaluation every fifth adapter on the same calibration splits; predeclare checkpoint selection (e.g., maximize calibration accuracy under a fixed compute cap, tie-break lower total cost). Keep final checkpoint results as secondary; never select on dev or held-out after calibration freeze.
- Save adapters, optimizer states, exact config, prompt, split manifest, seed, reference model, training curves and predictions for each cell.

### 5.4 Matched controls for the factorial

| Control | Required coverage | Why |
|---|---|---|
| Prompted Qwen (B4) | All 6 executor/controller cells | Isolate improvement due to training |
| LinUCB (new B3) | One per executor size (2) | Lightweight learned control baseline, trained on matched executor evidence |
| Jev v2 (B2) | One per executor size (2), fresh session anchors | Strong non-RL baseline |
| Single-intervention GRPO (B6) | Prefer all 6; minimum one fixed controller size across both executors | Test value of repeated decisions |
| Warm-start-only (B5) | All cells using warm start, at least evaluate saved initial adapter | Separate GRPO from supervised initialization |
| CoT, fixed two paths, CONTINUE-only | Each executor size; reuse Phase II where matched | Static compute and fidelity baselines |

For B6, allow one learned intervention at a defined eligible boundary and then a fixed continuation policy. Match action eligibility at that boundary, executor and selector; match total training executor tokens as closely as possible and report rollout counts. Also compare at matched inference budgets. Specify the boundary and downstream policy in configuration. A first-step-only policy cannot invoke BACKTRACK if no checkpoint exists; choose a shared eligible boundary or acknowledge that difference explicitly.

### 5.5 Execution order

- [ ] Train/evaluate E8-C17 stabilized anchor; complete B6 and B4 at this anchor.
- [ ] Train E14-C17; validate executor scaling at fixed controller size.
- [ ] Train E8-C06 and E8-C4; validate controller scaling at fixed executor size.
- [ ] Train E14-C06, E14-C4; complete full factorial.
- [ ] Complete all six matched B4 evaluations and the two LinUCB baselines; complete B6 coverage and B5 evaluations as specified.
- [ ] Repeat independent training seeds (all six if feasible, otherwise anchor and principal comparisons), and run common evaluation seeds on MATH pooled 300, GPQA-dev 100, Game24-dev 100.
- [ ] Measure scaling interaction: compare controller-size effects at each executor size and executor-size effects at each controller size, both raw accuracy and improvement relative to each cell's prompted baseline. Use paired differences and uncertainty; do not infer size causality if other settings changed.

## 6. Phase IV — Ablations and mechanisms

Run all core ablations on a predeclared representative configuration (default E8-C17 for continuity) and the best calibration-selected configuration if different. Repeat action masking and B6 on one controller size across all executors where feasible. This avoids multiplying every expensive retraining ablation by six while preserving the full main factorial.

| ID | Experiment | Training required? | Main question |
|---|---|---|---|
| A1 | No BRANCH, evaluation-time mask | No | Reliance on branching |
| A2 | No BACKTRACK, evaluation-time mask | No | Reliance on rollback |
| A3 | No compute penalty, lambda=0 | Yes | Role of efficiency reward |
| A4 | Fixed rollback vs learned checkpoint head | Yes, matched variants | Value of choosing rollback position |
| A5 | CONTINUE/ANSWER only | No initially | Is the gain merely stopping? |
| A6 | Single vs multi-turn GRPO | Yes (B6) | Value of sequential coordination |
| A7 | Warm-start only vs warm-start + GRPO | No extra if B5 saved | Incremental value of RL |
| A8 | Budget feature removed / shuffled | Optional retrain; distinguish perturbation | Does the policy use remaining budget? |
| A9 | No-BRANCH and no-BACKTRACK retrained variants | Optional | Adaptation after removing an action |
| A10 | Cross-executor transfer of trained controllers | Optional, inference only | Do learned policies generalize across model sizes? |

Evaluation-time masking measures reliance of the existing policy under a changed action set, not the best achievable policy without that action. A2 is weak evidence if BACKTRACK is never used. Run A4 only after sufficient rollback examples exist, or report explicitly that the checkpoint comparison is uninformative. For A4 use the existing checkpoint head (`A`–`H`, up to eight recent checkpoints), with a fixed checkpoint comparator and otherwise identical training. Record checkpoint selection validity.

### Mechanistic analyses (required)

- [ ] Action frequency by domain, executor/controller size, decision index, difficulty and remaining budget; distinguish voluntary and forced ANSWER.
- [ ] First-decision BRANCH bias and BACKTRACK utilization; compare prompted, warm-started and learned policies.
- [ ] On separate training/calibration or reserved diagnostic prefixes, estimate per-action expected correctness/cost with repeated rollouts; test whether controllers choose interventions preferentially where their estimated value is positive. Report uncertainty and ties rather than claiming an exact oracle.
- [ ] Rollback recovery and harm, checkpoint depth, repetition of prior errors, alternative-path diversity, branch agreement and selector oracle-vs-selected accuracy.
- [ ] Training signal analysis: mixed groups, advantage variance, entropy, KL, reward components, calibration curves and failure examples.
- [ ] If needed, inspect natural-error detection by Jev and test its flag as a difficulty signal as a separate exploratory variant; do not silently restore VERIFY to the main interface.

## 7. Phase V — Accuracy–compute trade-off

- [ ] Predeclare a common set of low/medium/high inference budgets on calibration (e.g., 0.5×, 1×, 2× the current nominal budget; enforce valid minimum finalization allowance).
- [ ] Evaluate Jev, CoT, fixed two paths, prompted Qwen and GRPO at matched budgets for each executor; at minimum sweep both executor sizes with C17 and the calibration-selected configuration, and report nominal-budget cost for all six cells.
- [ ] Report both actual realized compute and nominal cap. Include controller input/output tokens, executor prefill/decode, KV-cache reuse, selector, failed attempts and rollback regeneration; tokens across different model sizes are not equivalent compute units.
- [ ] Plot accuracy against executor-generated tokens, total processed tokens, measured accelerator-seconds and end-to-end latency. Report monetary cost separately when comparable; hosted Jev hardware is unknown, so do not invent its FLOPs or GPU time.
- [ ] Separate training cost (GPU-hours, rollout tokens) from inference cost. Show Pareto frontiers and paired accuracy/cost deltas. Do not call a lower-accuracy method superior solely because it uses fewer executor tokens.

## 8. Phase VI — Locked final evaluation

### Freeze checklist

- [ ] Save exact code commit, model revisions, quantization, prompts, action definitions, data hashes, budgets, reward coefficients, adapters, calibration selection rule, seeds, selector and metrics.
- [ ] Audit all training/memory/pilot/calibration contamination; verify held-out sets are still untouched.
- [ ] Freeze all five held-out split files (IDs, source revisions, answer checkers, overlap audit) before any held-out result is viewed.
- [ ] Freeze all six GRPO cells and their baseline configs before any held-out results are examined.

### Final runs

Evaluate on the expanded held-out set (§2.2, ~2,200 questions): `math_heldout` (1,000), `game24_heldout` (100), `compmath_heldout` (~150), `countdown_heldout` (~300–500) and `olympiad_heldout` (~500), using identical question IDs and evaluation seeds across methods. This is roughly 3.7× the compute of the original 600-question set (OlympiadBench problems are long), so re-estimate final-eval GPU time from measured dev throughput before launching.

| Family | Required configurations |
|---|---|
| Experience-guided | Jev no memory, question memory, state memory, random memory (8B) |
| Static baselines | CoT, CONTINUE-only, fixed two paths for 8B/14B |
| Jev | Full v2 for 8B/14B; no-BRANCH/no-BACKTRACK for core action claims |
| Prompted Qwen | All six executor/controller combinations |
| Multi-turn GRPO | All six executor/controller combinations |
| LinUCB | Both executor sizes |
| Single-intervention GRPO | Predeclared B6 coverage from Phase III |
| Ablations | Core A1–A7 where applicable for representative and selected configurations |

Run fresh Jev anchors in each relevant evaluation session to detect drift. Do not modify configurations in response to held-out outcomes. If a post-freeze bug invalidates a run, document the bug and correction, rerun all affected arms and label the evaluation accordingly. Seen benchmark results and GPQA-dev may appear as secondary tables, not independent final confirmation.

### Statistical reporting

- Accuracy per dataset, macro domain mean and pooled accuracy (clearly distinguished), sample size, seeds and mean/SD across independent runs. For the held-out set, report each of the five splits, a five-split macro mean, and the original `math_heldout` + `game24_heldout` macro mean so the earlier definition stays reportable; label the three new splits as transfer/OOD.
- Paired bootstrap 95% CIs for accuracy differences and cost differences, resampling problem IDs jointly across methods; account for repeated seeds/training replicas rather than treating them as independent questions. For single paired binary runs, McNemar test and fixed/broken counts are useful. Predeclare primary contrasts and adjust multiple-comparison claims (e.g., Holm); label other comparisons exploratory.
- Primary contrasts: state memory vs no memory at 8B; Jev vs static baselines at each executor size; GRPO vs matched prompted policy in each cell; multi-turn vs single-intervention at fixed controller size across executor sizes; GRPO vs Jev at matched compute. Report effect sizes and uncertainty even when not significant.
- For scale interactions, report differences of paired improvements rather than comparing whether individual p-values cross a significance threshold. Do not interpret overlapping confidence intervals as proof of equivalence.

## 9. Results tables to prepare

### Table 1 — Experience-guided reasoning

| Method | MATH acc. | GPQA-dev acc. | Game24 acc. | Mean executor tokens | Total cost | Paired delta vs no memory |
|---|---|---|---|---|---|---|
| CoT | — | — | — | — | — | — |
| Fixed 2 paths | — | — | — | — | — | — |
| Jev no memory | — | — | — | — | — | — |
| Question memory | — | — | — | — | — | — |
| State memory | — | — | — | — | — | — |
| Random memory | — | — | — | — | — | — |

Use a separate held-out table without GPQA-dev.

### Table 2 — Jev scaling

| Executor | CoT acc. | Fixed 2 acc. | Jev acc. | Jev no BRANCH | Jev no BACKTRACK | Jev total cost |
|---|---|---|---|---|---|---|
| 8B | — | — | — | — | — | — |
| 14B | — | — | — | — | — | — |

### Table 3 — Full GRPO scaling results (repeat per domain and macro mean)

| Executor | Controller | Prompted acc. | GRPO acc. | Paired delta [95% CI] | GRPO tokens | Total latency | BRANCH / BACKTRACK rate |
|---|---|---|---|---|---|---|---|
| 8B | 0.6B | — | — | — | — | — | — |
| 8B | 1.7B | — | — | — | — | — | — |
| 8B | 4B | — | — | — | — | — | — |
| 14B | 0.6B | — | — | — | — | — | — |
| 14B | 1.7B | — | — | — | — | — | — |
| 14B | 4B | — | — | — | — | — | — |

Additional tables: intervention audit by executor/action; B6 vs M; A1–A7; training cost and stability. Figures: accuracy–cost frontier, 2×3 heatmaps of accuracy and improvement over prompted, action distribution by decision index, training curves, and recovery/harm with uncertainty.

## 10. Implementation and compute management

Existing entry points: `scripts/rl/{make_rl_splits,audit_interventions,paired_trials,train_grpo,train_linucb,compare_rl}.py`, `run_dev_suite.sh`; configs under `configs/methods/rl/` and `configs/rl_train.yaml`. Existing tests: `tests/test_rl_{env,grpo,configs}.py`.

- [ ] Extend config overrides to explicitly set executor model, controller model, seed and output directory. Verify tokenizer/action-digit mappings and checkpoint logits for every controller size; test masks and exact KL/ratio initialization.
- [ ] Use unique run IDs such as `rl_e14_c06_recipe_v2_trainseed01`; never overwrite pilot artifacts. Persist results outside ephemeral instance storage and maintain a run manifest.
- [ ] Benchmark one small run per executor size for GPU memory, rollout throughput and controller overhead. Frozen executor serving and controller training may require separate devices, especially 14B plus 4B. Quantization, context length and concurrency determine actual memory; measure rather than assume fit.
- [ ] Batch rollouts, use prefix caching where compatible, and parallelize independent cells without changing evaluation semantics. Track failed/restarted jobs and cost.
- [ ] The historical 8B×1.7B run took 2h15m with G=4 and one pass; this is not a reliable runtime estimate for G=8 or larger executors. Estimate total GPU-hours from measured rollout throughput and training overhead after pilots. Six main cells × two training seeds = 12 multi-turn runs before ablations; B6, warm starts and tuning add substantial work.

### Priority if the deadline becomes binding

1. Complete Phase I and Jev scaling, including the counterfactual audit.
2. Stabilize one shared GRPO recipe and complete the six requested main cells, with all six prompted controls.
3. Complete LinUCB at all executor sizes, single-intervention comparison at fixed C17 across sizes, core action masks, and clean held-out evaluation.
4. Add additional independent training seeds, extended B6 coverage, no-cost and checkpoint retraining, and budget sweeps. Prioritize these over optional transfer, extra memory variants, or extensive hyperparameter sweeps.

This priority order is a contingency, not permission to silently omit a requested cell or claim a complete experiment suite when an arm is missing. Record every deferred experiment and reduce the corresponding paper claim.

## 11. Paper completion criteria

- [ ] Original memory hypothesis evaluated against relevant and random controls; negative findings retained.
- [ ] Jev compared using both executor sizes with matched static baselines.
- [ ] Full six-cell GRPO factorial completed with matched prompted baselines.
- [ ] Evidence for or against selective branching/backtracking, including whether executor capability or controller learning is the limiting factor.
- [ ] Multi-turn vs single-intervention comparison and relevant ablations.
- [ ] Locked held-out evaluation, uncertainty, end-to-end cost accounting, reproducible configs and code.
- [ ] Related-work comparison against MetaCtrl, Meta-Reasoner, ACTS, Tree of Thoughts and learned search/backtracking work. Verify current literature before asserting novelty; the source plan identifies these overlaps but does not establish priority.

**Potential paper framing:** *Learning When to Intervene: Scaling Adaptive Reasoning Controllers Across Language Model Capacities*. Treat any claim of improved performance, reliable rollback, or beneficial model scaling as a hypothesis until results support it. A rigorous negative result is acceptable for the class project, but actual workshop competitiveness depends on the strength and distinctiveness of the evidence.
