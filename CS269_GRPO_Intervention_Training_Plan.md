# CS269 — Preventing CONTINUE Collapse in Multi-Turn GRPO

**Date:** December 3, 2026  
**Status:** Proposed follow-up experiments; not completed results.  
**Initial configuration:** Qwen3-8B-AWQ frozen executor + Qwen3-1.7B LoRA controller.  
**Goal:** Improve state-dependent intervention selection and the accuracy–compute frontier, rather than maximize intervention frequency.

## 1. Motivation and observed results

Phase 2 reports substantial concentration on CONTINUE after GRPO, especially for the smaller controllers. The table below uses the 8B executor; action percentages are shares of controller decisions, and accuracy is the five-split macro mean.

| Controller | CONTINUE | BRANCH | BACKTRACK | ANSWER | Accuracy | Executor tokens/question |
|---|---:|---:|---:|---:|---:|---:|
| CONTINUE-only | — | — | — | — | 53.2% | 1,841 |
| Jev | 83.7% | 3.3% | 5.5% | 7.5% | 56.8% | 2,332 |
| Prompted 1.7B | 76.5% | 12.3% | 0.2% | 11.1% | 52.0% | 1,877 |
| GRPO 0.6B | 92.7% | 4.8% | 0.0% | 2.5% | 53.3% | 2,015 |
| GRPO 1.7B | 96.0% | 2.2% | 0.0% | 1.8% | 55.4% | 2,024 |
| GRPO 4B | 76.9% | 3.2% | 6.5% | 13.4% | 53.7% | 1,497 |

Phase 1 evaluation-time masking of Jev's actions gives the following exploratory contrasts against full Jev:

| Removed action | 8B executor | 14B executor |
|---|---:|---:|
| BRANCH | −3.0 percentage points (p=0.0034) | −4.4 points (p=0.0001) |
| BACKTRACK | +0.2 points (p=0.8537) | −1.1 points (p=0.2945) |

These are unadjusted exploratory p-values, not results of retraining the masked policies. BRANCH has the stronger empirical justification for further work. BACKTRACK utility remains uncertain. Greedy action frequencies suggest policy concentration, but cannot by themselves establish that training-time action probabilities collapsed or that the change is suboptimal. The reports use one training and evaluation seed per relevant cell.

## 2. Preserve the current reference implementation

Keep the original adapters, logs and held-out results immutable. Create a separate experimental recipe and run IDs. Use the same executor, action definitions, controller view, decoding, action masks, answer selector, budgets and split IDs unless a named ablation explicitly changes one of them.

Current reference:

- Actions: CONTINUE, BRANCH, BACKTRACK, ANSWER; VERIFY disabled.
- BRANCH: one fork, at most two paths; BACKTRACK: regenerate the last step, at most once per path.
- Budget: 6,144 completion tokens per controlled question, 4,096 per path, eight controller decisions per path; reserve finalization allowance.
- GRPO group size G=8, rollout temperature 1.0, greedy evaluation, two optimization epochs per iteration.
- LoRA rank 16, alpha 32, dropout 0, learning rate 1e-5, gradient clip 1.0, PPO clip 0.2, exact masked KL coefficient 0.02.
- Gated reward: `R = correct * (1 - lambda * C / 2000)`, lambda=0.2; C includes all executor completion work, including discarded rollback tokens and selector.
- Advantage: `(R_i - group_mean) / max(group_std, 0.1)`; zero-spread groups are dropped; episode advantage assigned to every scored decision, averaged per episode.
- Training: 800 MATH + 300 Game24 questions, 16 questions per iteration, 69 iterations per pass. Calibration: 100 MATH + 50 Game24 questions.
- Checkpoint selection: highest calibration domain-mean accuracy under 2,000 executor tokens/question, ties favor lower cost then earlier iteration; evaluate every five iterations. Preserve this rule for directly matched comparisons, and additionally report unconstrained accuracy–cost operating points.

## 3. Stage A — Diagnose the failure mode

Before new full runs, inspect existing checkpoints and training logs. If unavailable, reproduce the anchor on training/calibration data.

- Plot sampled and greedy action rates at each checkpoint, overall and conditional on each action being eligible. Separate first decision, later decisions, domain, remaining budget and step position. Exclude forced actions from policy statistics.
- Record mean masked probability for each action, normalized entropy `H/log(K)` for K>1 eligible actions, top-two logit margin, probability of BRANCH/BACKTRACK when eligible, and question-level intervention rates.
- Log mixed-correctness groups, all-wrong groups, all-correct groups, zero-spread groups, advantage variance, KL, clipping fraction, reward and cost components. Inspect whether rare actions actually receive positive or negative advantages.
- Check digit-to-action mapping, masking, stored sampling log probabilities, temperature consistency, fallback behavior, action execution and rollback checkpoint validity.
- Review whether the 1,500-character trace tail omits evidence of earlier errors. Keep the view fixed for initial experiments; richer state is a separate ablation.

Interpretation: if sampled probabilities remain diverse but argmax is nearly always CONTINUE, this is greedy concentration rather than complete exploration collapse. If interventions are sampled often but consistently lose reward, investigate their utility and reward tradeoff before adding exploration incentives.

## 4. Stage B — Reward and exploration adjustments

### B1. Reduce the token penalty

The current reward can favor continuation even when branching improves accuracy. For example, at lambda=0.2, 80% success with 1,000 tokens has expected reward 0.72, whereas 85% success with 2,000 tokens has expected reward 0.68 (illustrative fixed costs).

Sweep lambda in {0, 0.05, 0.10, 0.20}, keeping the gated form and all other settings fixed. Lambda=0 is accuracy-only training, not a proposed final efficiency policy. Select a lower coefficient on calibration based on accuracy and cost, not action frequency alone.

Optional separate curriculum experiment: begin with lambda=0 for the first 20 iterations, increase linearly to the selected coefficient over the next 20, then hold fixed. Compare against a constant-coefficient run. These iteration values are proposed starting points.

### B2. Add masked entropy regularization

Use the existing GRPO loss plus an entropy bonus:

```text
L_new = L_GRPO - alpha * mean(H(pi_theta(. | s)))
H(pi) = -sum_{a eligible} pi(a | s) * log(pi(a | s))
```

Test alpha in {0, 0.005, 0.01, 0.02}; begin with 0.01. Compute entropy only over eligible actions and scored decisions, using the existing per-episode weighting. Keep the KL term and other hyperparameters unchanged. If normalized entropy is used in the objective rather than just logging, document it as a different recipe.

### B3. Temperature (separate ablation)

The earlier temperature=1.3 pilot was not adopted in the frozen recipe. Revisit 1.3 or 1.5 only if diagnostics indicate insufficient exploration or if lower cost changes the result. Keep greedy evaluation. Compute old and new policy log probabilities under the actual temperature-adjusted masked sampling distribution used for rollouts; do not silently use untempered probabilities in importance ratios.

Avoid permanent action-frequency bonuses or a penalty on CONTINUE merely for being common. They can reward unnecessary branching or destructive rollbacks.

## 5. Stage C — Counterfactual action supervision (main proposed improvement)

### C1. Build action-value data

Reuse existing training-only prefix collection and paired rollout infrastructure. The prior audit of 60 prefixes with four rollouts per action did not establish a clear overall intervention benefit; expand the audit rather than assume all rare actions help.

1. Collect 100–200 saved states initially from MATH and Game24 training problems. Stratify by domain, difficulty, early/late stage, remaining budget, and suspected error or stagnation. Include ordinary successful states as well as failure-prone states. Do not use held-out problems or their traces.
2. Restore the full environment snapshot, including active paths, checkpoints, remaining budgets and action eligibility. Force each eligible action once at the same state, then resume a fixed common downstream policy (e.g., CONTINUE-only until normal finalization). Use the same executor, selector and budget semantics.
3. Generate 4–8 independent rollouts per action initially; expand ambiguous or consequential states if compute allows. Share seed schedules across action comparisons where feasible. With four eligible actions, 100–200 states and 4–8 replicates, this is up to 1,600–6,400 continuations; actual count depends on masks. Pilot throughput before expanding.
4. Save correctness, additional executor cost, action outputs, final answer, path agreement, selector outcomes, rollback validity and seeds. Estimate expected utility from repeated outcomes, not one successful trace.

```text
Q_hat(s,a) = mean_j [correct_j * (1 - lambda * C_j / 2000)]
Delta(s,a) = Q_hat(s,a) - Q_hat(s,CONTINUE)
```

Use the same episode-cost convention as GRPO, including cost already incurred before the prefix; it is fixed across actions at a state. Also retain remaining cost separately for analysis. Estimates are conditional on the chosen downstream policy and are not oracle-optimal values. Four to eight replicates are noisy: downweight uncertain preferences, increase replicates where necessary, and report uncertainty clustered by problem.

Example record:

```json
{"problem_id":"train_001", "state_id":"train_001_step_3", "executor":"qwen3-8b-awq", "eligible_actions":["CONTINUE","BRANCH","BACKTRACK","ANSWER"], "prefix_steps":["..."], "remaining_budget":3200, "prior_cost":800, "trials":{"CONTINUE":[{"seed":1,"correct":false,"total_tokens":1500}],"BRANCH":[{"seed":1,"correct":true,"total_tokens":2400}]}, "split":"train", "downstream_policy":"continue_only"}
```

The record is illustrative and incomplete; real records must contain trials for every eligible action and all replicates, plus the restorable state and configuration metadata.

### C2. Supervised warm start

Train the existing masked action-logit controller with reliable preference labels or soft utility targets. No text generation or executor fine-tuning is needed.

```text
p_target(a|s) = softmax(Q_hat(s,a) / T_target) over eligible actions
L_SFT = -sum_a p_target(a|s) * log(pi_theta(a|s))
```

Alternatively use cross-entropy on the highest-utility action only for sufficiently clear preferences. Choose target temperature, confidence filtering and sampling weights on training/calibration data. Balance or modestly oversample reliable minority-action examples, retain CONTINUE and ANSWER examples, and monitor calibration on naturally distributed states. Do not fabricate BACKTRACK-positive labels if the action is not useful.

Save the warm-start-only adapter. Then run multi-turn GRPO from it using the selected reward and exploration settings. Explicitly document whether the KL reference is the original prompted policy or the warm-start policy; use the original reference for the primary comparison to isolate initialization where feasible, and test a warm-start reference separately if needed.

### C3. Optional action-specific credit assignment

If warm-starting improves action selection but subsequent GRPO removes diversity, investigate local counterfactual advantages:

```text
A_local(s,a) = Q_hat(s,a) - sum_b pi_old(b|s) * Q_hat(s,b)
```

Estimate values from matched suffix rollouts or a separately validated action-value model. As a first practical experiment, use a confidence-weighted auxiliary preference loss alongside ordinary on-policy GRPO. A direct per-decision advantage replacement or blend is a separate algorithmic experiment and changes the training objective. Keep forced counterfactual actions out of ordinary on-policy GRPO ratios unless a valid off-policy correction is implemented. Report extra rollout and training compute.

## 6. Stage D — Improve BACKTRACK only if warranted

Current rollback removes the most recent step and resamples; it may be ineffective when the first error is earlier. A targeted rollback variant was already tried and not adopted, so do not present this as an untested idea.

First measure recovery versus harm with matched prefixes, repeated rollouts, and CONTINUE comparison. Inspect how often regeneration repeats the same mistake. If useful rollback states exist but the one-step operation cannot reach them, separately test an improved error-localization heuristic or checkpoint head (A–H recent checkpoints as proposed in the full plan). Compare one-step, heuristic-targeted, and learned-targeted variants with matched cost accounting. Keep VERIFY disabled unless its reintroduction is a named ablation; prior verification experiments did not improve accuracy. Do not change the frozen action config silently: version a new interface and rerun relevant controls.

## 7. Core experimental matrix

Run the anchor executor/controller pair first. Short pilots through iteration 15 may screen settings, using a predeclared average of iterations 10 and 15 and equal rollout exposure; complete the selected comparisons through the original full schedule. Record iteration 0 and final checkpoint as well as best checkpoint.

| ID | Initialization | Reward | Entropy | Purpose |
|---|---|---|---|---|
| E0 | Prompted | lambda=0.20 | 0 | Existing reference / reproduce |
| E1 | Prompted | selected lower lambda | 0 | Isolate reward cost |
| E2 | Prompted | E1 | selected alpha | Isolate entropy on E1 |
| W0 | Counterfactual SFT | — | — | Warm-start-only baseline |
| E3 | Counterfactual SFT | E1 | 0 | Isolate warm start vs E1 |
| E4 | Counterfactual SFT | E1 | E2 | Combined approach; compare E2/E3 |
| E5 (optional) | Counterfactual SFT | E1 | E2 | Add local preference/credit objective |

Run the lambda and entropy sweeps as preliminary subvariants of E1/E2, not full factorial sweeps. Temperature, curriculum and targeted rollback are separate optional experiments. Use a second independent training seed for the anchor and the selected improved method; if feasible, repeat important ablations. Once a recipe is frozen, test transfer to the 14B executor with a separately trained 1.7B controller, then other controller sizes only if useful. Use executor-specific counterfactual evidence for the 14B warm start.

## 8. Evaluation and adoption criteria

Primary outcomes: calibration macro accuracy and executor completion tokens/question; also report total processed tokens, controller overhead, accelerator time and training compute where measurable. Compare at common nominal budgets and comparable realized cost. Existing fixed-two-path and CONTINUE-only references have different nominal caps, so do not claim their original operating points are budget-matched.

Secondary outcomes:

- Per-domain accuracy, question-level branch/backtrack rate and action share conditional on eligibility.
- Entropy, probability mass and action margin by iteration and decision index; forced versus voluntary ANSWER.
- Mixed-correctness and zero-spread groups, reward/advantage variance, KL and clip fraction.
- Matched-state recovery/harm, estimated intervention utility, policy regret against the best estimated eligible action (with uncertainty), and intervention probability on positive- versus nonpositive-utility states.
- Branch diversity, selector oracle gap, rollback depth and repeated error rate.
- Truncation, invalid actions, runtime errors and total training cost.

Suggested pilot selection rule (freeze before runs): prefer a variant that improves calibration accuracy by at least 2 percentage points at no greater executor-token cost, or stays within 2 points while reducing cost by at least 10%. Also retain candidate nondominated operating points for a budget sweep. These are practical screening thresholds, not statistical significance tests. Require diagnostic evidence that interventions are better targeted before claiming improved metareasoning; greater diversity alone is insufficient. Use paired bootstrap intervals and independent training seeds for final claims.

The Phase 1/2 held-out sets have already been inspected and motivated this redesign. Use training/calibration for tuning and reserve a new disjoint confirmation set if feasible. If no new set can be obtained, explicitly label reuse of the five prior held-out splits as exploratory follow-up, not independent confirmation. Freeze configurations and contrasts before evaluating any new confirmation set.

## 9. Implementation checklist

- [ ] Audit existing probability/entropy logs and reproduce E0 if needed.
- [ ] Add reward coefficient overrides and gated reward tests.
- [ ] Add entropy coefficient and masked entropy logging; verify alpha=0 reproduces existing loss.
- [ ] Verify sampling temperature and stored log probabilities match.
- [ ] Run lambda pilots; select coefficient using frozen calibration rule.
- [ ] Run entropy pilots; record E1 and E2 full-run comparisons.
- [ ] Extend `scripts/rl/audit_interventions.py` / `paired_trials.py` for repeated saved-state rollouts.
- [ ] Build training-only counterfactual dataset with masks, costs and uncertainty.
- [ ] Implement masked action SFT; save W0 and evaluate it.
- [ ] Add warm-start adapter loading to `scripts/rl/train_grpo.py`; run E3/E4.
- [ ] Compare key configurations across independent seeds and matched inference budgets.
- [ ] If necessary, test improved rollback or local credit assignment separately.
- [ ] Freeze final recipe, obtain new confirmation data if possible, and update report with positive and negative findings.

Suggested code locations from the existing plan: `src/egpc/rl/reward.py`, `grpo.py`, `trainer.py`, `policy.py`, `prompt.py`; `configs/rl_train_phase3.yaml`; existing RL scripts and tests. Exact function names and config keys have not been inspected; verify against the repository before editing. Store new configs under distinct filenames and never overwrite Phase 1/2 artifacts.

## 10. Research framing and priorities

**Research question:** Can counterfactual intervention supervision and improved exploration prevent excessive continuation and improve adaptive reasoning under sparse trajectory-level rewards?

Priority order: (1) diagnose probabilities and reward, (2) lower cost penalty, (3) add entropy, (4) counterfactual warm start, (5) confirm with matched comparisons and seeds, (6) optional local credit assignment or rollback redesign. If compute is limited, prioritize the anchor and a clean W0/E1/E3 comparison over scaling the entire model grid.

The desired outcome is a controller that continues when continuation is appropriate, branches when alternative paths have positive expected value, backtracks when recoverable errors justify the cost, and answers when further reasoning offers little value. None of the proposed changes is guaranteed to improve performance; the existing reports support the motivation, not the effectiveness or novelty of these interventions.

## Project sources

- `report_1.md`, sections 1, 3b, 4: static and Jev comparisons, action-mask ablations and action distributions.
- `report_2.md`, sections 1–4: learned-controller accuracy, costs, action distributions and seed limitations.
- `project_methods_breakdown.pdf`, sections 3 and 7 (pp. 2–3, 7–10): frozen action interface, training implementation, pilot history and checkpoint selection.
- `CS269_full_experiment_plan.md`, sections 4.2, 5.2–5.3 and 6: counterfactual audit, deferred warm start, reward sweep and mechanism analysis.

This plan consolidates the prior discussion and project documents. Suggested hyperparameters, pilot thresholds, target construction and execution ordering are proposed design decisions, not measured optima. External literature claims are intentionally omitted; verify related work before making novelty claims.
