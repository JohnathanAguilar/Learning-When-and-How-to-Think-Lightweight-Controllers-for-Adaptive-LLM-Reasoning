# Reinforcement-Learned Metacognitive Control for Adaptive LLM Reasoning

**Revised research direction — November 27, 2026**  
**Working title:** Learning to Explore and Recover: Reinforcement-Learned Metacognitive Control for Efficient LLM Reasoning

## 1. Motivation and change in direction

The original project investigated whether retrieval of historical reasoning traces could improve a frozen Jev controller's selection of inference-time interventions. Preliminary development results instead suggest that adaptive control without historical memory is more promising.

| Method | MATH (300) | GPQA-dev | Game24-dev | Domain mean | Mean tokens/problem |
|---|---:|---:|---:|---:|---:|
| B0b: Prompted CoT | 80.0%* | 38.0% | 58.0% | 58.7% | 1,358 |
| B1: Fixed two paths | 86.7%* | 46.0% | 70.0% | 67.6% | 2,760 |
| B2 v1 | 82.3% | 46.0% | 68.0% | 65.4% | 1,463 |
| **B2 v2: Jev without memory** | **83.7%** | **50.0%** | **76.0%** | **69.9%** | **1,475** |
| B3: Question memory | 82.7% | 40.0% | 70.0% | 64.2% | 1,524 |
| M: State memory | 80.3% | 43.0% | 62.0% | 61.8% | 1,472 |
| Random memory | 81.0% | 47.0% | 71.0% | 66.3% | 1,486 |

Domain means are unweighted averages of reported accuracies. The starred MATH baseline results require confirmation that the evaluation examples and protocol match the newer runs. B1 has the highest reported MATH accuracy; B2 v2 has the highest domain mean, GPQA-dev and Game24-dev accuracy. B2 v2 uses approximately 46.6% fewer reported tokens than B1. These are preliminary development results, not statistically established improvements or evidence that branching and backtracking individually caused the gains. Token accounting must also be verified before claiming end-to-end compute savings.

**New direction:** Replace the frozen proprietary Jev controller with a lightweight open-weight model trained using Group Relative Policy Optimization (GRPO). Preserve the frozen reasoning executor and existing intervention infrastructure. Historical retrieval will no longer be a primary component; retain its results as a motivating negative ablation.

## 2. Research question and hypothesis

Can a lightweight external controller trained through multi-turn reinforcement learning learn when and where to branch, verify, and backtrack more effectively than a contextual multi-armed bandit or a frozen prompted controller, under comparable inference budgets?

The central hypothesis is that reasoning interventions have sequential dependencies. Verification may reveal an error that enables later backtracking; rollback can restore a useful prefix before branching; a branch may increase immediate cost but avoid an expensive future restart. Optimizing whole episodes may capture these dependencies better than selecting actions based on local progress alone.

A contextual bandit can incorporate history and downstream reward, so sequential RL is not inherently superior. The advantage must be demonstrated experimentally.

## 3. Proposed architecture

Use the current frozen Qwen reasoning executor and replace Jev with a small open-weight controller. Start with Qwen3-1.7B with thinking disabled and LoRA; Qwen3-0.6B is an efficiency alternative. The controller makes structured decisions rather than generating its own extended reasoning trace.

```mermaid
flowchart TD
    S[Question, current trace, checkpoints, remaining budget] --> P[Trainable lightweight controller]
    P --> A[Masked intervention and checkpoint selection]
    A --> E[Frozen reasoning executor]
    E --> D{Terminal or budget exhausted?}
    D -->|No| S
    D -->|Yes| R[Final correctness and total cost reward]
    R -. GRPO update .-> P
```

### Controller state

- Original question and current reasoning prefix.
- Numbered checkpoints and available paths.
- Previous interventions and verification outcomes.
- Remaining computation budget and action eligibility masks.

### Action space

| Action | Execution |
|---|---|
| CONTINUE | Generate the next bounded reasoning segment without strategic redirection. |
| VERIFY | Check an identifiable intermediate step; record valid, invalid, or uncertain. |
| BACKTRACK | Restore a checkpoint before a suspected error and generate a revised continuation. |
| BRANCH | Preserve the current path and generate an alternative continuation from a selected checkpoint. |
| ANSWER | Finalize the answer and terminate the episode. |

Initially retain the existing action implementations to isolate the effect of controller training. Subsequently introduce checkpoint selection as a controlled extension. A compact categorical action head or constrained single-token action output avoids unnecessary controller generation. For checkpoint-aware interventions, use a second masked categorical choice conditional on the selected action. The policy log probability must include both choices when both are made.

Example decision:

```json
{"action": "BACKTRACK", "checkpoint": 3}
```

### Checkpoint-aware exploration and recovery

The proposed extension jointly learns the intervention and its location. When the prefix appears valid but the approach is uncertain, branch from the useful prefix. When an earlier error is suspected, restore a checkpoint before that error and revise or explore an alternative. Unlike ordinary self-correction prompts, rollback removes the invalid suffix from the executor's active context. Preserve discarded paths in logs, not as automatically reused reasoning context.

Limit the initial implementation to two active paths, one explicit fork per problem, and a bounded number of interventions. Use a shared answer selector when branches disagree, and charge all branch generation and verification costs.

## 4. Reinforcement learning formulation

Model the reasoning process as a sequential decision environment. The controller policy receives state `s_t`, selects intervention `a_t`, and the frozen executor produces the next state. An episode ends with a final answer or a forced budget stop.

For each training question, sample G independent controller/executor episodes from the same starting state. The episodes can contain different action sequences, checkpoint choices, and executor outputs.

### Reward

Start with a terminal outcome reward:

$$
R_i = \mathbf{1}[\hat y_i=y] - \lambda C_i/B
$$

Here `C_i` is the episode's measured computation cost, `B` is a fixed reference budget, and `lambda` controls the accuracy-efficiency tradeoff. Start with generated executor tokens as a transparent training proxy and include controller, verification, branch, and selector overhead in evaluation. Prefer a consistent cost definition across training and evaluation when feasible.

Use a hard budget and tune the cost coefficient on validation data. Test a correctness-gated efficiency bonus if the initial reward encourages premature incorrect answers. No ground-truth answers or correctness labels are exposed to the controller during inference.

### Multi-turn GRPO

Compute a group-relative advantage from the complete episode rewards:

$$
A_i=\frac{R_i-\operatorname{mean}(R)}{\operatorname{std}(R)+\epsilon}.
$$

For every controller decision in episode i, retain the old policy log probability and recompute the new policy log probability during optimization. A possible multi-turn adaptation of the clipped GRPO objective is:

$$
L=-\frac{1}{G}\sum_{i=1}^{G}\frac{1}{T_i}\sum_{t=1}^{T_i}
\left[\min(\rho_{it}A_i,\operatorname{clip}(\rho_{it},1-\epsilon_c,1+\epsilon_c)A_i)-\beta D_{KL}(\pi_\theta\Vert\pi_{ref})\right],
$$

where `rho_it` is the new-to-old controller action probability ratio and `T_i` is the number of controller decisions. The exact aggregation, clipping and KL implementation should be fixed and documented before final experiments; decision-level normalization above is a proposed starting point.

Only controller-generated actions contribute to the policy loss. Executor outputs and environment observations must be masked. The executor remains frozen throughout training. The episode-level advantage gives coarse credit to the entire intervention sequence; it does not identify which individual action caused success. Monitor reward variance, zero-advantage groups, premature stopping, and intervention collapse.

### Example rollouts

| Intervention sequence | Correct | Tokens | Reward (lambda=0.2, B=2000) |
|---|---:|---:|---:|
| Continue → Continue → Answer | 0 | 900 | -0.09 |
| Continue → Branch → Answer | 1 | 1,700 | 0.83 |
| Backtrack → Continue → Answer | 1 | 1,100 | 0.89 |
| Continue → Verify → Answer | 1 | 1,300 | 0.87 |

Illustrative only; backtracking assumes an eligible saved checkpoint. The controller should learn to favor successful, efficient episodes, not simply maximize intervention frequency.

### Single-intervention versus multi-turn training

Single-intervention GRPO samples alternative actions from the same intermediate state and uses a fixed downstream continuation policy. This is a useful implementation pilot and controlled baseline. Multi-turn GRPO samples the entire sequence under the learned policy and is the primary proposed method. Comparing both is necessary to test the benefit of sequential optimization rather than merely neural controller capacity.

## 5. Relationship to prior work and proposed contribution

**Meta-Reasoner** is the main bandit comparison. It uses contextual bandit-based intervention selection, including continuing and backtracking. Implement a LinUCB-style controller with the same state information, action space, executor and budget as the proposed controller. Label this a matched Meta-Reasoner-inspired baseline, not a full reproduction. A faithful reproduction of the original method is optional.

**MetaCtrl** is a particularly important novelty threat because it already uses GRPO to train an external metacognitive controller for a frozen reasoner, with actions focused on regulating reasoning depth and termination. Thus, neither external controller training nor GRPO alone is a sufficient contribution.

The proposed differentiator is **joint sequential optimization of checkpoint-aware exploration and recovery under a compute budget**, including explicit parallel branches and targeted rollback. This is a hypothesis about incremental novelty, not a verified first-of-its-kind claim. Further literature review is required, particularly on learned search, backtracking, and multi-turn reasoning control.

## 6. Training plan

| Setting | Initial pilot |
|---|---|
| Controller | Qwen3-1.7B, thinking disabled |
| Adaptation | LoRA, rank 16 or 32 |
| Executor | Existing frozen Qwen model |
| Training questions | 500–1,000 disjoint questions |
| Group size | 4 initially; test 8 if feasible |
| Interventions | 6–8 maximum per path initially |
| Active paths | Maximum 2 |
| Training domains | MATH training split, generated Game24; optional GSM8K |
| Validation | Separate calibration questions and existing dev sets |
| Final test | Untouched MATH-500, GPQA Diamond, Game24 test set |

These are starting hyperparameters, not established optimal choices. Verify that any previously evaluated benchmark is not being treated as an untouched test set; use new held-out examples where necessary. Deduplicate questions and equivalent generated puzzles across splits.

Warm-start with supervised action examples if prompted controller performance is poor or action validity is low. Use paired action rollouts to construct preference or action labels when possible; do not assume Jev's decisions are optimal labels. Compare the same initialization before and after GRPO.

With 1,000 questions, four episodes each and 1,500 generated tokens per episode, one rollout pass requires approximately six million generated tokens, excluding prompt processing and controller training. The main bottleneck is likely executor rollout generation. Batch independent episodes, cache reusable prefixes where valid, and use a small pilot to measure actual throughput before scaling.

TRL's GRPO trainer is a possible starting point, but ordinary single-completion training is insufficient for this environment. Use environment-aware rollout collection and explicitly validate policy log probabilities, action masks and controller-only loss masking.

## 7. Experimental design

| ID | Method | Purpose |
|---|---|---|
| B0 | Standard CoT | Single-path reference |
| B1 | Fixed two paths | Fixed-compute search reference |
| B2 | Existing Jev v2, no memory | Current strongest adaptive baseline |
| B3 | Matched contextual bandit (LinUCB) | Meta-Reasoner-inspired comparison |
| B4 | Prompted open-weight controller | Effect of replacing Jev |
| B5 | SFT controller, if used | Effect of supervised initialization |
| B6 | Single-intervention GRPO | Local action optimization |
| M | Multi-turn GRPO controller | Proposed sequential policy |
| A1 | M without BRANCH | Branching contribution |
| A2 | M without BACKTRACK | Recovery contribution |
| A3 | M without compute penalty | Reward contribution |
| A4 | M with fixed rollback/fork checkpoint | Learned checkpoint selection contribution |

For action-mask ablations, distinguish evaluation-time masking (reliance on an intervention) from retraining under reduced action spaces (achievable performance without it). Prioritize matched bandit, prompted controller, single-intervention GRPO, and multi-turn GRPO comparisons before optional variants.

### Metrics and analysis

Report final-answer accuracy per domain, macro average, generated and input tokens, controller overhead, total inference cost and wall-clock latency. Plot accuracy-cost operating points across budgets or penalty settings. Use identical questions, executor, answer selector, action eligibility and decoding settings for matched controller comparisons. Report paired bootstrap confidence intervals and multiple seeds where feasible.

Log action frequencies, checkpoint positions, branch diversity, verification errors, rollback recovery and harm rates, budget-forced termination, and cases where an alternative correct branch was rejected by the selector. Measure oracle candidate accuracy separately from selected-answer accuracy. Test whether learned policies coordinate interventions better than local baselines, rather than only whether final accuracy rises.

## 8. Immediate implementation priorities

1. Freeze B2 v2 and audit existing intervention logs. Establish whether branching/backtracking are individually useful through paired rollout experiments.
2. Replace Jev with a prompted Qwen3-1.7B controller using the same interface. Test action validity and overhead.
3. Build the matched contextual bandit baseline and a small environment-aware rollout collector.
4. Pilot GRPO on a small disjoint training subset with four episodes per question; verify loss masking and reward behavior.
5. Expand to multi-turn optimization and compare against single-intervention GRPO under matched budgets.
6. Add learned checkpoint selection only after the basic policy is stable; evaluate it against fixed checkpoint selection.
7. Freeze configurations, evaluate on held-out problems, and report the accuracy-cost frontier and failure analysis.

The original four-week schedule is a constraint rather than a guarantee. If rollout cost or implementation complexity is prohibitive, prioritize a valid small multi-turn pilot and matched bandit comparison over a large training run or extensive ablations. No full training run or performance gain is claimed yet.

## 9. References and implementation resources

- [Meta-Reasoner: Dynamic Guidance for Optimized Inference-time Reasoning in Large Language Models](https://arxiv.org/abs/2502.19918).
- [MetaCtrl: Your Large Language Models Can Reason Better and More Concisely with a Metacognitive Controller](https://arxiv.org/abs/2609.37304).
- [Dynamic Parallel Tree Search for Efficient LLM Reasoning](https://aclanthology.org/2025.acl-long.550/).
- [DOTS: Learning dynamic reasoning strategies](https://arxiv.org/abs/2410.03864).
- [Tree of Thoughts](https://arxiv.org/abs/2305.10601).
- [ProcessBench](https://arxiv.org/abs/2412.06559).
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)](https://arxiv.org/abs/2402.03300).
- [Hugging Face TRL GRPO trainer](https://huggingface.co/docs/trl/grpo_trainer).
- [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) and [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B).

References are carried forward from the project discussion and original plan, with the GRPO foundational paper added; this document is not a fresh literature verification or systematic novelty review.

## 10. Revised research objective

Rather than retrieving previous reasoning trajectories at inference time, learn from training experience directly in the controller's parameters. The intended contribution is a lightweight, open-weight policy that learns when to preserve, verify, revise, or branch reasoning states, and whether multi-turn reinforcement learning offers a measurable advantage over contextual bandit-based control at comparable inference cost.
