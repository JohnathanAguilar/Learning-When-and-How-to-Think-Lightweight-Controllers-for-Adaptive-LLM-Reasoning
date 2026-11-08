# Experience-Guided System-One Control for Adaptive LLM Reasoning

**Revised four-week research and workshop-paper plan**  
**Updated:** November 6, 2026  
**Replaces:** *Experience-Guided System One Control for Adaptive Parallel LLM Reasoning* (October 27, 2026)  
**Working time budget:** 4 weeks × **60 hours/week = 240 researcher hours** (reflecting the revised schedule discussed; adjust if availability changes)  
**Resources:** Hosted Jev/System One API (if accessible), one **frozen** Qwen-family LLM reasoner, rented GPU(s), a retrieval index, and evaluation scripts.  
**Target:** Reproducible 4–6 page workshop-paper draft, complete source code, and transparent evaluation. Positive results and acceptance are **not guaranteed**.

## 1. Research question, novelty, and scope

### 1.1 Core research question

> Can retrieval of **similar historical intermediate reasoning states and observed action outcomes** help a **frozen, non-generative System-One controller (Jev)** choose when to **continue, verify, backtrack, branch, or answer**—improving final-answer accuracy per unit of total inference cost over no-memory, question-only retrieval, fixed-control, and contextual-bandit baselines?

**Key change from the old plan:** The old `DECOMPOSE`, `DERIVE`, `CALCULATE`, `VERIFY`, `CONCLUDE` vocabulary is **removed**. It was a reasonable engineering taxonomy but not a directly established five-action metareasoning policy. The revised vocabulary comprises *high-level intervention strategies* motivated by tested prior work (see §2.2). The frozen reasoner is free to carry out decomposition, derivations, and calculations naturally; Jev controls **whether and how to intervene**, not the type of every mathematical step.

**Claim to test:** *State-aware experience retrieval* provides better decisions than comparable controllers **without such memory**. Do **not** claim that adaptive control, backtracking, verification, branching, or retrieving previous reasoning experiences are new by themselves.

**Retained from old plan:** Jev without required fine-tuning; a frozen executor; a structured state–action–outcome memory; question- versus state-aware retrieval ablations; selective **at-most-two-path** parallel reasoning; matched-budget accuracy/cost experiments.

### 1.2 Proposed contributions (hypotheses, not claims of success)

1. A **local reasoning-state experience bank** containing *successful and unsuccessful* actions, the exact pre-action reasoning prefix, and observed outcome/cost signals. A small subset contains **paired alternative-action rollouts** from the **same prefix**.
2. An **experience-conditioned, inference-time Jev controller** selecting from literature-grounded metareasoning interventions without updating Jev's weights.
3. A controlled assessment of **what historical experience contributes**, disentangling question-level retrieval from **intermediate-state retrieval** and using the **same action space and frozen executor** across controller baselines.
4. A bounded study of **when a second reasoning path is worth its cost**, not unrestricted search or unlimited multi-agent debate.

### 1.3 Explicit novelty threats

- **Meta-Reasoner** already uses a **contextual multi-armed bandit** for inference-time strategy selection, including continuing, backtracking, restarting, alternative approaches, and dynamically generated targeted verification [R1]. **Not novel:** an adaptive high-level strategy selector.
- **MetaCtrl** already trains an external controller to continue, fast-think, skip-think, or stop a frozen reasoner [R2]. **Not novel:** a lightweight external controller or early stopping.
- **ACTS** already learns budget-aware stepwise steering of a frozen reasoner and publishes synthetic controller trajectories [R3]. **Not novel:** using partial CoT and a remaining budget to select steering actions.
- **Tree of Thoughts** and adaptive parallel search already explore multiple reasoning paths and backtrack [R4, R5]. **Not novel:** branching itself.
- **ReasoningBank** retrieves prior successful and failed experiences for later agent reasoning [R6]. **Not novel:** retrieval-augmented reasoning memory generally.

**Specific differentiator to test:** retrieved **local state–action–outcome evidence** used by a **frozen typed-decision Jev policy** to select between **multiple high-level interventions**, with paired outcome evidence and controlled accuracy–cost comparisons. This is a **plausible incremental workshop hypothesis**, not a verified first-of-its-kind contribution.

## 2. System design

### 2.1 Inference architecture

```mermaid
flowchart TD
    Q[Problem + partial CoT + remaining budget] --> R[Retrieve prior training-state experiences]
    R --> J[Jev: select one high-level action]
    J --> C{Action}
    C -->|CONTINUE| E[Frozen LLM: continue existing reasoning]
    C -->|VERIFY| V[Frozen LLM: check a specific step]
    C -->|BACKTRACK| K[Return to checkpoint; revise continuation]
    C -->|BRANCH| F[Generate one alternative continuation]
    C -->|ANSWER| A[Produce concise final answer]
    E --> U[Update current trace, cost, and step log]
    V --> U
    K --> U
    F --> M[Shared candidate selection / verification]
    M --> U
    U --> B{Budget exhausted or valid final answer?}
    B -->|No| Q
    B -->|Yes| A
```

**Execution contract:** Jev emits **only a typed action choice**. The frozen LLM emits the reasoning text or final answer. Memory retrieval is read-only during evaluation. All action transitions are logged. Jev is **not** assumed to generate CoT or to return well-calibrated expected rewards.

### 2.2 Evidence-grounded action vocabulary

| Jev action | Exact meaning in this implementation | Direct precedent and evidence boundary | Implementation constraint |
| --- | --- | --- | --- |
| `CONTINUE` | Allow the existing LLM reasoning path to proceed one bounded segment with **no strategic redirection**. | Meta-Reasoner's **continue** strategy; MetaCtrl's **Continue** action [R1, R2]. | Avoid injecting a special operation prompt when possible. |
| `VERIFY` | Ask the LLM (or fixed verifier) to **check one identifiable earlier step or intermediate result**; record pass/fail/uncertain; then resume. | Meta-Reasoner **targeted verification** appears as a dynamically generated strategy in its Table 1 [R1]; process-verification work supports step checking [R7]. | Specify which step is checked; do not silently rewrite the trace. |
| `BACKTRACK` | Return to a saved checkpoint before a suspected mistake and produce a corrected continuation. | Meta-Reasoner **backtrack to the error point**; Tree of Thoughts explores backtracking [R1, R4]. | Requires a rollback checkpoint; a heuristic or verifier chooses the target step. |
| `BRANCH` | Keep the original path and create **one** alternative continuation from the **same prefix**; execute up to two paths, potentially concurrently. | Tree of Thoughts and dynamic parallel search support alternative-path exploration [R4, R5]. Meta-Reasoner's *try another approach* is related but **not the same as parallel execution** [R1]. | Maximum two paths and one fork/problem; same answer selector across methods. |
| `ANSWER` | End deliberation and ask the executor for the final normalized answer. | MetaCtrl's **Stop Think** supports controlled conclusion [R2]; ACTS includes **conclude** [R3]. | Don't terminate mid-token. Use one bounded finalization call and log failures. |

**Important:** These papers demonstrate that the **individual control behaviors are viable**, not that this exact *combined five-action set* has been proven optimal. This project **defines and tests** that combined interface; it does **not** attribute it wholesale to any one paper.

**Why the old actions were retired:** `DECOMPOSE`, `DERIVE`, and `CALCULATE` describe *content production*, while `CONTINUE`, `VERIFY`, `BACKTRACK`, `BRANCH`, and `ANSWER` describe *meta-level allocation/correction*. `DECOMPOSE` can still occur internally under `CONTINUE`, and arithmetic still happens inside the reasoner; they are no longer compulsory Jev choices.

### 2.3 Feasible staged implementation

**Stage A (required end-to-end):** Implement `CONTINUE`, `VERIFY`, `BRANCH`, and `ANSWER` with fixed, auditable prompts; run all four actions through exactly the same controller interface and budget accounting.

**Stage B (required for claiming the full five-action study; otherwise report as stretch):** Add `BACKTRACK` with checkpoint-based rollback and regeneration. Start with a conservative policy: when verification flags step *i*, roll back to the last validated step before *i*; if no error location is available, choose a fixed recent checkpoint and record that the target was heuristic rather than known. A genuine targeted-backtracking result requires an ablation against this simple heuristic.

**Do not introduce** more actions (e.g., restart, simplify, skip-think) unless you replace one before the Week 2 freeze. Those strategies are documented in [R1, R2], but would expand implementation and muddy attribution.

### 2.4 Stop/eligibility and fairness constraints

- At most **two active paths total**, one explicit `BRANCH` per problem, and a cap of **6–8 controller interventions** per path to start (tune on validation only).
- `BACKTRACK` is unavailable until at least one saved checkpoint exists. `VERIFY` requires an identifiable target step; otherwise fall back to `CONTINUE` under a **predeclared** deterministic rule and log the ineligible selection. `BRANCH` is disabled after the fork budget is used.
- Never compare methods with incompatible available actions: **use action masks shared across matching baselines**, identical executor model, decoding settings, step budgets, and final-answer selector.
- Force `ANSWER` if the hard token/call budget is exhausted; count this as **budget-forced**, not a voluntary Jev decision.
- `VERIFY` may cost as much as another LLM generation. Include its **input/output tokens, calls, latency, and failures**.
- If the two branch answers differ, use a **preselected shared judge/verifier rule** for every two-path method; two paths alone cannot majority-vote. Log ties and judge mistakes.

### 2.5 Jev call contract and day-one feasibility

Official TypeSafe documentation describes a `state` and named **typed questions**, including `choice` and `noul` [R12]. For this project, prefer a **single `choice`** over the currently eligible actions; do not use two independent decisions for `operation` and `should_fork`, because `BRANCH` is now itself an action.

Illustrative (adapt exact schema to confirmed SDK/API version):

```json
{
  "model": "jev-latest",
  "state": {
    "problem": "...",
    "recent_trace": "...",
    "current_checkpoint_ids": [0, 1, 2],
    "remaining_budget_tokens": 900,
    "retrieved_experiences": ["..."]
  },
  "questions": {
    "next_action": {
      "type": "choice",
      "instructions": "Choose the next action maximizing likely correctness under the remaining compute budget.",
      "criteria": {
        "CONTINUE": "Continue the current reasoning without redirection",
        "VERIFY": "Check a specific uncertain earlier step",
        "BACKTRACK": "Return to a saved checkpoint and revise",
        "BRANCH": "Create one alternative continuation from this state",
        "ANSWER": "Conclude the reasoning and give the final answer"
      }
    }
  }
}
```

**Required feasibility test:** Confirm hosted Jev access, whether the **actual official API** accepts the proposed structure, latency and rate limits, version pinning, API costs, and response/score calibration behavior. The request above is illustrative, **not a verified runnable payload for your account**. If Jev is inaccessible, retain the comparison design but **do not claim Jev results**.

## 3. Historical reasoning memory and data

### 3.1 What “previous traces” means here

- **Within-problem history:** The current problem's partial CoT and previously chosen interventions; used to define the state being evaluated.
- **Cross-problem historical memory:** Similar **training-only** problems, partial reasoning states, actions taken from those states, and observed downstream results; retrieved during test-time reasoning.

The paper's claim concerns the **second** source of experience, conditioned on the **first**. Do not simply retrieve full worked solutions and leak answers to held-out questions.

### 3.2 Memory schema

Keep a versioned immutable JSONL record for **each transition**. Example (synthetic schema only):

```json
{
  "problem_id": "gsm8k_train_017",
  "state_id": "gsm8k_train_017_step_3",
  "problem_text": "...",
  "prefix_steps": ["...", "...", "..."],
  "state_summary": "An intermediate calculation may be inconsistent",
  "previous_actions": ["CONTINUE", "CONTINUE"],
  "action_taken": "VERIFY",
  "action_target_step": 2,
  "action_output": "The multiplication in step 2 was incorrect",
  "downstream_final_answer_correct": true,
  "total_tokens_from_state": 812,
  "action_outcome_source": "observed_single_rollout",
  "counterfactual_trials": [
    {"action": "CONTINUE", "correct": false, "tokens": 506},
    {"action": "VERIFY", "correct": true, "tokens": 812}
  ],
  "split": "train",
  "executor_model_version": "pinned_model_id",
  "embedding_id": "gsm8k_train_017_step_3"
}
```

**Do not equate** a successful final solution with an **optimal local action**. Single rollouts provide noisy feedback; paired rollouts from the same saved prefix offer stronger *comparative* evidence, but still do not establish oracle-optimal choices. Record unsuccessful and wasted actions too; a success-only memory induces selection bias.

### 3.3 Dataset sourcing and what each dataset does *not* give you

| Source | Practical use | Limitation |
| --- | --- | --- |
| [GSM8K](https://github.com/openai/grade-school-math) [R11] | Primary problem/answer corpus; generate **matched-executor** training trajectories and clean held-out evaluation. | Does **not** label the best metareasoning action at each partial state. |
| [ACTS controller-SFT data](https://huggingface.co/datasets/yuuxia/controller-sft-data) [R3, R8] | Reference examples of **state-conditioned steering** and budgeting; a model/data format benchmark. | Its **plan/execute/check/conclude** labels are **not** your five action labels and do not directly supervise `BACKTRACK`/`BRANCH`. Do not convert them silently. |
| [MLR structured trajectories](https://huggingface.co/datasets/sxiong/MLR_structured_trajectory) [R9] | Optional source of labeled step roles and step segmentation. | Cognitive modes are **descriptive**, not counterfactual optimal-control targets. Check overlap with evaluation benchmarks. |
| [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench) [R10] | Error-localization/proxy evaluation for `VERIFY` and `BACKTRACK`. | It labels incorrect steps, **not** the best next intervention. Some splits share benchmark families; deduplicate before any training use. |
| [PRM800K](https://huggingface.co/datasets/trl-lib/prm800k) [R7] | Optional step-quality supervision for independent verification. | Step-quality labels do **not** imply a five-way action preference. |

**Core dataset strategy:** Generate **500–1,000 training-only matched-executor traces** on GSM8K, keeping both successful and unsuccessful attempts. For an affordable **100–200 training prefixes**, execute at least `CONTINUE` vs `BRANCH` and, when eligible, `VERIFY` or `BACKTRACK`. A small paired-outcome set is more defensible than thousands of unverified imputed action labels. Existing public traces speed up development, but the **primary memory should match the executor and control implementation used in evaluation**.

**Difficulty caution:** GSM8K may be near ceiling for a strong modern reasoner. Pilot answer accuracy first. If baseline performance is ≥90–95%, make [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) or a harder disjoint sample your primary benchmark **before experimental freeze**, not after examining test results. MATH-500 supports fewer examples and more complex grading; budget accordingly.

### 3.4 Retrieval conditions

Make **three** comparable Jev conditions using the same frozen API, prompt structure, action set, and budgets:

1. **No memory:** State summary + current trace + remaining budget only.
2. **Question retrieval:** Top-*k* historical examples using original problem similarity, with their **action/outcome** fields.
3. **State retrieval (proposed):** Top-*k* using current question, unresolved subproblem, recent trace, prior strategy decisions, and budget status, again showing **action/outcome** evidence.

Use *k = 3* initially. Include an optional **shuffled-memory** control to detect whether improvements arise from merely adding examples/longer prompts. Keep memory items within the same **maximum retrieved-token budget** across methods. Cache neighbors for repeatable baselines. Never write official test traces or results into the memory bank during final evaluation.

## 4. Experiments and baselines

### 4.1 Primary hypotheses

| Hypothesis | Question | Required test |
| --- | --- | --- |
| H1 (primary) | Does local-state experience retrieval improve strategy selection? | Jev + **state** memory vs Jev + **no** memory, using same action interface. |
| H2 (primary) | Does the *state-aware* representation matter beyond retrieving similar questions? | Jev + state memory vs Jev + **question** memory, matched retrieval tokens. |
| H3 | Does optional `BRANCH` improve accuracy–cost tradeoffs relative to fixed parallel paths? | Jev selective branch vs **always-two** vs **never-branch** controls. |
| H4 | Can experience-conditioned Jev outperform a conventional selector under the same actions? | Jev + state memory vs **contextual bandit** or LLM router, identical masks/budgets. |
| H5 (stretch) | Does adding targeted `BACKTRACK` create value beyond `VERIFY`? | With vs without `BACKTRACK`; compare heuristic and verified rollback targets. |

### 4.2 Baseline matrix

| ID | Controller | Historical memory | Actions / policy | Main purpose |
| --- | --- | --- | --- | --- |
| B0 | None | None | Uninterrupted single-path CoT | Reference accuracy/cost. |
| B1 | None | None | Fixed two-path CoT + same branch selector | Parallel compute baseline. |
| B2 | Jev | None | Same eligible five actions | Effect of Jev alone. |
| B3 | Jev | Question-level | Same eligible five actions | Conventional memory baseline. |
| **M** | **Jev** | **Local state–action–outcome** | **Same eligible five actions** | **Proposed method.** |
| A1 | Jev | Local state | `BRANCH` masked | Isolate added parallel computation. |
| A2 | Heuristic or contextual bandit | Identical state features/memory access as declared | Same eligible actions | Separate decision-model benefit from memory benefit. |
| A3 (optional) | LLM strategy router | Identical state features/memory access | Same eligible actions | Compare end-to-end overhead against an LLM controller. |

**Fairness caveat:** Standard CoT cannot be a clean isolated comparison for policy quality because it lacks interventions. The key comparisons are **B2 vs B3 vs M**, and **M vs A2/A3** under matched decisions and budgets. A full reproduction of Meta-Reasoner or MetaCtrl is optional; **a lightweight contextual bandit inspired by Meta-Reasoner is not a claim of reproducing that whole system**.

### 4.3 Evaluation setup and labels

- **Primary benchmark:** GSM8K train split for memory/validation; official test split untouched until final. Use ~**300–500 official test problems** for a realistic pilot if budget permits; publish sample IDs and seed. If results near ceiling, follow the pre-registered harder-benchmark rule in §3.3.
- **Development:** Separate ~**100–150** examples from the training set for prompt/threshold tuning; exclude them from the memory pool. Verify no duplicated/same-problem records cross boundaries.
- **Interventions:** Pause the reasoner at a reproducible boundary (e.g. sentence/paragraph completion or a bounded step chunk). Serialize the actual prefix and decoded tokens; **do not assume native Qwen thinking tokens are cleanly segmented**. Avoid resetting hidden state unexpectedly; document how the resumed prompt/context is reconstructed.
- **Outcome labels:** Exact-match or benchmark-specific graded final answer; paired action comparison only where both rollouts share the same prefix and settings.
- **Multiple seeds:** For the main system, rerun a representative subset under additional decoding seeds; never select the best-performing seed after inspecting the held-out set.
- **Statistical comparisons:** Report paired bootstrap confidence intervals for accuracy and per-example cost differences; give both full operating points and matched compute budgets. Avoid overstating small non-significant improvements.

### 4.4 Metrics and ablations

**Primary:** final-answer accuracy, **total inference cost** (Jev calls + LLM prompts/completions + verification + retrieval/embedding/hosting), generated and input tokens, and end-to-end wall-clock latency. Parallel branches can reduce **latency** without reducing **total model work**; report both.

**Secondary:** Jev action distribution, action eligibility/fallback rate, branch frequency, branch-answer agreement, branch usefulness conditioned on state, verifier false positives/negatives, backtrack target quality, retrieved-neighbor relevance, failure modes, and controller overhead.

**Minimum ablations:** (i) zero vs question vs state memory, (ii) no-branch vs adaptive vs fixed branch, (iii) unchanged five actions and budgets for alternate controller, (iv) relevant vs shuffled memory if feasible, (v) with/without `BACKTRACK` if implemented.

**Success criterion:** An interpretable improvement in **accuracy–cost frontier** for state retrieval compared with Jev no-memory and question retrieval, not only a higher raw accuracy attained by spending more tokens. A carefully measured **negative result** about when memory hurts is acceptable if the experimental design is sound.

## 5. Four-week execution plan (60 researcher hours/week)

### Week 1 — Literature-justified actions, executor, and baselines (60 h)

| Task | Hours |
| --- | ---: |
| Read Meta-Reasoner Table 1/method, MetaCtrl action section, ACTS and ToT; freeze exact action definitions and intervention prompts | 10 |
| Verify Jev access/API/versions/costs, Qwen serving stack and GPU setup | 8 |
| Implement segmented frozen-reasoner continuations, checkpoints, state serialization, token/cost logging | 15 |
| Implement `CONTINUE`, `VERIFY`, `BRANCH`, `ANSWER`; prototype `BACKTRACK` checkpoints | 12 |
| Implement baseline single CoT, fixed two-branch CoT, shared answer selector | 10 |
| Run 30–50 examples, check intervention fidelity and source of failures | 5 |
| **Total** | **60** |

**Deliverable:** Working executor and initial action controller interface; complete cost logs; pinned prompt/model/version manifest. **Go/no-go:** Jev structured action selection functions and the executor can resume the same prefix after an intervention. If `BACKTRACK` fails, keep it masked rather than pretending it is supported.

### Week 2 — Experience memory and controller integration (60 h)

| Task | Hours |
| --- | ---: |
| Generate/verify 500–1,000 training-only traces; store both successes and failures | 16 |
| Produce 100–200 paired training-only action trials (prioritize `CONTINUE` vs `BRANCH`, then `VERIFY`) | 14 |
| Build immutable state–action–outcome JSONL schema and leakage/deduplication tests | 8 |
| Implement question-level and state-level embedding retrieval with top-*k* snippets | 9 |
| Wire Jev + no/question/state memory; implement eligibility masks and forced-answer behavior | 9 |
| Inspect 30–50 memory neighbors, intervention outputs and paired labels for consistency | 4 |
| **Total** | **60** |

**Deliverable:** Complete zero-memory and two retrieval-enabled Jev variants. **Go/no-go:** All variants use the same action vocabulary and the memory contains **outcomes** rather than just successful trace labels. Freeze feature scope at the end of Week 2.

### Week 3 — Validation, matched-controller baseline, and final evaluation (60 h)

| Task | Hours |
| --- | ---: |
| Validate controller prompts/thresholds and decide whether GSM8K is too easy | 10 |
| Implement contextual-bandit or simple heuristic strategy baseline under identical masks/budgets | 10 |
| Finalize `BACKTRACK` **only if functional**, otherwise declare four-action primary result | 7 |
| Freeze code, sample IDs, seeds, action masks, verifier and model configs | 5 |
| Run 300–500 held-out examples across the minimum baseline matrix (scoped to actual cost) | 20 |
| Audit run completeness, leakage, cost accounting, and wrong-answer cases | 8 |
| **Total** | **60** |

**Deliverable:** Frozen primary result table and logs. **Go/no-go:** No more post-test prompt tuning or action-set changes. If paired statistical evidence is weak, report the uncertainty explicitly rather than adding unplanned experiments.

### Week 4 — Ablations, analysis, and workshop paper (60 h)

| Task | Hours |
| --- | ---: |
| Run essential ablations: relevant vs shuffled retrieval; no-branch; budget matching | 14 |
| Bootstrap intervals, analyze action/branch decisions, create cost–accuracy and latency plots | 11 |
| Analyze failure cases, verifier mistakes, mistaken fork decisions and backtrack overhead | 8 |
| Draft introduction, related work, method and experimental protocol | 13 |
| Write results, limitations, contributions and conclusion | 10 |
| Reproduce tables, clean README/configs and workshop formatting | 4 |
| **Total** | **60** |

**Deliverable:** Reproducible paper draft and evaluation package with (1) core retrieval ablation, (2) compute comparison, (3) at least one matched controller baseline, and (4) honest negative or positive findings.

**Schedule total: 240 hours.** The **prior five-week/200-hour schedule is superseded** by this revision. Cut any optional work before compromising baseline fairness or result validation.

## 6. Cloud compute and engineering notes

1. Use **one frozen Qwen-family reasoning executor** throughout. Record exact revision, tokenizer, thinking configuration, sampling, maximum context, quantization, and whether the executor is an instruct or reasoning checkpoint.
2. Run through vLLM or another batching-friendly backend where supported. Log whether branches are truly concurrent and distinguish accelerator seconds from wall-clock time.
3. Cache immutable retrieval outputs and baseline-independent prompts; never cache or reuse different actions' outcomes as though they were generated under the current policy.
4. Limit Jev context to a **compact recent prefix + summary + top-k memories**. Include retrieval and Jev input-token costs; longer memory prompts can overwhelm savings.
5. Use fixed, shared verification/answer-selection logic for adaptive and fixed two-branch systems. Count all verifier calls.
6. Do not use unverified Jev probability scores as **expected accuracy** or infer counterfactual action value directly from its `choice` output. Use **observed validation rollouts** for threshold calibration.
7. You **do not need to fine-tune Jev** for the core study. If performance is weak, the first fallback is better state serialization and cleaner memory; a trained classifier/action-value head is an **entirely separate experiment**, outside the four-week commitment.

## 7. Risks, contingencies, and priority order

| Risk | Severity | Mitigation |
| --- | --- | --- |
| Jev unavailable / undocumented behavior | Critical | Verify official API on Day 1; no silent substitution, no unsupported Jev claim. |
| Full five-action interface not feasible | High | Report four-action primary and `BACKTRACK` stretch; clear action-mask comparison. |
| `VERIFY` or `BACKTRACK` depends on noisy self-critique | High | Independent check, explicit rollback target, log confidence and detected error quality. |
| Branching adds cost without accuracy benefit | High | Compare never/always/adaptive under matched total work; discuss null results. |
| Retrieved states contain answers or duplicated test problems | Critical | Training-only memory, ID/hash deduplication, immutable split manifest and leakage test. |
| No action-specific labels | High | Make own paired outcome rollouts on a small training subset; don't equate next observed action with optimal action. |
| Weak baseline or GSM8K saturation | High | Pilot before freeze, decide MATH-500 before test inspection; implement matched bandit control. |
| Different methods have unequal action sets/prompts | Critical | Shared eligible-action masks, prompts/executor and verifier across controlled variants. |
| Jev latency/cost eclipses compute saved | High | End-to-end accounting, include hosted controller and retrieval. |
| Four-week deadline | High | Feature freeze at Week 2; spend Week 3 on evaluation and Week 4 on evidence + writing. |

**Cut order if behind:** (1) second benchmark, (2) trained action head, (3) full paper reproductions of other methods, (4) advanced rollback-target search, (5) extra retrieval-k tuning, (6) optional LLM router. **Do not cut:** B2/B3/M comparison, single-path baseline, cost accounting, model/config provenance, or split isolation.

## 8. Paper outline and recommended reading order

**Provisional title:** *Experience-Guided Metareasoning: Retrieval-Augmented System-One Control of LLM Inference*

1. **Introduction:** Inference-time strategies already exist; choosing the right one from the *current* trajectory remains expensive/error-prone. State-conditioned historical evidence may help.
2. **Related work:** Meta-Reasoner/MetaCtrl/ACTS for strategy selection, ToT/parallel search for branching and rollback, ReasoningBank for memory. Explicitly distinguish retrieval of **local pre-action states**.
3. **Method:** Five interventions, action eligibility, Jev typed interface, training-only experience bank, matched retrieval budget, bounded branching and shared evaluator.
4. **Experiment:** Frozen Qwen, split hygiene, constructed paired rollout subset, controller/memory ablations, accuracy and total costs.
5. **Results:** Accuracy–cost frontier, whether local-state retrieval helps, when memory triggers helpful/unhelpful interventions, negative cases and action-specific tradeoffs.
6. **Limitations:** Hosted black-box Jev, no claim of causal optimality, noisy experience labels, verifier fallibility, possible domain/benchmark saturation, limited scale, constraints of two-path search.
7. **Conclusion:** What experience-guided memory contributes beyond adaptive control already available.

**Read in this order:** (1) **Meta-Reasoner [R1]**—Table 1, §3.3 fixed/dynamic arms; (2) **MetaCtrl [R2]**—§3.2 and appendix prompts; (3) **ACTS [R3]**—controller state and released data; (4) **ToT [R4]**—branching/backtracking; (5) **ReasoningBank [R6]**—memory; (6) **ProcessBench/PRM800K [R10, R7]**—error localization and verification limitations.

## 9. References and implementation resources

**[R1]** Yuan Sui et al. *Meta-Reasoner: Dynamic Guidance for Optimized Inference-time Reasoning in Large Language Models.* Findings of ACL 2026. [Paper and abstract](https://aclanthology.org/2026.findings-acl.649/) · [HTML paper](https://arxiv.org/html/2502.19918). Table 1's top three are **standard strategies** (restart, backtrack, continue); its other entries (including targeted verification) are **examples from dynamic strategy generation**, not all fixed baseline arms.

**[R2]** Zhibin Wen et al. *MetaCtrl: Your Large Language Models Can Reason Better and More Concisely with a Metacognitive Controller.* arXiv, September 2026. [Paper](https://arxiv.org/abs/2609.37304) · [HTML §3.2](https://arxiv.org/html/2609.37304v1). Exact reported four actions: **Continue, Fast Think, Skip Think, Stop Think**. Your `ANSWER` is an adaptation of **Stop Think**, **not** a verbatim named action in their system.

**[R3]** Yu Xia et al. *Agentic Chain-of-Thought Steering for Efficient and Controllable LLM Reasoning.* Findings of EMNLP 2026. [Paper](https://aclanthology.org/2026.findings-emnlp.735/) · [Code](https://github.com/Andree-9/ACTS). Frozen-reasoner adaptive stepwise steering; synthetic steering data with **plan/execute/check/conclude** labels is available [R8].

**[R4]** Shunyu Yao et al. *Tree of Thoughts: Deliberate Problem Solving with Large Language Models.* NeurIPS 2023. [Paper](https://arxiv.org/abs/2305.10601). Branch exploration, intermediate evaluation, backtracking; not specifically a two-GPU parallel two-path policy.

**[R5]** Yifu Ding et al. *Dynamic Parallel Tree Search for Efficient LLM Reasoning.* ACL 2025. [Paper](https://aclanthology.org/2025.acl-long.550/). Parallel exploration and dynamic pruning. See also [Chain-in-Tree](https://aclanthology.org/2026.findings-acl.214/) and [EAGer](https://proceedings.mlr.press/v306/scalena26a.html) for nearby branching/efficiency baselines.

**[R6]** Siru Ouyang et al. *ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory.* ICLR 2026. [Paper](https://arxiv.org/abs/2509.25140) · [Code](https://github.com/google-research/reasoning-bank). Retrieved prior successes **and failures** for agent experience; closest memory-related prior art.

**[R7]** Hunter Lightman et al. *Let's Verify Step by Step.* ICLR 2024. [Paper](https://arxiv.org/abs/2305.20050) · [PRM800K data mirror](https://huggingface.co/datasets/trl-lib/prm800k). Step correctness is not an optimal strategy label.

**[R8]** ACTS synthetic controller trajectories. [Hugging Face dataset](https://huggingface.co/datasets/yuuxia/controller-sft-data). Inspect licensing and split overlap before reuse; cannot map directly to all five actions.

**[R9]** MLR structured reasoning trajectories. [Hugging Face dataset](https://huggingface.co/datasets/sxiong/MLR_structured_trajectory). Optional cognitive-role annotations; not action-value supervision.

**[R10]** Qwen. *ProcessBench.* [Hugging Face dataset](https://huggingface.co/datasets/Qwen/ProcessBench) · [Paper](https://arxiv.org/abs/2412.06559). First-error location labels; may help rollback analysis, not a five-action oracle.

**[R11]** Karl Cobbe et al. *Training Verifiers to Solve Math Word Problems.* 2021. [GSM8K source](https://github.com/openai/grade-school-math) · [Paper](https://arxiv.org/abs/2110.14168). Benchmark and split reference.

**[R12]** TypeSafe AI. [Official System One API reference](https://docs.typesafe.ai/api/system-one). Use this to verify `state`, typed `choice` questions and live model responses. Confirm actual version/access and avoid relying on unofficial API replicas.

**Additional close work to mention in the related-work paragraph:** [DOTS](https://arxiv.org/abs/2410.03864), [SELF-DISCOVER](https://papers.nips.cc/paper_files/paper/2024/hash/e41efb03e20ca3c231940a3c6917ef6f-Abstract-Conference.html), [Chameleon](https://arxiv.org/abs/2304.09842), [Self-Consistency](https://arxiv.org/abs/2203.11171), and [Planned Test-Time Scaling with Coordinated Reasoning Paths](https://arxiv.org/abs/2609.27374). These inform framing but **do not** by themselves validate the combined five-way intervention policy.

---

## 10. First-day checklist

- [ ] Read **Meta-Reasoner Table 1**; do not mislabel dynamic verification as one of its original fixed arms.
- [ ] Confirm Jev API access, exact `choice` schema, model version, token accounting, and latency.
- [ ] Pin Qwen executor/version/decoding and establish deterministic step boundaries.
- [ ] Implement and test the shared action API and eligibility masks; start with four actions, then add checkpointed `BACKTRACK`.
- [ ] Get two concurrent continuations from a **shared saved prefix**, with common answer selection.
- [ ] Produce 30–50 full trace logs and manually audit action compliance.
- [ ] Confirm train/validation/test split isolation and immutable retrieval memory.
- [ ] Pilot Jev no-memory vs question-memory vs state-memory without claiming success until tested.
