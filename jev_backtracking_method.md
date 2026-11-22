# Backtracking Method for Experience-Guided Adaptive LLM Reasoning

## Overview

The proposed `BACKTRACK` intervention uses **checkpoint-based rollback with targeted regeneration**. The Jev System-One controller decides **when to backtrack**, while a separate mechanism determines **where to backtrack**. A frozen Qwen-family reasoning model then regenerates the continuation from the selected checkpoint.

This design does not require fine-tuning Qwen or modifying its internal architecture. Backtracking is implemented by reconstructing the prompt using the preserved reasoning prefix.

## 1. Backtracking Workflow

1. **Generate and save checkpoints.** Qwen generates reasoning in bounded segments. After each segment, save the complete reasoning prefix, step index, and token count.
2. **Select `BACKTRACK`.** At a decision boundary, Jev observes the current reasoning state, available actions, remaining budget, and (for retrieval-enabled conditions) relevant historical experiences. It may choose `BACKTRACK`.
3. **Locate the rollback point.** Reuse an error location recorded by a preceding `VERIFY` action, if one exists. Otherwise, use a Qwen-based verifier to estimate the earliest incorrect reasoning step. If no reliable error location is found, apply a predeclared fallback such as rolling back one checkpoint, or report that targeted backtracking was unavailable.
4. **Restore the checkpoint.** Keep all reasoning before the selected error and remove the later steps from the *active* reasoning path. Retain the discarded suffix in the experiment logs.
5. **Regenerate the continuation.** Prompt the same frozen Qwen executor to continue from the preserved prefix, using a fixed correction instruction or an alternative decoding seed.
6. **Log and evaluate.** Record the chosen checkpoint, verifier result, original and regenerated reasoning, correctness, token use, latency, and total intervention cost.

### Example

Original reasoning:

```text
S1 -> S2 -> S3 -> S4 -> S5
          ^
     First error
```

If `S3` is identified as the first incorrect step, preserve `S1` and `S2` and regenerate from there:

```text
S1 -> S2 -> S3' -> S4' -> S5'
```

The original `S3`–`S5` are discarded from the active trace, but preserved for analysis and cost accounting.

## 2. Two Backtracking Variants

### A. One-Checkpoint Rollback (Baseline)

- Roll back to the checkpoint immediately preceding the latest reasoning segment.
- Regenerate that segment and the subsequent continuation.
- Does not require a separate error-location call.
- **Advantages:** simple to implement; relatively low overhead.
- **Limitation:** may not correct errors made several steps earlier.

### B. Targeted Rollback (Proposed Extension)

- Ask a verifier to locate the **earliest likely incorrect step** in the existing reasoning.
- Restore the checkpoint just before that step.
- Regenerate from the retained prefix.
- **Advantages:** may preserve more correct reasoning while replacing an erroneous suffix.
- **Limitations:** error localization is imperfect and adds inference cost.

An example verifier instruction:

> Given the original question and the numbered reasoning steps, identify the earliest mathematically incorrect step. Return its step index, or `NONE` if no error can be identified.

The verifier's output is an *estimate*, not a guaranteed correct diagnosis.

## 3. Distinguishing `VERIFY` from `BACKTRACK`

| Intervention | Purpose | Changes active reasoning? |
| --- | --- | --- |
| `VERIFY` | Check a specified reasoning step and record the result. | No |
| `BACKTRACK` | Restore an earlier checkpoint and regenerate a replacement continuation. | Yes |

When `BACKTRACK` follows a `VERIFY` action, the system may reuse the previously identified error location. Otherwise, targeted backtracking may call the verifier internally; that verification call must be charged to `BACKTRACK`.

## 4. Implementation Sketch

```python
def backtrack(problem, steps, locate_error, generate, build_prompt):
    """Illustrative pseudocode; indexes are zero-based."""
    error_idx = locate_error(problem, steps)

    if error_idx is None:
        # Predeclared fallback: replace only the most recent segment.
        rollback_idx = max(len(steps) - 1, 0)
        mode = "one_checkpoint_fallback"
    else:
        rollback_idx = error_idx
        mode = "targeted"

    preserved_steps = steps[:rollback_idx]
    discarded_steps = steps[rollback_idx:]

    prompt = build_prompt(
        problem=problem,
        reasoning_prefix=preserved_steps,
        instruction=(
            "Continue from this checkpoint. Check the next step carefully "
            "and avoid repeating the previous mistake."
        ),
    )
    regenerated_steps = generate(prompt)

    return {
        "active_steps": preserved_steps + regenerated_steps,
        "discarded_steps": discarded_steps,
        "rollback_idx": rollback_idx,
        "mode": mode,
    }
```

The real implementation should also preserve exact generated text/token offsets, the original prompt and decoding configuration, model version, eligibility masks, and inference-cost logs. Reasoning steps may not align perfectly with sentences, so checkpoint boundaries should be defined consistently.

## 5. Evaluation Plan

Compare the following configurations:

| Experiment | What it tests |
| --- | --- |
| One-checkpoint rollback | Simple correction baseline |
| Verifier-targeted rollback | Whether error localization improves recovery |
| Controller without `BACKTRACK` | Whether backtracking adds value over other actions |
| Jev without memory vs. Jev with experience retrieval | Whether historical experiences help the controller decide **when** to backtrack |

### Metrics

- Final-answer accuracy and recovery rate after a backtracking attempt.
- Total **input and output tokens**, including the original discarded work, verifier calls, and regenerated continuation.
- End-to-end latency and controller/verifier overhead.
- Rollback depth and error-location correctness (when reference error annotations are available).
- Rate of unnecessary or unsuccessful backtracking attempts.

### Fairness and Constraints

- Use the same frozen Qwen executor, decoding configuration, intervention prompts, and answer evaluator across comparable systems.
- Limit backtracking attempts per problem (initially **one or two**) to keep costs bounded.
- Log fallback cases separately from successful targeted localization.
- Do **not** use benchmark gold answers to choose a rollback checkpoint during held-out evaluation.
- Preserve all discarded work in the cost accounting, even when it is removed from the active prompt.

## 6. Recommended Development Sequence

1. Implement **one-checkpoint rollback** and verify that generation can resume from a saved prefix.
2. Add a Qwen-based **first-error locator** and a clear `NONE`/fallback policy.
3. Integrate backtracking into Jev's eligible action set, sharing the same interface across no-memory and retrieval-based conditions.
4. Test whether targeted rollback improves correction quality *after accounting for verification and regeneration costs*.
5. Compare Jev's backtracking decisions with and without historical state–action–outcome retrieval.

## Research Framing

The project's novelty does not depend on inventing a new backtracking algorithm. The main hypothesis is that **experience-guided Jev can select backtracking when its expected benefit justifies the additional inference cost**, relative to continuing, verifying, branching, or answering. The rollback mechanism should be reliable, transparent, and consistent across experimental conditions so that improvements can be attributed to the controller and retrieval strategy rather than implementation differences.
