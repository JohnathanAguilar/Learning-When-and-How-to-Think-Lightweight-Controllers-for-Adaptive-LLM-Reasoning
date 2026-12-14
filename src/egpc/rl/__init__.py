"""Trainable lightweight controller (revised_grpo_adaptive_reasoning_direction.md).

prompt    -> controller prompt text + option labels (pure, no torch)
policy    -> LearnedController (Qwen3 + LoRA) with masked categorical action/checkpoint heads
reward    -> terminal episode reward R = 1[correct] - lambda * C / B
rollout   -> G controller/executor episodes per question
grpo      -> group-relative advantages and the clipped multi-turn objective
trainer   -> rollout -> update loop (multi-turn M, single-intervention B6)
bandit    -> matched LinUCB baseline (Meta-Reasoner-inspired)
"""
