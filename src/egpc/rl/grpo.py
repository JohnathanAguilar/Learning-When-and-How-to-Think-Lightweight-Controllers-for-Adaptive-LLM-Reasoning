"""Multi-turn GRPO objective over controller decisions (revised direction §4). Pure torch, no model code.

Fixed, documented choices (change only with a note in notes/week_checkpoints.md):
- Advantage: A_i = (R_i - mean_g R) / (max(std_g R, std_floor) + eps), population std over the G episodes of one
  question. Groups with std == 0 carry no ranking signal and are DROPPED (counted as zero-advantage groups).
  std_floor = 0 (default) is the doc's formula. Pilot finding (2026-11-27): most groups are all-correct or
  all-wrong, so their whole std comes from the token-cost term and plain normalization inflates tiny cost gaps
  to +-1 advantages. A floor (e.g. 0.1) keeps such groups' cost signal at its true, small scale.
- Every scored decision t of episode i gets A_i (coarse episode-level credit).
- Policy log-prob of a decision = log pi(action | s) [+ log pi(checkpoint | s, action) when the checkpoint head
  chose among >= 2 candidates]. Forced decisions (one eligible action / one candidate) are never scored.
- Loss = -(1/G') sum_i (1/T_i) sum_t [ min(rho A, clip(rho, 1-eps_c, 1+eps_c) A) - beta * KL_t ],
  G' = number of episodes in kept groups, T_i = scored decisions in episode i, rho = exp(new - old).
- KL_t = exact KL(pi_theta || pi_ref) of the masked categorical(s) at that decision (action head plus checkpoint
  head when scored); pi_ref = the initial policy (LoRA adapter disabled). The action sets are tiny, so the
  exact KL is cheap and has no estimator variance.
- Optional entropy bonus (`entropy_coef` alpha, default 0 = the loss above): + alpha * H_t inside the sum, so the
  same per-episode weights apply. H_t = unnormalized entropy of the masked action head only, at the rollout
  temperature, for scored decisions (never forced ones) of kept groups.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """log pi over the last dim with ineligible entries at -inf (exactly zero probability)."""
    z = (logits.float() / temperature).masked_fill(~mask, float("-inf"))
    return torch.log_softmax(z, dim=-1)


def exact_kl(logp: torch.Tensor, logq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per row over the masked support."""
    # fill the -inf entries BEFORE the product: torch.where alone would still back-propagate 0 * nan
    lp, lq = logp.masked_fill(~mask, 0.0), logq.masked_fill(~mask, 0.0)
    return (lp.exp() * mask * (lp - lq)).sum(-1)


def masked_entropy(logp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Entropy (nats) per row over the eligible options."""
    lp = logp.masked_fill(~mask, 0.0)        # before the product, as in exact_kl: avoids 0 * -inf gradients
    return -(lp.exp() * mask * lp).sum(-1)


def group_advantages(rewards: list[float], eps: float = 1e-6, std_floor: float = 0.0) -> tuple[list[float], bool]:
    """-> (advantages, zero_std). Population std (ddof=0), floored at std_floor."""
    n = len(rewards)
    mean = sum(rewards) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / n)
    if std < 1e-8:
        return [0.0] * n, True
    return [(r - mean) / (max(std, std_floor) + eps) for r in rewards], False


@dataclass
class HeadSample:
    """One scored categorical choice: prompt token ids, option token ids, eligibility mask, chosen index."""
    prompt_ids: list[int]
    option_ids: list[int]
    mask: list[bool]
    choice: int
    old_logp: float


@dataclass
class DecisionSample:
    action: HeadSample
    ckpt: HeadSample | None = None
    advantage: float = 0.0
    weight: float = 0.0                  # 1 / (G' * T_i)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def old_logp(self) -> float:
        return self.action.old_logp + (self.ckpt.old_logp if self.ckpt else 0.0)


def build_samples(groups: list[list[tuple[float, list[DecisionSample]]]], eps: float = 1e-6,
                  std_floor: float = 0.0) -> tuple[list[DecisionSample], dict[str, Any]]:
    """groups[q] = [(reward_i, decisions_i) for the G episodes of question q] -> weighted samples + stats."""
    kept: list[tuple[float, list[DecisionSample]]] = []
    n_zero = 0
    for g in groups:
        adv, zero = group_advantages([r for r, _ in g], eps, std_floor)
        if zero:
            n_zero += 1
            continue
        kept += [(a, d) for a, (_, d) in zip(adv, g)]
    samples: list[DecisionSample] = []
    n_eps = len(kept)
    for a, decs in kept:
        if not decs:
            continue
        for d in decs:
            d.advantage, d.weight = a, 1.0 / (n_eps * len(decs))
            samples.append(d)
    stats = {"groups": len(groups), "zero_adv_groups": n_zero,
             "zero_adv_frac": n_zero / max(1, len(groups)), "kept_episodes": n_eps,
             "kept_episodes_without_decisions": sum(1 for _, d in kept if not d), "samples": len(samples)}
    return samples, stats


def clipped_objective(new_logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, weight: torch.Tensor,
                      kl: torch.Tensor, *, clip_eps: float, beta: float, entropy: torch.Tensor | None = None,
                      entropy_coef: float = 0.0) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted loss for a minibatch of decisions (weights already contain 1/(G' T_i))."""
    ratio = torch.exp(new_logp - old_logp)
    s1 = ratio * adv
    s2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv
    per = torch.minimum(s1, s2) - beta * kl
    if entropy is not None and entropy_coef:
        per = per + entropy_coef * entropy
    loss = -(weight * per).sum()
    with torch.no_grad():
        clipped = ((ratio < 1 - clip_eps) | (ratio > 1 + clip_eps)).float()
        stats = {"ratio_mean": ratio.mean().item(), "ratio_max": ratio.max().item(),
                 "clip_frac": clipped.mean().item(), "kl_mean": kl.mean().item()}
        if entropy is not None:
            stats["entropy_mean"] = entropy.mean().item()
    return loss, stats
