import asyncio
import math

import pytest
import torch

from egpc.actions import ALL_ACTIONS, Action
from egpc.budget import Budget
from egpc.executor.llm_client import render_header
from egpc.rl.grpo import (DecisionSample, HeadSample, build_samples, clipped_objective, exact_kl,
                          group_advantages, masked_entropy, masked_log_softmax)
from egpc.rl.policy import AsyncBatchScorer, LearnedPolicy
from egpc.rl.reward import reward, reward_for
from egpc.rl.trainer import update
from egpc.state import ReasoningState, Step
from tests.rl_fakes import TinyController


def run(c):
    return asyncio.run(c)


def state(n=3):
    st = ReasoningState(problem_id="p", question="What is 2+3?", header=render_header("Q"))
    for i in range(n):
        st.path(0).steps.append(Step(idx=i, text=f"line {i}\n\n", completion_tokens=50))
    return st


# ------------------------------------------------------------------ reward / advantages

def test_reward_matches_doc_examples():
    assert reward(False, 900, lam=0.2, ref_budget=2000) == pytest.approx(-0.09)
    assert reward(True, 1700, lam=0.2, ref_budget=2000) == pytest.approx(0.83)
    assert reward(True, 1100, lam=0.2, ref_budget=2000) == pytest.approx(0.89)
    assert reward(False, 900, lam=0.2, ref_budget=2000, kind="gated") == 0.0
    assert reward_for({"error": "x"}, {"lam": 0.2, "ref_budget": 2000}) == pytest.approx(-0.2)


def test_group_advantages_zero_std_and_normalization():
    adv, zero = group_advantages([0.5, 0.5, 0.5, 0.5])
    assert zero and adv == [0, 0, 0, 0]
    adv, zero = group_advantages([1.0, 0.0, 1.0, 0.0])
    assert not zero and adv == pytest.approx([1, -1, 1, -1], abs=1e-5)


def _dec(choice=0, logp=-1.0):
    return DecisionSample(HeadSample([65, 66], [49, 50, 51, 52, 53], [True] * 5, choice, logp))


def test_build_samples_drops_zero_groups_and_weights_by_episode_length():
    g1 = [(1.0, [_dec(), _dec()]), (0.0, [_dec()])]                 # kept
    g2 = [(0.3, [_dec()]), (0.3, [_dec()])]                         # zero std -> dropped
    samples, st = build_samples([g1, g2])
    assert st["zero_adv_groups"] == 1 and st["kept_episodes"] == 2 and len(samples) == 3
    assert [s.weight for s in samples] == pytest.approx([0.25, 0.25, 0.5])   # 1/(G' T_i), G'=2
    assert sum(s.weight for s in samples) == pytest.approx(1.0)


# ------------------------------------------------------------------ masks / objective

def test_masked_softmax_zero_on_ineligible_and_kl():
    logits = torch.tensor([[2.0, 5.0, 0.0, 1.0, 3.0]])
    mask = torch.tensor([[True, False, True, False, True]])
    lp = masked_log_softmax(logits, mask)
    assert lp.exp()[0, 1] == 0 and lp.exp()[0, 3] == 0 and lp.exp().sum() == pytest.approx(1.0)
    assert exact_kl(lp, lp, mask).item() == pytest.approx(0.0)
    lq = masked_log_softmax(torch.zeros(1, 5), mask)
    assert exact_kl(lp, lq, mask).item() > 0 and not torch.isnan(exact_kl(lp, lq, mask)).any()


def test_clipping_limits_positive_and_negative_advantages():
    old = torch.zeros(2)
    new = torch.log(torch.tensor([2.0, 0.5]))
    adv = torch.tensor([1.0, -1.0])
    loss, st = clipped_objective(new, old, adv, torch.ones(2), torch.zeros(2), clip_eps=0.2, beta=0.0)
    # A>0, rho=2 -> clipped at 1.2 ; A<0, rho=0.5 -> min(-0.5, -0.8) = -0.8
    assert loss.item() == pytest.approx(-(1.2 - 0.8))
    assert st["clip_frac"] == 1.0


# ------------------------------------------------------------------ policy + update with the tiny controller

def test_learned_policy_only_eligible_records_and_skips_forced():
    c = TinyController()
    rec = []

    async def go():
        sc = AsyncBatchScorer(c, window_s=0.0)
        pol = LearnedPolicy(sc, mode="sample", seed=1, recorder=rec)
        st, b = state(), Budget()
        out = []
        for _ in range(20):
            out.append(await pol(st, 0, b, [Action.CONTINUE, Action.ANSWER]))
        forced = await pol(st, 0, b, [Action.ANSWER])
        return out, forced, st

    out, forced, st = run(go())
    assert set(out) <= {Action.CONTINUE, Action.ANSWER} and forced is Action.ANSWER
    assert len(rec) == 20                                    # forced decision not recorded
    for s in rec:
        assert s.action.mask == [a in (Action.CONTINUE, Action.ANSWER) for a in ALL_ACTIONS]
        assert ALL_ACTIONS[s.action.choice] in (Action.CONTINUE, Action.ANSWER)
    called = [e for e in st.controller_log if e.get("called")]
    assert len(called) == 20 and all(e["controller"] == "learned" for e in called)
    assert st.totals()["controller_calls"] == 20 and st.totals()["jev_calls"] == 0


def test_checkpoint_head_logprob_summed_and_candidates_clamped():
    c = TinyController()
    rec = []

    async def go():
        sc = AsyncBatchScorer(c, window_s=0.0)
        pol = LearnedPolicy(sc, mode="greedy", checkpoint_head=True, recorder=rec)
        st, b = state(5), Budget(enabled_actions=["CONTINUE", "BACKTRACK", "ANSWER"])
        return await pol(st, 0, b, [Action.BACKTRACK, Action.ANSWER]), await pol(st, 0, b, [Action.BACKTRACK, Action.CONTINUE])

    d1, d2 = run(go())
    for d, s in zip((d1, d2), rec):
        if getattr(d, "action", d) is Action.BACKTRACK:
            assert 1 <= d.checkpoint <= 4                    # [min_checkpoint, latest own step]
            assert s.ckpt is not None and sum(s.ckpt.mask) == 4
            assert s.old_logp == pytest.approx(s.action.old_logp + s.ckpt.old_logp)


def test_first_update_is_on_policy_kl_zero_and_changes_params():
    c = TinyController()
    rec = []

    async def go():
        sc = AsyncBatchScorer(c, window_s=0.0)
        pol = LearnedPolicy(sc, mode="sample", seed=3, recorder=rec)
        st, b = state(), Budget()
        for _ in range(8):
            await pol(st, 0, b, [Action.CONTINUE, Action.BRANCH, Action.ANSWER])

    run(go())
    groups = [[(1.0, rec[0:2]), (0.0, rec[2:4])], [(0.2, rec[4:6]), (0.9, rec[6:8])]]
    samples, _ = build_samples(groups)
    before = c.model.out.detach().clone()
    opt = torch.optim.SGD(c.model.parameters(), lr=0.5)
    stats = update(c, opt, samples, {"epochs": 2, "minibatch": 3, "beta": 0.1, "clip_eps": 0.2})
    assert stats[0]["ratio_mean"] == pytest.approx(1.0, abs=1e-5)
    assert stats[0]["kl_mean"] == pytest.approx(0.0, abs=1e-6)
    assert stats[1]["kl_mean"] > 0                           # moved away from the reference
    assert not torch.equal(before, c.model.out.detach())
    # columns of tokens that are never an option get no gradient (only option logits are trained)
    opt_cols = set(c.action_option_ids)
    unused = [j for j in range(256) if j not in opt_cols]
    assert torch.equal(before[:, unused], c.model.out.detach()[:, unused])


def test_zero_advantage_everywhere_means_no_update():
    c = TinyController()
    samples, st = build_samples([[(0.5, [_dec()]), (0.5, [_dec()])]])
    assert samples == [] and update(c, None, samples, {}) == []
    assert math.isclose(st["zero_adv_frac"], 1.0)


def test_std_floor_keeps_cost_only_groups_small():
    adv, _ = group_advantages([0.95, 0.94, 0.96, 0.95])            # all correct, cost-only spread
    assert max(abs(a) for a in adv) > 1.0
    adv, _ = group_advantages([0.95, 0.94, 0.96, 0.95], std_floor=0.1)
    assert max(abs(a) for a in adv) < 0.15


# ------------------------------------------------------------------ entropy bonus / smaller token penalty

def test_masked_entropy_matches_closed_form_and_has_finite_gradients():
    logits = torch.zeros(2, 4, requires_grad=True)
    mask = torch.tensor([[True, True, False, True], [True, False, False, False]])
    h = masked_entropy(masked_log_softmax(logits, mask), mask)
    assert h.tolist() == pytest.approx([math.log(3), 0.0])
    h.sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_entropy_coef_zero_is_the_old_loss_and_positive_coef_is_weighted():
    new, old = torch.tensor([-0.5, -1.0]), torch.tensor([-0.6, -0.9])
    adv, w, kl, h = torch.tensor([1.0, -1.0]), torch.tensor([0.25, 0.75]), torch.tensor([0.1, 0.2]), torch.tensor([0.3, 0.7])
    kw = {"clip_eps": 0.2, "beta": 0.02}
    base, _ = clipped_objective(new, old, adv, w, kl, **kw)
    zero, _ = clipped_objective(new, old, adv, w, kl, entropy=h, entropy_coef=0.0, **kw)
    bonus, _ = clipped_objective(new, old, adv, w, kl, entropy=h, entropy_coef=0.01, **kw)
    assert zero.item() == base.item()
    assert bonus.item() == pytest.approx(base.item() - 0.01 * (0.25 * 0.3 + 0.75 * 0.7))


def test_entropy_bonus_gradient_raises_entropy():
    logits = torch.tensor([[3.0, 0.0, 0.0, 9.0]], requires_grad=True)
    mask = torch.tensor([[True, True, True, False]])
    lp = masked_log_softmax(logits, mask)
    z = torch.zeros(1)
    loss, _ = clipped_objective(lp[:, 0], lp[:, 0].detach(), z, torch.ones(1), z, clip_eps=0.2, beta=0.0,
                                entropy=masked_entropy(lp, mask), entropy_coef=0.01)
    loss.backward()
    with torch.no_grad():
        after = masked_entropy(masked_log_softmax(logits - logits.grad, mask), mask)
    assert after.item() > masked_entropy(lp, mask).item()


def test_gated_reward_with_smaller_lambda():
    assert reward(True, 2000, lam=0.05, ref_budget=2000, kind="gated") == pytest.approx(0.95)
    assert reward(True, 2000, lam=0.0, ref_budget=2000, kind="gated") == 1.0
    assert reward(False, 2000, lam=0.05, ref_budget=2000, kind="gated") == 0.0
