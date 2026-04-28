"""
tests/test_losses_variants.py — verify Phase 1 loss variants + IS corrections.

Numerical hand-computed fixtures for each dispatch branch in
unified_pg_loss. Mirror-style tests: one per (flavor, is_correction) pair
that we ship.
"""
from __future__ import annotations

import numpy as np
import pytest

from viberl.core.config import LossConfig
from viberl.core.errors import ConfigError
from viberl.training.losses import (
    cispo_per_token_objective,
    cispo_ratio,
    compute_advantages,
    compute_grpo_advantage,
    compute_reinforce_plusplus_advantage,
    compute_rloo_advantage,
    topr_per_token_objective,
    topr_ratio,
    unified_pg_loss,
)

torch = pytest.importorskip("torch")


# ---------- advantage estimators -----------------------------------------

def test_rloo_advantage_two_samples_opposite() -> None:
    # rewards=[1, 5], group=["a","a"]; LOO baseline for 0 is 5, for 1 is 1.
    # A_0 = 1 - 5 = -4; A_1 = 5 - 1 = 4.
    out = compute_rloo_advantage([1.0, 5.0], group_ids=["a", "a"])
    assert out.tolist() == pytest.approx([-4.0, 4.0])


def test_rloo_advantage_singleton_group_zero() -> None:
    out = compute_rloo_advantage([3.0], group_ids=["solo"])
    assert out.tolist() == [0.0]


def test_rloo_advantage_multi_group_independent() -> None:
    out = compute_rloo_advantage([1, 3, 5, 7], group_ids=["a", "a", "b", "b"])
    # Group a: LOO for 1 -> baseline 3, adv=-2; for 3 -> baseline 1, adv=+2.
    # Group b: similar -> -2, +2.
    assert out.tolist() == pytest.approx([-2.0, 2.0, -2.0, 2.0])


def test_reinforce_plusplus_no_std_normalization() -> None:
    out = compute_reinforce_plusplus_advantage([1.0, 2.0, 3.0])
    # mean=2, centered = [-1,0,1], no std divide.
    assert out.tolist() == pytest.approx([-1.0, 0.0, 1.0])


def test_compute_advantages_dispatches_flavor() -> None:
    cfg_grpo = LossConfig(flavor="grpo", is_correction="none", advantage_normalize=False)
    out_grpo = compute_advantages([1.0, 2.0, 3.0], None, cfg_grpo)
    assert out_grpo.tolist() == pytest.approx([-1.0, 0.0, 1.0])

    cfg_rloo = LossConfig(flavor="rloo", is_correction="none")
    out_rloo = compute_advantages(
        [1.0, 3.0], ["a", "a"], cfg_rloo,
    )
    assert out_rloo.tolist() == pytest.approx([-2.0, 2.0])

    cfg_rppp = LossConfig(flavor="reinforce_plusplus", is_correction="none")
    out_rppp = compute_advantages([1.0, 2.0, 3.0], None, cfg_rppp)
    assert out_rppp.tolist() == pytest.approx([-1.0, 0.0, 1.0])


def test_compute_advantages_unknown_flavor_raises() -> None:
    cfg = LossConfig(flavor="grpo")
    # Bypass frozen model to fake an invalid flavor — mirrors the pattern in
    # existing test_losses.py for flavor-dispatch rejection.
    object.__setattr__(cfg, "flavor", "imaginary")
    with pytest.raises(ConfigError):
        compute_advantages([1.0], None, cfg)


# ---------- TOPR / CISPO / OPSM -------------------------------------------

def test_topr_clips_asymmetrically_by_advantage_sign() -> None:
    # Positive advantage column gets positive_clip=1.5; negative gets negative_clip=1.0.
    ratio = torch.tensor([[3.0, 3.0]])
    adv = torch.tensor([[1.0, -1.0]])
    out = topr_ratio(ratio, adv, positive_clip=1.5, negative_clip=1.0)
    flat = [v for row in out.tolist() for v in row]
    assert flat == pytest.approx([1.5, 1.0])


def test_topr_shape_mismatch_raises() -> None:
    ratio = torch.ones((2, 3))
    adv = torch.ones((2, 4))
    with pytest.raises(ConfigError):
        topr_ratio(ratio, adv, 1.5, 1.0)


def test_cispo_forward_value_equals_clip() -> None:
    ratio = torch.tensor([[5.0]], requires_grad=True)
    out = cispo_ratio(ratio, clip=2.0)
    assert float(out.detach()) == pytest.approx(2.0)


def test_cispo_gradient_flows_through_original_ratio() -> None:
    # The key property of CISPO: gradient should flow through the raw ratio,
    # not the clamped one. d(out)/d(ratio) should be 1, not 0.
    ratio = torch.tensor([[5.0]], requires_grad=True)
    out = cispo_ratio(ratio, clip=2.0)
    out.sum().backward()
    # ratio.grad should be 1 because (clipped - ratio).detach() contributes 0
    # to the gradient, and ratio contributes 1.
    assert float(ratio.grad) == pytest.approx(1.0)


def test_cispo_rejects_nonpositive_clip() -> None:
    with pytest.raises(ConfigError):
        cispo_ratio(torch.tensor([[1.0]]), clip=0.0)


# ---------- unified_pg_loss: new flavors ----------------------------------

def test_unified_pg_loss_ppo_requires_clip_ratio() -> None:
    cfg = LossConfig(flavor="ppo", is_correction="none", clip_ratio=0.0, kl_coef=0.0)
    policy = torch.zeros((1, 2))
    old = torch.zeros((1, 2))
    adv = torch.tensor([1.0])
    mask = torch.ones((1, 2))
    with pytest.raises(ConfigError) as exc:
        unified_pg_loss(policy, old, adv, mask, cfg)
    assert "clip_ratio" in str(exc.value).lower()


def test_unified_pg_loss_ppo_clips_ratio() -> None:
    # ratio = exp(0.5) ≈ 1.65; with clip=0.2 and adv>0, clip to 1.2.
    policy = torch.full((1, 1), 0.5)
    old = torch.zeros((1, 1))
    adv = torch.tensor([1.0])
    mask = torch.ones((1, 1))
    cfg = LossConfig(flavor="ppo", is_correction="none", clip_ratio=0.2, kl_coef=0.0)
    out = unified_pg_loss(policy, old, adv, mask, cfg)
    # min(1.65*1, 1.2*1) = 1.2 → loss = -1.2.
    assert float(out.loss) == pytest.approx(-1.2, abs=1e-5)


def test_unified_pg_loss_dapo_asymmetric_clip() -> None:
    # DAPO uses clip_ratio_high that lets the upper bound be wider.
    # clip_ratio=0.2 (lower), clip_ratio_high=0.5 (upper) → ratio can go up to 1.5.
    policy = torch.full((1, 1), 0.3)
    old = torch.zeros((1, 1))
    adv = torch.tensor([1.0])
    mask = torch.ones((1, 1))
    cfg = LossConfig(
        flavor="dapo", is_correction="none",
        clip_ratio=0.2, clip_ratio_high=0.5, kl_coef=0.0,
    )
    out = unified_pg_loss(policy, old, adv, mask, cfg)
    ratio = float(torch.exp(torch.tensor(0.3)))  # ~1.35
    # ratio in (0.8, 1.5); not clipped. surr = ratio * 1 = 1.35. loss = -1.35.
    assert float(out.loss) == pytest.approx(-ratio, abs=1e-4)


def test_unified_pg_loss_reinforce_plusplus_no_clip() -> None:
    # No clipping: loss = -mean(ratio * adv). Even if ratio is huge.
    policy = torch.full((1, 1), 1.0)  # ratio = e ≈ 2.718
    old = torch.zeros((1, 1))
    adv = torch.tensor([1.0])
    mask = torch.ones((1, 1))
    cfg = LossConfig(flavor="reinforce_plusplus", is_correction="none", kl_coef=0.0)
    out = unified_pg_loss(policy, old, adv, mask, cfg)
    assert float(out.loss) == pytest.approx(-float(torch.exp(torch.tensor(1.0))), abs=1e-4)


def test_unified_pg_loss_rloo_behaves_like_grpo_loss() -> None:
    # With identical advantages + clipping, RLOO and GRPO produce identical losses
    # (RLOO differs only in how advantages are computed, not in the loss dispatch).
    policy = torch.zeros((1, 2))
    old = torch.zeros((1, 2))
    adv = torch.tensor([1.0])
    mask = torch.ones((1, 2))
    cfg_rloo = LossConfig(flavor="rloo", is_correction="none", clip_ratio=0.2, kl_coef=0.0)
    cfg_grpo = LossConfig(flavor="grpo", is_correction="none", clip_ratio=0.2, kl_coef=0.0)
    out_rloo = unified_pg_loss(policy, old, adv, mask, cfg_rloo)
    out_grpo = unified_pg_loss(policy, old, adv, mask, cfg_grpo)
    assert float(out_rloo.loss) == pytest.approx(float(out_grpo.loss))


def test_unified_pg_loss_kimi15_raises() -> None:
    cfg = LossConfig(flavor="grpo", is_correction="kimi15", clip_ratio=0.0, kl_coef=0.0)
    policy = torch.zeros((1, 1))
    old = torch.zeros((1, 1))
    adv = torch.tensor([1.0])
    mask = torch.ones((1, 1))
    with pytest.raises(ConfigError) as exc:
        unified_pg_loss(policy, old, adv, mask, cfg)
    assert "kimi15" in str(exc.value).lower()


def test_unified_pg_loss_dapo_token_level_loss_scaling() -> None:
    # token-level loss: objective is summed over tokens, meaned over samples
    # (per DAPO §3.3). For batch=2, T=4 with uniform mask:
    #     sum_per_sample = 4.0, mean over 2 samples = 4.0, loss = -4.0
    policy = torch.zeros((2, 4))
    old = torch.zeros((2, 4))
    adv = torch.tensor([1.0, 1.0])
    mask = torch.ones((2, 4))
    cfg = LossConfig(
        flavor="dapo", is_correction="none",
        clip_ratio=0.2, clip_ratio_high=0.2,
        dapo_token_level_loss=True, kl_coef=0.0,
    )
    out = unified_pg_loss(policy, old, adv, mask, cfg)
    assert float(out.loss) == pytest.approx(-4.0, abs=1e-5)




# ---------- paper-faithful TOPR / CISPO ---------------------------------

def test_topr_per_token_objective_positive_sample_is_sft() -> None:
    """For A>0, TOPR uses no IS ratio (positive_clip=1.0 by default).
    Per-token objective = -A * log_prob (negation comes from the loss)."""
    ratio = torch.tensor([[2.0, 0.5]])
    adv = torch.tensor([[1.0, 1.0]])  # both positive
    log_probs = torch.tensor([[0.1, 0.2]])
    obj = topr_per_token_objective(ratio, adv, log_probs)
    # coeff = 1 (positive samples), so obj = adv * log_probs = log_probs
    assert torch.allclose(obj, torch.tensor([[0.1, 0.2]]))


def test_topr_per_token_objective_negative_sample_clips_ratio_to_unit_interval() -> None:
    """For A<0, coeff = clamp(ratio, 0, 1).detach()."""
    ratio = torch.tensor([[2.0, 0.5]])  # 2.0 should clamp to 1.0; 0.5 unchanged
    adv = torch.tensor([[-1.0, -1.0]])
    log_probs = torch.tensor([[0.1, 0.2]])
    obj = topr_per_token_objective(ratio, adv, log_probs)
    # coeffs: [1.0, 0.5]; obj = coeff * adv * log_probs = [-0.1, -0.1]
    assert torch.allclose(obj, torch.tensor([[-0.1, -0.1]]), atol=1e-6)


def test_cispo_per_token_objective_clips_two_sided() -> None:
    """CISPO clamps ratio to [1-clip_low, 1+clip_high], detaches, multiplies
    by adv * log_prob."""
    ratio = torch.tensor([[3.0, 0.1, 1.0]])  # 3.0 → 1.2; 0.1 → 0.8; 1.0 unchanged
    adv = torch.tensor([[1.0, 1.0, 1.0]])
    log_probs = torch.tensor([[0.5, 0.5, 0.5]])
    obj = cispo_per_token_objective(ratio, adv, log_probs, clip_low=0.2, clip_high=0.2)
    expected = torch.tensor([[1.2 * 0.5, 0.8 * 0.5, 1.0 * 0.5]])
    assert torch.allclose(obj, expected, atol=1e-6)


def test_unified_pg_loss_topr_path_skips_ppo_clip() -> None:
    """When is_correction=topr, the loss should use the REINFORCE-style
    objective from topr_per_token_objective and NOT additionally apply
    PPO min(surr1, surr2) on top."""
    policy = torch.tensor([[0.1, 0.2]])
    old = torch.tensor([[0.0, 0.0]])
    adv = torch.tensor([1.0])  # both positive after broadcast
    mask = torch.ones((1, 2))
    cfg = LossConfig(
        flavor="grpo", is_correction="topr",
        clip_ratio=0.2,  # would normally clip — TOPR path should ignore it
        topr_positive_clip=1.0, topr_negative_clip=1.0,
        kl_coef=0.0,
    )
    out = unified_pg_loss(policy, old, adv, mask, cfg)
    # TOPR positive coeff = 1; obj = adv * log_probs = 1 * [0.1, 0.2]
    # mean over response = (0.1 + 0.2) / 2 = 0.15; loss = -0.15
    assert float(out.loss) == pytest.approx(-0.15, abs=1e-5)


def test_unified_pg_loss_cispo_path_skips_ppo_clip() -> None:
    """Same shape: CISPO path produces loss directly, PPO clip not applied."""
    policy = torch.tensor([[0.0, 0.0]])  # ratio = 1.0 everywhere → no CISPO clip either
    old = torch.tensor([[0.0, 0.0]])
    adv = torch.tensor([2.0])
    mask = torch.ones((1, 2))
    cfg = LossConfig(
        flavor="grpo", is_correction="cispo",
        clip_ratio=0.2,
        kl_coef=0.0,
    )
    out = unified_pg_loss(policy, old, adv, mask, cfg)
    # ratio=1, clip_low=0.2 → coeff=1; obj = 1*2*0 = 0; loss = 0
    assert float(out.loss) == pytest.approx(0.0, abs=1e-5)
