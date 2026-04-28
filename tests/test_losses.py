"""
tests/test_losses.py — numerical tests for loss and advantage functions.

The advantage tests use numpy only (no torch). The loss tests use torch
CPU tensors with tiny fixtures so the results can be hand-computed and
compared.

Each test documents the expected value and why.
"""
from __future__ import annotations

import numpy as np
import pytest

from viberl.core.config import LossConfig
from viberl.core.errors import ConfigError
from viberl.training.losses import (
    compute_grpo_advantage,
    compute_kl_k3,
    tis_ratio,
    unified_pg_loss,
)

torch = pytest.importorskip("torch")


# ---------- compute_grpo_advantage ----------------------------------------

def test_grpo_advantage_three_rewards_single_group_zero_mean() -> None:
    # Rewards [1, 3, 5]: mean=3, std=sqrt(8/3)≈1.633. Normalized: [-1.22, 0, 1.22].
    out = compute_grpo_advantage([1.0, 3.0, 5.0])
    assert out[0] < 0 < out[2]
    assert out[1] == pytest.approx(0.0, abs=1e-9)
    # Sum of normalized advantages within a single group is 0.
    assert out.sum() == pytest.approx(0.0, abs=1e-9)


def test_grpo_advantage_two_groups_compute_independently() -> None:
    rewards = [1.0, 3.0, 10.0, 20.0]
    groups = ["a", "a", "b", "b"]
    out = compute_grpo_advantage(rewards, group_ids=groups)
    # Each group's advantages must center at 0.
    a_sum = out[0] + out[1]
    b_sum = out[2] + out[3]
    assert a_sum == pytest.approx(0.0, abs=1e-9)
    assert b_sum == pytest.approx(0.0, abs=1e-9)
    # Signs within each group: first item is below the group mean, second above.
    assert out[0] < 0 < out[1]
    assert out[2] < 0 < out[3]


def test_grpo_advantage_singleton_group_is_zero() -> None:
    out = compute_grpo_advantage([5.0], group_ids=["lonely"])
    assert out[0] == 0.0


def test_grpo_advantage_empty_input_returns_empty_array() -> None:
    out = compute_grpo_advantage([])
    assert out.shape == (0,)


def test_grpo_advantage_mismatched_group_ids_raises() -> None:
    with pytest.raises(ConfigError):
        compute_grpo_advantage([1.0, 2.0], group_ids=["a"])


def test_grpo_advantage_normalize_false_centers_but_does_not_scale() -> None:
    out = compute_grpo_advantage([1.0, 2.0, 3.0], normalize=False)
    # Centered around mean=2: [-1, 0, 1]. No division by std.
    assert out.tolist() == pytest.approx([-1.0, 0.0, 1.0])


# ---------- tis_ratio -----------------------------------------------------

def test_tis_ratio_clips_above_max_only() -> None:
    ratios = torch.tensor([0.5, 1.0, 1.5, 3.0, 5.0])
    out = tis_ratio(ratios, max_ratio=2.0)
    assert out.tolist() == pytest.approx([0.5, 1.0, 1.5, 2.0, 2.0])


def test_tis_ratio_negative_max_raises() -> None:
    with pytest.raises(ConfigError):
        tis_ratio(torch.tensor([1.0]), max_ratio=-1.0)


# ---------- compute_kl_k3 -------------------------------------------------

def test_kl_k3_zero_when_distributions_match() -> None:
    # If policy == reference, diff = 0 → K3 = exp(0) - 0 - 1 = 0.
    p = torch.tensor([-0.5, -1.0, -2.0])
    out = compute_kl_k3(p, p)
    assert out.tolist() == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)


def test_kl_k3_is_non_negative() -> None:
    # Random mismatch: K3 is non-negative by construction.
    p = torch.tensor([-0.5, -1.0, -2.0])
    r = torch.tensor([-0.8, -1.2, -2.5])
    out = compute_kl_k3(p, r)
    assert (out >= 0).all()


# ---------- unified_pg_loss -----------------------------------------------

def _broadcast_advantages_shape_check() -> None:
    """Helper: policy [B, T], old [B, T], advantages [B], mask [B, T]."""
    pass


def test_unified_pg_loss_grpo_no_correction_matches_hand_calc() -> None:
    # One batch of 2, each with 3 response tokens. Fully on-policy: policy==old,
    # so ratio = 1 everywhere. advantage = [-1, +1] broadcast.
    # Per-token objective = ratio * adv = advantage (broadcast).
    # Mean over response_mask (all ones) → mean over 6 elements: (-1*3 + 1*3)/6 = 0.
    # Loss = -mean = 0.
    policy = torch.zeros((2, 3))
    old = torch.zeros((2, 3))
    adv = torch.tensor([-1.0, 1.0])
    mask = torch.ones((2, 3))
    cfg = LossConfig(flavor="grpo", is_correction="none", clip_ratio=0.0, kl_coef=0.0)
    out = unified_pg_loss(policy, old, adv, mask, cfg)
    assert float(out.loss) == pytest.approx(0.0, abs=1e-6)
    assert out.metrics["mean_ratio"] == pytest.approx(1.0, abs=1e-6)


def test_unified_pg_loss_grpo_tis_caps_ratio() -> None:
    # Policy logprobs much higher than old → ratio explodes (exp(3) ≈ 20).
    # With TIS max_ratio=2.0, ratio is clipped to 2.0.
    policy = torch.full((1, 2), 3.0)
    old = torch.zeros((1, 2))
    adv = torch.tensor([1.0])
    mask = torch.ones((1, 2))
    cfg = LossConfig(flavor="grpo", is_correction="tis", tis_max_ratio=2.0, clip_ratio=0.0, kl_coef=0.0)
    out = unified_pg_loss(policy, old, adv, mask, cfg)
    # With tis=2.0 and adv=1.0, per-token objective = 2.0*1.0 = 2.0
    # Mean over 2 tokens = 2.0, loss = -2.0.
    assert float(out.loss) == pytest.approx(-2.0, abs=1e-5)


def test_unified_pg_loss_grpo_clip_ratio_activates() -> None:
    # Ratio = exp(0.5) ≈ 1.65, beyond clip [0.8, 1.2] → clipped to 1.2.
    # advantage > 0 and ratio > 1 → surrogate ratio is clipped (pessimistic).
    policy = torch.full((1, 1), 0.5)
    old = torch.zeros((1, 1))
    adv = torch.tensor([1.0])
    mask = torch.ones((1, 1))
    cfg = LossConfig(flavor="grpo", is_correction="none", clip_ratio=0.2, kl_coef=0.0)
    out = unified_pg_loss(policy, old, adv, mask, cfg)
    # min(1.65 * 1, 1.2 * 1) = 1.2 → loss = -1.2.
    assert float(out.loss) == pytest.approx(-1.2, abs=1e-5)
    assert out.metrics["clip_frac"] == pytest.approx(1.0)


def test_unified_pg_loss_with_mask_ignores_padded_positions() -> None:
    policy = torch.zeros((1, 4))
    old = torch.zeros((1, 4))
    adv = torch.tensor([1.0])
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])  # only first 2 tokens contribute
    cfg = LossConfig(flavor="grpo", is_correction="none", clip_ratio=0.0, kl_coef=0.0)
    out = unified_pg_loss(policy, old, adv, mask, cfg)
    assert out.metrics["response_tokens"] == pytest.approx(2.0)


def test_unified_pg_loss_unknown_flavor_raises_with_hint() -> None:
    policy = torch.zeros((1, 1))
    old = torch.zeros((1, 1))
    adv = torch.tensor([1.0])
    mask = torch.ones((1, 1))
    # Force an invalid flavor by patching — LossConfig validation would
    # normally block this upstream.
    cfg = LossConfig(flavor="grpo")
    object.__setattr__(cfg, "flavor", "imaginary")  # bypass frozen model
    with pytest.raises(ConfigError) as exc:
        unified_pg_loss(policy, old, adv, mask, cfg)
    assert "flavor" in str(exc.value)


def test_unified_pg_loss_shape_mismatch_raises_with_hint() -> None:
    policy = torch.zeros((1, 3))
    old = torch.zeros((1, 4))  # wrong T
    adv = torch.tensor([1.0])
    mask = torch.ones((1, 3))
    cfg = LossConfig(flavor="grpo", is_correction="none", kl_coef=0.0)
    with pytest.raises(ConfigError) as exc:
        unified_pg_loss(policy, old, adv, mask, cfg)
    assert "shape" in str(exc.value).lower()


def test_unified_pg_loss_kl_penalty_added() -> None:
    # policy = reference  → KL K3 = 0 everywhere → kl_loss = 0. Total = policy loss.
    policy = torch.zeros((1, 2))
    old = torch.zeros((1, 2))
    reference = torch.zeros((1, 2))
    adv = torch.tensor([1.0])
    mask = torch.ones((1, 2))
    cfg = LossConfig(flavor="grpo", is_correction="none", clip_ratio=0.0, kl_coef=1.0)
    out = unified_pg_loss(policy, old, adv, mask, cfg, reference_logprobs=reference)
    assert out.metrics["kl_loss"] == pytest.approx(0.0)
