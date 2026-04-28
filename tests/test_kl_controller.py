"""
tests/test_kl_controller.py — FixedKLController and AdaptiveKLController.

These are pure-Python state machines — no torch, no Ray. The tests are
hand-computed against the PI-controller formula in the module docstring.
"""
from __future__ import annotations

import math

import pytest

from viberl.training.kl_controller import (
    AdaptiveKLController,
    FixedKLController,
    make_kl_controller,
)


def test_fixed_controller_never_changes() -> None:
    c = FixedKLController(coef=0.05)
    for kl in [0.0, 1.0, 100.0, -3.0]:
        c.update(observed_kl=kl)
    assert c.current_value == 0.05


def test_fixed_controller_rejects_negative_init() -> None:
    with pytest.raises(ValueError, match="coef"):
        FixedKLController(coef=-0.1)


def test_adaptive_increases_when_kl_exceeds_target() -> None:
    """observed_kl > target → controller raises coef.

    Formula (n_steps=1, horizon=100):
      e = observed/target − 1
      clipped_e = clip(e, −0.2, 0.2)
      coef *= 1 + clipped_e * 1 / 100
    For observed=12, target=6: e=1, clipped to 0.2 → coef *= 1.002
    """
    c = AdaptiveKLController(initial_coef=0.01, target=6.0, horizon=100)
    c.update(observed_kl=12.0)
    assert c.current_value == pytest.approx(0.01 * 1.002, rel=1e-6)


def test_adaptive_decreases_when_kl_below_target() -> None:
    """observed_kl ≪ target → controller lowers coef."""
    c = AdaptiveKLController(initial_coef=0.01, target=6.0, horizon=100)
    c.update(observed_kl=0.0)  # e = -1, clipped to -0.2 → coef *= 0.998
    assert c.current_value == pytest.approx(0.01 * 0.998, rel=1e-6)


def test_adaptive_clip_caps_huge_swings() -> None:
    """A wildly off observed KL still moves coef by at most ±20% × n/horizon."""
    c = AdaptiveKLController(initial_coef=1.0, target=1.0, horizon=10)
    c.update(observed_kl=1e6)  # e huge, clipped to 0.2
    # coef *= 1 + 0.2 * 1/10 = 1.02
    assert c.current_value == pytest.approx(1.02, rel=1e-6)


def test_adaptive_does_not_go_negative() -> None:
    """Repeated under-target updates should never push coef below 0."""
    c = AdaptiveKLController(initial_coef=0.001, target=1.0, horizon=1)
    for _ in range(1000):
        c.update(observed_kl=0.0)  # always pushes down
    assert c.current_value >= 0.0


def test_adaptive_is_monotone_when_repeatedly_overshooting() -> None:
    """If KL is always above target, coef should monotonically increase."""
    c = AdaptiveKLController(initial_coef=0.01, target=1.0, horizon=10)
    prev = c.current_value
    for _ in range(20):
        c.update(observed_kl=10.0)
        assert c.current_value > prev
        prev = c.current_value


def test_adaptive_validates_args() -> None:
    with pytest.raises(ValueError, match="initial_coef"):
        AdaptiveKLController(initial_coef=-1, target=1.0, horizon=10)
    with pytest.raises(ValueError, match="target"):
        AdaptiveKLController(initial_coef=0.01, target=0.0, horizon=10)
    with pytest.raises(ValueError, match="horizon"):
        AdaptiveKLController(initial_coef=0.01, target=1.0, horizon=0)


def test_factory_picks_right_class() -> None:
    f = make_kl_controller("fixed", 0.05, 6.0, 100)
    assert isinstance(f, FixedKLController)
    a = make_kl_controller("adaptive", 0.05, 6.0, 100)
    assert isinstance(a, AdaptiveKLController)
    with pytest.raises(ValueError, match="unknown kl_ctl_type"):
        make_kl_controller("magic", 0.05, 6.0, 100)


def test_kl_estimator_dispatch() -> None:
    """compute_kl produces same shape as inputs for all 4 estimator names,
    and k3 / low_var_kl give identical numbers."""
    pytest.importorskip("torch")
    import torch

    from viberl.training.losses import compute_kl

    p = torch.tensor([[0.0, 0.1, 0.2]])
    r = torch.tensor([[0.1, 0.0, 0.5]])
    for est in ("k1", "k2", "k3", "low_var_kl"):
        out = compute_kl(p, r, estimator=est)
        assert out.shape == p.shape, est
        assert not torch.isnan(out).any(), est

    k3 = compute_kl(p, r, estimator="k3")
    low = compute_kl(p, r, estimator="low_var_kl")
    assert torch.equal(k3, low)


def test_compute_kl_unknown_estimator() -> None:
    pytest.importorskip("torch")
    import torch

    from viberl.core.errors import ConfigError
    from viberl.training.losses import compute_kl

    with pytest.raises(ConfigError, match="unknown estimator"):
        compute_kl(torch.zeros(1), torch.zeros(1), estimator="banana")
