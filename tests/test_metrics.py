"""
tests/test_metrics.py — observability metrics: train_infer_kl + generator_util.
"""
from __future__ import annotations

import pytest

from viberl.observability.metrics import (
    GeneratorUtilization,
    compute_train_infer_kl,
    effective_batch_size,
    is_ratio_stats,
    staleness_percentile,
)

torch = pytest.importorskip("torch")


# ---------- train_infer_kl ------------------------------------------------

def test_train_infer_kl_zero_when_match() -> None:
    train = torch.tensor([[-0.5, -1.0]])
    infer = torch.tensor([[-0.5, -1.0]])
    mask = torch.ones((1, 2))
    kl = compute_train_infer_kl(train, infer, mask)
    assert kl == pytest.approx(0.0, abs=1e-9)


def test_train_infer_kl_nonneg_when_mismatch() -> None:
    train = torch.tensor([[-0.5, -1.0]])
    infer = torch.tensor([[-0.8, -1.5]])
    mask = torch.ones((1, 2))
    kl = compute_train_infer_kl(train, infer, mask)
    assert kl >= 0.0


def test_train_infer_kl_mask_reduces_influence() -> None:
    # If half the tokens are masked out, they shouldn't contribute.
    train = torch.tensor([[-0.5, -10.0]])   # second token would blow up K3 if included
    infer = torch.tensor([[-0.5, 0.0]])
    mask_full = torch.ones((1, 2))
    mask_half = torch.tensor([[1.0, 0.0]])
    kl_full = compute_train_infer_kl(train, infer, mask_full)
    kl_half = compute_train_infer_kl(train, infer, mask_half)
    assert kl_half < kl_full


def test_train_infer_kl_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        compute_train_infer_kl(
            torch.zeros((1, 2)),
            torch.zeros((1, 3)),
            torch.ones((1, 2)),
        )


# ---------- GeneratorUtilization -----------------------------------------

def test_generator_util_zero_when_no_time() -> None:
    gu = GeneratorUtilization()
    assert gu.utilization == 0.0
    assert gu.total_seconds == 0.0


def test_generator_util_ratio_correct() -> None:
    gu = GeneratorUtilization(busy_seconds=3.0, idle_seconds=1.0)
    assert gu.utilization == pytest.approx(0.75)
    assert gu.total_seconds == pytest.approx(4.0)


def test_generator_util_as_dict() -> None:
    gu = GeneratorUtilization(busy_seconds=2.0, idle_seconds=3.0)
    d = gu.as_dict()
    assert d["gen/busy_seconds"] == 2.0
    assert d["gen/idle_seconds"] == 3.0
    assert d["gen/total_seconds"] == 5.0
    assert d["gen/utilization"] == pytest.approx(0.4)


# ---------- reconfirm existing metrics (regression guard) -----------------

def test_is_ratio_stats_empty() -> None:
    stats = is_ratio_stats([])
    assert stats.n == 0
    assert stats.mean == 0.0


def test_staleness_percentile_empty() -> None:
    assert staleness_percentile([], current_version=0) == 0.0


def test_effective_batch_size_equal_weights() -> None:
    assert effective_batch_size([1.0, 1.0, 1.0, 1.0]) == pytest.approx(4.0)
