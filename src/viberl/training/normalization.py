"""
viberl.training.normalization — running statistics + masked whitening.

``RunningNormalizer`` keeps an online mean/std of incoming scalars
(typically episode rewards) using Welford's algorithm. Standardizes new
values to zero-mean, unit-std. Useful for envs with drifting reward
scales (curriculum learning, cumulative tool-use rewards, ...).

``masked_whiten`` standardizes a tensor over an arbitrary boolean
mask (typically the response mask). Same statistical effect as
``advantage = (advantage - mean) / std`` but only counts masked
positions in the mean/std.

These are intentionally tiny and numpy/torch-only — no extra deps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch


@dataclass
class RunningNormalizer:
    """Online mean/std via Welford's algorithm.

    Stable numerically (avoids the catastrophic-cancellation of
    ``E[X^2] - E[X]^2``). Stores ``count``, ``mean``, ``M2`` (sum of
    squared deviations from the mean). std = sqrt(M2 / (count-1)) when
    count > 1.

    Args:
        epsilon: floor for std to avoid division by zero on flat inputs.

    Example:
        norm = RunningNormalizer()
        for batch in stream:
            norm.update(batch)         # update stats
            standardized = norm.normalize(batch)
    """

    count: float = 0.0
    mean: float = 0.0
    m2: float = 0.0
    epsilon: float = 1e-8

    def update(self, values) -> None:
        """Fold a batch of scalars into the running statistics."""
        arr = np.asarray(values, dtype=np.float64).ravel()
        if arr.size == 0:
            return
        for x in arr:
            self.count += 1.0
            delta = x - self.mean
            self.mean += delta / self.count
            delta2 = x - self.mean
            self.m2 += delta * delta2

    @property
    def std(self) -> float:
        if self.count < 2.0:
            return 1.0
        return float(np.sqrt(self.m2 / (self.count - 1.0)) + self.epsilon)

    def normalize(self, values):
        """Return ``(values - mean) / std`` using current stats."""
        arr = np.asarray(values, dtype=np.float64)
        return (arr - self.mean) / self.std


def discount_returns(
    rewards: list[float],
    *,
    gamma: float = 1.0,
) -> list[float]:
    """Compute discounted returns ``G_t = Σ_{k≥0} γ^k * r_{t+k}`` per step.

    Used to convert per-step / per-turn rewards into per-step *returns*
    that better reflect the long-horizon credit assignment in multi-turn
    agentic envs. ``gamma=1.0`` (default) makes all future rewards
    contribute equally — appropriate when the env's reward signal is
    sparse and terminal. ``gamma < 1.0`` makes earlier steps weigh
    nearer rewards more.

    Returns a new list of the same length. Numerical (no torch) so it
    can be called from any env's ``step()`` or post-processing helper.
    """
    if not rewards:
        return []
    returns: list[float] = [0.0] * len(rewards)
    g = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        g = float(rewards[i]) + gamma * g
        returns[i] = g
    return returns


def masked_whiten(
    values: "torch.Tensor",
    mask: "torch.Tensor",
    *,
    eps: float = 1e-8,
) -> "torch.Tensor":
    """Standardize ``values`` over the masked positions.

    Both tensors must share shape. Positions where ``mask == 0`` keep
    their original value (typical caller multiplies by mask after).

    Math:
        m = (values * mask).sum() / mask.sum()
        v = ((values - m)**2 * mask).sum() / mask.sum()
        return (values - m) / sqrt(v + eps)

    Returns a new tensor; does not mutate inputs. Same dtype/device as
    ``values``.
    """
    import torch
    mask_sum = mask.sum().clamp(min=1.0)
    mean = (values * mask).sum() / mask_sum
    var = ((values - mean) ** 2 * mask).sum() / mask_sum
    std = torch.sqrt(var + eps)
    return (values - mean) / std
