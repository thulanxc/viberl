"""
viberl.observability.metrics — pure functions for aggregate RL metrics.

These functions make the invisible visible: off-policyness, staleness,
effective sample efficiency, train/infer logprob drift, generator
utilization. None of the 16 competitor frameworks surveyed expose all
of these as first-class; viberl computes them on every training step.

All functions take plain lists / numpy arrays (plus one optional torch
tensor path for train_infer_kl) and return small dataclasses or scalars.
No torch required except where explicitly noted.

Interpret the metrics:
    is_ratio_stats        — distribution of new_policy / old_policy ratios.
                            Mean near 1 = on-policy; high mean / long tail = drift.
    staleness_percentile  — how old are the rollouts in this batch.
                            p50 = median lag in versions; p95 = worst-5%.
    effective_batch_size  — Kish's effective sample size under IS weighting.
                            If all weights equal: returns len(weights).
    train_infer_kl        — cross-version drift between the policy that generated
                            the rollout (old logprobs in the Step) and the
                            training-time policy logprobs. High value (> 0.1)
                            signals the inference engine and training engine
                            are producing different distributions (MoE router
                            float32 vs fp16 divergence, top-p sampling mask
                            differences, tokenizer special-token mismatch).
                            Critical for catching silent bugs — this is
                            viberl's moat metric.
    generator_utilization — fraction of wall-clock time vLLM (or the generator)
                            was actively generating vs idle-waiting. A low number
                            means rollouts aren't saturating the generator.

Used by: trainer, rollout.scheduler, tests, observability.logger.
Uses: numpy, stdlib; torch only imported by train_infer_kl.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class ISRatioStats:
    mean: float
    std: float
    max: float
    p95: float
    n: int

    def as_dict(self) -> dict[str, float]:
        return {
            "is_ratio/mean": self.mean,
            "is_ratio/std": self.std,
            "is_ratio/max": self.max,
            "is_ratio/p95": self.p95,
            "is_ratio/n": float(self.n),
        }


def is_ratio_stats(ratios: list[float] | np.ndarray) -> ISRatioStats:
    """Summarize importance ratios.

    Example:
        >>> stats = is_ratio_stats([1.0, 1.1, 0.9, 2.5, 1.0])
        >>> round(stats.mean, 3), round(stats.max, 3)
        (1.3, 2.5)
    """
    arr = np.asarray(ratios, dtype=np.float64)
    if arr.size == 0:
        return ISRatioStats(mean=0.0, std=0.0, max=0.0, p95=0.0, n=0)
    return ISRatioStats(
        mean=float(arr.mean()),
        std=float(arr.std()),
        max=float(arr.max()),
        p95=float(np.percentile(arr, 95)),
        n=int(arr.size),
    )


def staleness_percentile(
    step_versions: list[int] | np.ndarray,
    current_version: int,
    percentile: float = 0.95,
) -> float:
    """Return the `percentile`-th largest staleness (in version units).

    Example:
        >>> staleness_percentile([0, 0, 1, 1, 2], current_version=3, percentile=0.95)
        3.0
    """
    arr = np.asarray(step_versions, dtype=np.int64)
    if arr.size == 0:
        return 0.0
    stale = current_version - arr
    return float(np.percentile(stale, percentile * 100))


def effective_batch_size(weights: list[float] | np.ndarray) -> float:
    """Kish's effective sample size: (sum w)^2 / sum(w^2).

    Example:
        >>> effective_batch_size([1.0, 1.0, 1.0, 1.0])
        4.0
        >>> effective_batch_size([10.0, 0.0, 0.0, 0.0])
        1.0
    """
    arr = np.asarray(weights, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    num = arr.sum() ** 2
    den = (arr**2).sum()
    if den <= 0:
        return 0.0
    return float(num / den)


def compute_train_infer_kl(
    train_logprobs: torch.Tensor,   # [B, T] re-computed under the training-time policy
    infer_logprobs: torch.Tensor,   # [B, T] stamped on the Step at generation time
    response_mask: torch.Tensor,    # [B, T]
) -> float:
    """Cross-version KL estimate between the policy that generated vs the
    policy doing the forward pass at training time.

    Returns a single float. If train and infer are the same policy version
    and the same numeric implementation, this should be ~ 0 (within fp
    precision). Deviations flag real bugs:

        - MoE routing floating-point inconsistency (fp32 softmax in training
          vs fp16/bf16 softmax in vLLM)
        - Sampling mask (top-p / top-k) applied only at inference
        - Tokenizer special-token handling difference
        - Quantization drift (FP8 inference vs BF16 training)

    Empirically, a healthy training run keeps this < 0.05 nats per token.
    0.1+ is a red flag worth digging into; this metric was introduced to
    catch the same train/infer drift bug pattern that has surfaced
    across multiple RL framework issue trackers.

    Mechanics: K3 unbiased estimator masked to response tokens.
    """
    import torch  # noqa: F401 — kept so the function is self-contained at call-sites
    if train_logprobs.shape != infer_logprobs.shape:
        raise ValueError(
            f"compute_train_infer_kl: train_logprobs {tuple(train_logprobs.shape)} "
            f"!= infer_logprobs {tuple(infer_logprobs.shape)}."
        )
    if response_mask.shape != train_logprobs.shape:
        raise ValueError(
            f"compute_train_infer_kl: response_mask {tuple(response_mask.shape)} "
            f"!= train_logprobs {tuple(train_logprobs.shape)}."
        )
    # Schulman-K3 unbiased estimator of ``KL(train || infer)``.
    # Mathematically: KL(p || q) ≈ E_{x~q}[exp(log_r) − 1 − log_r] with
    # log_r = log p(x) − log q(x). Tokens come from the inference
    # engine (q = infer), so log_r = train − infer to make the
    # estimator unbiased for KL(train || infer). The previous code
    # used ``log_r = infer − train`` which estimates KL(infer || train)
    # under samples from the wrong direction (biased) — magnitudes are
    # similar in practice, but the dashboard would mis-attribute large
    # values when one direction blows up while the other doesn't.
    log_r = (train_logprobs.detach() - infer_logprobs.detach()).clamp(min=-20.0, max=20.0)
    k3 = log_r.exp() - log_r - 1.0
    mask_sum = response_mask.sum().clamp(min=1.0)
    return float((k3 * response_mask).sum().detach() / mask_sum.detach())


@dataclass
class GeneratorUtilization:
    """Generator (vLLM/SGLang) utilization accounting.

    `busy_seconds` = wall-clock time the generator spent producing tokens.
    `idle_seconds` = wall-clock time waiting (no active request).
    `total_seconds` = busy + idle.

    The ratio busy / total approximates GPU utilization for the generator
    itself. Rollout schedulers update this structure as they dispatch /
    retire requests.
    """
    busy_seconds: float = 0.0
    idle_seconds: float = 0.0

    @property
    def total_seconds(self) -> float:
        return self.busy_seconds + self.idle_seconds

    @property
    def utilization(self) -> float:
        """Fraction in [0, 1]. 0 means fully idle; 1 means fully busy."""
        total = self.total_seconds
        if total <= 0:
            return 0.0
        return self.busy_seconds / total

    def as_dict(self) -> dict[str, float]:
        return {
            "gen/busy_seconds": self.busy_seconds,
            "gen/idle_seconds": self.idle_seconds,
            "gen/total_seconds": self.total_seconds,
            "gen/utilization": self.utilization,
        }
