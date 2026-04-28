"""
viberl.training.losses — pure functions for advantage estimation and PG losses.

This module is the math. Everything here is a pure function: no hidden state,
no module globals, no I/O. Tests pass tiny fixtures and check numerical outputs.

Contents, grouped by purpose:

**Advantage estimators** (numpy, no torch required):
    - compute_grpo_advantage         — per-group mean/std normalization
    - compute_rloo_advantage         — per-group leave-one-out baseline
    - compute_reinforce_plusplus_advantage — per-group mean baseline
    - compute_advantages             — dispatcher that picks the estimator from config

**Importance-sampling corrections** (torch tensors):
    - tis_ratio                      — truncated IS (clip ratio above max)
    - topr_ratio                     — tapered off-policy REINFORCE (asymmetric clip)
    - cispo_ratio                    — clipped IS with stop-gradient (MiniMax M1 style)
    - opsm_mask                      — off-policy sample masking for negative-advantage stale samples

**KL divergence estimators**:
    - compute_kl_k3                  — Schulman K3 (unbiased, non-negative samples)

**The unified loss**:
    - unified_pg_loss                — assembles ratio × advantage × mask into a scalar loss
                                       with dispatch on flavor + is_correction.

All loss functions return a LossOutput (loss tensor + metrics dict).
Extending this module:
    1. Add the new name to the relevant Literal in viberl.core.config.LossConfig.
    2. Add a pure function here. Reference the paper in the docstring.
    3. Add a branch in unified_pg_loss's dispatch.
    4. Add a hand-computed numerical test in tests/test_losses.py.

Used by: training.fsdp2, training.mock_backend, tests.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from viberl.core.config import LossConfig
from viberl.core.errors import ConfigError
from viberl.training.backend import LossOutput

if TYPE_CHECKING:
    import torch


# ---------------------------------------------------------------------------
# Advantage estimators (numpy — no torch required)
# ---------------------------------------------------------------------------

def _group_index(group_ids: list[str] | None, n: int) -> np.ndarray:
    """Map string group ids to dense integer keys for ``np.unique`` partitioning.

    String → int via a process-stable mapping (built-in ``hash`` is
    randomized per-process via PYTHONHASHSEED, so reusing it would
    produce non-reproducible group partitions). We dedupe the input and
    assign a small dense int per unique string — no hashing, no birthday
    collisions, deterministic across processes.
    """
    if group_ids is None:
        return np.zeros(n, dtype=np.int64)
    if len(group_ids) != n:
        raise ConfigError(
            f"group_ids has length {len(group_ids)} but batch has {n}. Both must match."
        )
    table: dict[str, int] = {}
    out = np.empty(n, dtype=np.int64)
    for i, g in enumerate(group_ids):
        idx = table.get(g)
        if idx is None:
            idx = len(table)
            table[g] = idx
        out[i] = idx
    return out


def compute_grpo_advantage(
    rewards: list[float] | np.ndarray,
    group_ids: list[str] | None = None,
    eps: float = 1e-8,
    normalize: bool = True,
) -> np.ndarray:
    """Group Relative Policy Optimization advantage.

    For each group, A_i = (r_i - mean_group(r)) / (std_group(r) + eps). If
    `normalize=False`, skip the std division. If `group_ids=None`, treat
    all rewards as one group.

    Reference: DeepSeekMath (Shao et al., 2024) §3.

    Invariants:
        - output shape == np.asarray(rewards).shape, dtype float64
        - groups of size 1 yield advantage 0 (can't normalize one sample)

    Example:
        >>> compute_grpo_advantage([1.0, 3.0, 5.0])
        array([-1.,  0.,  1.])
        >>> compute_grpo_advantage([1.0, 2.0, 3.0, 4.0], group_ids=["a", "a", "b", "b"])
        array([-0.70710678,  0.70710678, -0.70710678,  0.70710678])
    """
    rewards_arr = np.asarray(rewards, dtype=np.float64)
    n = len(rewards_arr)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    advs = np.zeros_like(rewards_arr)
    groups_arr = _group_index(group_ids, n)
    for g in np.unique(groups_arr):
        mask = groups_arr == g
        group_rewards = rewards_arr[mask]
        if len(group_rewards) == 1:
            advs[mask] = 0.0
            continue
        centered = group_rewards - group_rewards.mean()
        if normalize:
            # Sample std (ddof=1) — matches verl/slime/OpenRLHF/ROLL.
            # numpy's default is ddof=0 (population std); using it would make
            # advantage magnitudes ~sqrt(G/(G-1)) larger than the field, so
            # clip / KL budgets calibrated against published recipes would
            # be off. The group-of-1 case is short-circuited above
            # (ddof=1 std is undefined there).
            advs[mask] = centered / (group_rewards.std(ddof=1) + eps)
        else:
            advs[mask] = centered
    return advs


def compute_rloo_advantage(
    rewards: list[float] | np.ndarray,
    group_ids: list[str] | None = None,
) -> np.ndarray:
    """REINFORCE leave-one-out advantage.

    For each sample in a group: baseline = mean of the *other* group members.
    A_i = r_i - (sum_group - r_i) / (group_size - 1).

    Reference: Ahmadian et al., "Back to Basics: Revisiting REINFORCE", 2024.

    Invariants: same as GRPO. Groups of size 1 yield advantage 0 (no peers).

    Example:
        >>> compute_rloo_advantage([1.0, 5.0], group_ids=["a", "a"])
        array([-4.,  4.])
    """
    rewards_arr = np.asarray(rewards, dtype=np.float64)
    n = len(rewards_arr)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    groups_arr = _group_index(group_ids, n)

    # Vectorized: per-group sum + size via bincount, then expand back
    # to per-sample. The Python loop version was O(G * average_group_size)
    # with one CUDA-incompatible kernel per group — for DAPO's group_size=64
    # with 1024 prompts this is 1024 sequential numpy ops.
    n_groups = int(groups_arr.max()) + 1
    group_sum = np.bincount(groups_arr, weights=rewards_arr, minlength=n_groups)
    group_count = np.bincount(groups_arr, minlength=n_groups).astype(np.float64)

    # Per-sample baseline: (group_total - own_reward) / (group_size - 1).
    # When group_size == 1 the baseline is undefined; we set advantage = 0
    # (no signal from a singleton group).
    own_total = group_sum[groups_arr]
    own_size = group_count[groups_arr]
    denom = np.where(own_size > 1, own_size - 1, 1.0)
    loo_baseline = (own_total - rewards_arr) / denom
    advs = np.where(own_size > 1, rewards_arr - loo_baseline, 0.0)
    return advs


def compute_reinforce_plusplus_advantage(
    rewards: list[float] | np.ndarray,
    group_ids: list[str] | None = None,
) -> np.ndarray:
    """REINFORCE++ advantage — per-group mean baseline, no normalization.

    A_i = r_i - mean_group(r). Similar to GRPO with normalize=False; named
    separately because the training recipe tends to differ (no clipping,
    higher entropy bonus).

    Reference: Hu et al., "REINFORCE++", 2024.
    """
    return compute_grpo_advantage(rewards, group_ids=group_ids, normalize=False)


def compute_advantages(
    rewards: list[float] | np.ndarray,
    group_ids: list[str] | None,
    config: LossConfig,
) -> np.ndarray:
    """Dispatch advantage estimator by ``config.flavor``.

    Flavor → estimator mapping:
      - ``grpo`` / ``ppo`` / ``dapo``: group-normalized (GRPO) — NeMo-RL's
        unified convention. PPO/DAPO use the same baseline as GRPO in this
        framework; the per-flavor differences live in the loss branch
        (clip shape, token-level normalization).
      - ``rloo``: leave-one-out baseline.
      - ``reinforce_plusplus``: GRPO without std normalization.

    **To add a new flavor** you must (a) extend the ``LossFlavor`` Literal
    in ``core.config``, (b) add a branch here, and (c) add a branch in
    ``unified_pg_loss``. The ConfigError below catches (a)+(b) mismatches.
    """
    flavor = config.flavor
    if flavor in ("grpo", "ppo", "dapo"):
        return compute_grpo_advantage(
            rewards, group_ids=group_ids,
            normalize=config.advantage_normalize, eps=config.advantage_eps,
        )
    if flavor == "rloo":
        return compute_rloo_advantage(rewards, group_ids=group_ids)
    if flavor == "reinforce_plusplus":
        return compute_reinforce_plusplus_advantage(rewards, group_ids=group_ids)
    raise ConfigError(
        f"compute_advantages: unknown flavor={flavor!r}. "
        f"See LossFlavor in viberl.core.config. If you added a new flavor to "
        f"the Literal, also add a branch here and in unified_pg_loss."
    )


# ---------------------------------------------------------------------------
# IS correction primitives (torch tensors)
# ---------------------------------------------------------------------------

def tis_ratio(ratio: torch.Tensor, max_ratio: float) -> torch.Tensor:
    """Truncated Importance Sampling: clamp ratio from above.

    TIS bounds variance at the cost of a small bias. See IMPALA
    (Espeholt et al., 2018) for the canonical formulation.

    **viberl's variant — read this before comparing with verl/ROLL/OpenRLHF**:
    we return ``ratio.clamp(max=max_ratio)`` and let the result flow into
    the PPO surrogate ``effective_ratio * advantages`` (gradient flows
    through ratio everywhere it isn't clipped). This is "PPO with an
    upper-clipped IS ratio".

    ROLL/OpenRLHF instead use a two-sided clamp + ``.detach()`` and apply
    the result as a fixed coefficient on a REINFORCE-style
    ``coeff_detach * advantages * log_probs`` loss. The two are NOT
    equivalent — ours preserves the PPO-surrogate gradient, theirs
    decouples the IS weight from the policy gradient.

    If you specifically want ROLL Flash's TIS (detached, double-clipped),
    use ``is_correction='topr'`` with ``topr_negative_clip=1.0,
    topr_positive_clip=1.0``, which IS the REINFORCE-style detached path.

    Raises ConfigError for non-positive max_ratio since that would zero out
    the loss.
    """
    if max_ratio <= 0:
        raise ConfigError(
            f"tis_ratio: max_ratio must be > 0, got {max_ratio}. "
            f"Set LossConfig.is_correction='none' to disable TIS instead."
        )
    return ratio.clamp(max=max_ratio)


def topr_per_token_objective(
    ratio: torch.Tensor,
    advantages_bt: torch.Tensor,
    policy_logprobs: torch.Tensor,
    positive_clip: float = 1.0,
    negative_clip: float = 1.0,
) -> torch.Tensor:
    """Tapered Off-Policy REINFORCE — paper-faithful per-token objective.

    Reference: Lyu et al., "Tapered Off-Policy REINFORCE" (arxiv 2503.14286),
    Eq. 8. The gradient of the TOPR objective is:

        ∇J(π)  =  Σ_{τ ∈ T+} R(τ) ∇log π(τ)              (positive samples: SFT)
                + Σ_{τ ∈ T-} [π/μ]_0^1 R(τ) ∇log π(τ)    (negative samples: clipped IS)

    so the loss minimised here is, per token:

        positive (A > 0): - A · log_π                    (no IS — straight policy gradient)
        negative (A ≤ 0): - clipped_ratio.detach() · A · log_π

    Notes versus our previous (PPO-surrogate-style) implementation:
      - The IS coefficient on negative samples is ``ratio.clamp(0, 1)``,
        not ``ratio.clamp(max=neg_clip)``. The paper bounds in [0, 1].
      - That coefficient is ``.detach()``ed — the gradient flows through
        ``log π`` only, NOT through ``ratio``. The PPO surrogate path
        accidentally let gradients flow through ``ratio`` too.
      - ``positive_clip`` / ``negative_clip`` knobs are kept for API
        compatibility but the standard TOPR uses (∞, 1) → (positive_clip
        controls an extra SFT cap; default 1.0 = paper-faithful).

    ``policy_logprobs`` (= log π_θ(a|s) for each token) is required because
    the gradient flows through it, not through the IS coefficient.
    """
    import torch  # local — torch is TYPE_CHECKING-only at module top

    if ratio.shape != advantages_bt.shape or ratio.shape != policy_logprobs.shape:
        raise ConfigError(
            f"topr_per_token_objective: shape mismatch ratio="
            f"{tuple(ratio.shape)}, advantages={tuple(advantages_bt.shape)}, "
            f"policy_logprobs={tuple(policy_logprobs.shape)}; all must agree."
        )
    # Negative-sample IS coefficient: clamp ratio to [0, negative_clip],
    # detach so gradient flows through log_π only.
    neg_coeff = ratio.clamp(min=0.0, max=negative_clip).detach()
    # Positive-sample IS coefficient: usually 1 (pure SFT). positive_clip
    # > 1 is unusual but supported for users who want a soft IS cap.
    pos_coeff = ratio.clamp(min=0.0, max=positive_clip).detach() if positive_clip != 1.0 else torch.ones_like(ratio)
    coeff = torch.where(advantages_bt > 0, pos_coeff, neg_coeff)
    return coeff * advantages_bt * policy_logprobs


def cispo_per_token_objective(
    ratio: torch.Tensor,
    advantages_bt: torch.Tensor,
    policy_logprobs: torch.Tensor,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
) -> torch.Tensor:
    """CISPO — paper-faithful per-token objective.

    Reference: MiniMax M1 paper. The CISPO objective is

        J(π)  =  Σ sg(r̂) · Â · log π_θ

    where ``r̂ = clip(ratio, 1-ε_lo, 1+ε_hi)`` and ``sg(·)`` is stop-gradient.
    The loss minimised here, per token, is

        - clipped_ratio.detach() · A · log_π

    Notes versus our previous implementation:
      - The previous ``ratio + (clipped - ratio).detach()`` identity made
        forward equal ``clipped`` but backward go through ``ratio`` (not
        ``log π``). When that tensor was multiplied by ``A`` and fed into
        the PPO surrogate, the resulting gradient was ``A · ratio · ∇log π``
        rather than the paper's ``A · clipped · ∇log π``.
      - The clip is two-sided ``[1-clip_low, 1+clip_high]``, not
        single-sided ``max=clip``.
      - When CISPO is selected the PPO ``min(surr1, surr2)`` clip is
        skipped — applying both is double-clipping.
    """
    if clip_low <= 0 or clip_high <= 0:
        raise ConfigError(
            f"cispo_per_token_objective: clip_low={clip_low}, clip_high={clip_high} "
            f"both must be > 0."
        )
    if ratio.shape != advantages_bt.shape or ratio.shape != policy_logprobs.shape:
        raise ConfigError(
            f"cispo_per_token_objective: shape mismatch ratio="
            f"{tuple(ratio.shape)}, advantages={tuple(advantages_bt.shape)}, "
            f"policy_logprobs={tuple(policy_logprobs.shape)}; all must agree."
        )
    coeff = ratio.clamp(min=1.0 - clip_low, max=1.0 + clip_high).detach()
    return coeff * advantages_bt * policy_logprobs


# ---------------------------------------------------------------------------
# Backwards-compatibility shims — the old surrogate-style helpers. New code
# should use the *_per_token_objective functions above. These remain so any
# downstream that imports them keeps working, but they no longer correspond
# to the TOPR / CISPO papers.
# ---------------------------------------------------------------------------

def topr_ratio(
    ratio: torch.Tensor,
    advantages_bt: torch.Tensor,
    positive_clip: float,
    negative_clip: float,
) -> torch.Tensor:
    """[Deprecated; not paper-faithful.] Use ``topr_per_token_objective``.

    Kept as a stable import for legacy callers; produces an asymmetric ratio
    clamp that is plugged into a PPO surrogate, not the paper's REINFORCE
    form. See ``topr_per_token_objective`` for the correct implementation.
    """
    import torch  # local — the rest of the module only TYPE_CHECKs torch

    if ratio.shape != advantages_bt.shape:
        raise ConfigError(
            f"topr_ratio: ratio shape {tuple(ratio.shape)} != "
            f"advantages shape {tuple(advantages_bt.shape)}."
        )
    return torch.where(
        advantages_bt > 0,
        ratio.clamp(max=positive_clip),
        ratio.clamp(max=negative_clip),
    )


def cispo_ratio(ratio: torch.Tensor, clip: float) -> torch.Tensor:
    """[Deprecated; not paper-faithful.] Use ``cispo_per_token_objective``.

    The forward-value-equals-clipped-but-gradient-flows-through-ratio
    identity does not produce the gradient described in the CISPO paper
    when fed into a PPO surrogate. See ``cispo_per_token_objective``.
    """
    if clip <= 0:
        raise ConfigError(f"cispo_ratio: clip must be > 0, got {clip}.")
    clipped = ratio.clamp(max=clip)
    return ratio + (clipped - ratio).detach()


def opsm_mask(
    advantages_b: torch.Tensor,
    model_versions: list[str],
    current_version: str,
    version_index: dict[str, int],
    staleness_threshold: int,
) -> torch.Tensor:
    """Off-Policy Sample Masking — returns a [B] float mask of 0/1.

    Samples where staleness > threshold AND advantage < 0 are masked out
    (0). All others keep full weight (1). Motivation: stale negative-
    advantage samples have high variance and often harmful gradients;
    dropping them improves stability without losing the positive signal.

    Reference: SLIME's OPSM discussion + verl's optional flag.

    The caller is responsible for converting the [B] mask to [B, T] via
    broadcasting when combining with the per-token loss.
    """
    import torch
    if advantages_b.dim() != 1:
        raise ConfigError(
            f"opsm_mask: advantages_b must be [B] (one advantage per sample), "
            f"got shape {tuple(advantages_b.shape)}."
        )
    n = advantages_b.shape[0]
    if len(model_versions) != n:
        raise ConfigError(
            f"opsm_mask: model_versions has length {len(model_versions)} but "
            f"advantages is [B={n}]."
        )
    if current_version not in version_index:
        # Without a registered current_version every staleness comes
        # out negative (current_idx == 0, sample_idx > 0), so
        # ``is_stale`` is False everywhere and OPSM silently degrades
        # to no-op. Better to fail loudly so the caller wires versions
        # correctly than to claim "OPSM is on" while doing nothing.
        raise ConfigError(
            f"opsm_mask: current_version={current_version!r} is not in "
            f"version_index (keys={list(version_index)[:5]}...). The "
            f"caller must register the current version before applying "
            f"OPSM, otherwise the mask is silently a no-op."
        )
    current_idx = version_index[current_version]
    staleness = np.array(
        [current_idx - version_index.get(v, 0) for v in model_versions],
        dtype=np.int64,
    )
    is_stale = torch.tensor(staleness > staleness_threshold, device=advantages_b.device)
    # NaN advantages compare False under ``< 0``, so ``keep`` would
    # silently retain NaN samples → loss propagates NaN. Drop them too.
    is_neg = (advantages_b < 0) | torch.isnan(advantages_b)
    keep = ~(is_stale & is_neg)
    # Also drop any NaN-advantage sample regardless of staleness — a
    # NaN advantage poisons the loss whether the sample is fresh or not.
    keep = keep & torch.isfinite(advantages_b)
    return keep.float()


# ---------------------------------------------------------------------------
# KL divergence estimators
# ---------------------------------------------------------------------------

def compute_kl(
    policy_logprobs: torch.Tensor,
    reference_logprobs: torch.Tensor,
    estimator: str = "k3",
    *,
    importance_ratio: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-token KL estimator. Returns same shape as ``policy_logprobs``.

    Estimators (Schulman 2020 + Joschu's blog conventions):
      - ``k1``: ``log_p − log_p_ref`` — unbiased mean, but sample values can
        be negative (and push gradients the wrong way when KL is small).
      - ``k2``: ``½ · (log_p − log_p_ref)²`` — biased upward, always ≥ 0.
        Smooth gradient near zero. verl's "low_var_kl" with squared form.
      - ``k3``: ``exp(diff) − diff − 1`` where ``diff = log_p_ref − log_p``.
        Unbiased AND ≥ 0 sample-wise. Viberl's default.
      - ``low_var_kl``: alias for ``k3``.
      - ``k3+`` / ``low_var_kl+``: straight-through variant. Forward
        produces the unbiased K3 sample value; backward routes the
        gradient through K2's ``½·(log_p − log_p_ref)²`` (smoother near
        zero KL, where K3's gradient direction can flip sign). Pattern:
        ``k2 + (k3 - k2).detach()``. Use this when training near
        convergence where K3 starts oscillating.

    All variants are clamped to keep bf16 + stale-ratio combinations from
    NaN-ing the loss (see ``compute_kl_k3``'s clamp comment).
    """
    import torch

    if reference_logprobs.shape != policy_logprobs.shape:
        raise ConfigError(
            f"compute_kl: reference_logprobs {tuple(reference_logprobs.shape)} "
            f"!= policy_logprobs {tuple(policy_logprobs.shape)}."
        )
    use_straight_through = estimator.endswith("+")
    base = estimator[:-1] if use_straight_through else estimator
    if base in ("k3", "low_var_kl"):
        k3 = compute_kl_k3(policy_logprobs, reference_logprobs)
        if use_straight_through:
            log_diff = (policy_logprobs - reference_logprobs).clamp(min=-20.0, max=20.0)
            k2 = (0.5 * log_diff * log_diff).clamp(max=100.0)
            # Forward = K3, backward = K2.
            kl = k2 + (k3 - k2).detach()
        else:
            kl = k3
    elif use_straight_through:
        raise ConfigError(
            f"compute_kl: '+' suffix only supported on 'k3' / 'low_var_kl' "
            f"(forward-K3, backward-K2 straight-through). Got {estimator!r}."
        )
    else:
        # k1 and k2 are simple and need different clamp shapes.
        log_diff = (policy_logprobs - reference_logprobs).clamp(min=-20.0, max=20.0)
        if estimator == "k1":
            kl = log_diff.clamp(min=-10.0, max=10.0)
        elif estimator == "k2":
            kl = (0.5 * log_diff * log_diff).clamp(max=100.0)
        else:
            raise ConfigError(
                f"compute_kl: unknown estimator {estimator!r}. "
                f"Supported: 'k1', 'k2', 'k3', 'low_var_kl', plus '+' suffix on k3/low_var_kl."
            )
    # Optional IS-correction: rollout samples come from π_old, but the
    # K3 estimator's expectation converges to KL(π_θ || π_ref) only
    # under x ~ π_θ. The standard fix is to reweight each per-token
    # KL by ``π_θ(x_t) / π_old(x_t) = exp(log_θ - log_old) = ratio``.
    # Caller passes ``importance_ratio = exp(policy_logprobs - old_logprobs)``
    # (the same surrogate ratio used in PPO clip). Slime / DeepSeek-V3.2.
    if importance_ratio is not None:
        kl = kl * importance_ratio
    return kl


def compute_kl_k3(
    policy_logprobs: torch.Tensor,
    reference_logprobs: torch.Tensor,
) -> torch.Tensor:
    """Schulman K3 estimator for KL(policy || reference).

    K3 is unbiased-in-expectation and non-negative sample-wise. Used inside
    PG losses because biased K1 samples can be negative and push gradients
    in the wrong direction.

    Derivation (samples drawn from the policy):
        r = π_ref / π_policy          (IS ratio reference→policy)
        K3 = r − 1 − log(r)
           = exp(log π_ref − log π_policy) − (log π_ref − log π_policy) − 1
           = exp(diff) − diff − 1      where diff = log_ref − log_policy

    So KL(policy || reference) sampled from the policy:
        diff = reference_logprobs − policy_logprobs     ← what this code computes

    Reference: http://joschu.net/blog/kl-approx.html (John Schulman, 2020).
    """
    # Numerical safety. Without these clamps, |diff| > ~30 (which happens
    # routinely under bf16 with stale samples) makes ``exp(diff)`` overflow
    # in fp32 and the whole KL becomes NaN. verl/slime use the same
    # bracketing values; outside ±20 the K3 estimator is meaningless
    # anyway because the IS ratio is e^{±20} = 5e8 / 2e-9.
    diff = (reference_logprobs - policy_logprobs).clamp(min=-20.0, max=20.0)
    kl = diff.exp() - diff - 1.0
    return kl.clamp(min=-10.0, max=10.0)


# ---------------------------------------------------------------------------
# The unified PG loss
# ---------------------------------------------------------------------------

def unified_pg_loss(
    policy_logprobs: torch.Tensor,     # [B, T]
    old_logprobs: torch.Tensor,        # [B, T]
    advantages: torch.Tensor,          # [B] or [B, T]
    response_mask: torch.Tensor,       # [B, T], 1.0 where response, 0 elsewhere
    config: LossConfig,
    reference_logprobs: torch.Tensor | None = None,  # [B, T] for KL
    sample_mask_b: torch.Tensor | None = None,       # [B] additional sample-level mask (e.g., OPSM)
) -> LossOutput:
    """Policy-gradient loss dispatching on config.flavor × config.is_correction.

    Dispatch:

        flavor = "grpo":
            loss = -mean(effective_ratio * A).
            If clip_ratio > 0, apply PPO-style clip:
                -mean(min(ratio*A, clamp(ratio, 1-ε, 1+ε)*A)).

        flavor = "ppo":
            always clip (require clip_ratio > 0); optional dual-clip lower bound.

        flavor = "dapo":
            PPO + asymmetric clipping (clip_ratio_high lets ratio>1 freely).
            If dapo_token_level_loss=True, no sequence-length normalization (each
            token contributes independently). Reference: Yu et al. "DAPO" 2025.

        flavor = "reinforce_plusplus":
            no clipping, no IS beyond what the is_correction does.
            loss = -mean(effective_ratio * A).

        flavor = "rloo":
            same loss math as grpo; only the advantage differs (LOO baseline).

    IS correction is applied to `ratio` before the flavor branch:
        "none":   effective_ratio = ratio
        "tis":    effective_ratio = ratio.clamp(max=tis_max_ratio)
        "topr":   tapered by advantage sign
        "cispo":  stop-gradient clip
        "opsm":   (see note below) applies at sample level, not to ratio
        "kimi15": raises NotImplementedError until paper public

    OPSM is different from the other IS corrections — it's a *sample-level mask*
    not a ratio transform. When is_correction="opsm" is combined with any flavor,
    the caller supplies `sample_mask_b` (computed via `opsm_mask(...)`) and the
    loss multiplies per-sample terms by that mask.

    Returns LossOutput with a scalar loss tensor (backward-ready) and a
    metrics dict (policy_loss, mean_ratio, mean_advantage, clip_frac,
    response_tokens, dropped_sample_frac, optionally kl_loss / mean_kl).
    """
    import torch

    # ---- shape checks ---------------------------------------------------
    if policy_logprobs.shape != old_logprobs.shape:
        raise ConfigError(
            f"unified_pg_loss: policy_logprobs shape {tuple(policy_logprobs.shape)} != "
            f"old_logprobs shape {tuple(old_logprobs.shape)}. Both must be [B, T]."
        )
    if response_mask.shape != policy_logprobs.shape:
        raise ConfigError(
            f"unified_pg_loss: response_mask shape {tuple(response_mask.shape)} != "
            f"policy_logprobs shape {tuple(policy_logprobs.shape)}."
        )
    if advantages.dim() == 1:
        advantages_bt = advantages.unsqueeze(1).expand_as(policy_logprobs)
    elif advantages.dim() == 2 and advantages.shape == policy_logprobs.shape:
        advantages_bt = advantages
    else:
        raise ConfigError(
            f"unified_pg_loss: advantages {tuple(advantages.shape)} must be "
            f"[B] (broadcasting) or [B, T] matching policy_logprobs "
            f"{tuple(policy_logprobs.shape)}."
        )

    # ---- ratio + IS correction -----------------------------------------
    # Clamp logratio BEFORE exp. Without this, |logratio| > ~30 (which
    # happens routinely under bf16 with stale samples) makes
    # ``logratio.exp()`` overflow in fp32 → ratio=inf → NaN gradient.
    # Particularly dangerous on the no-clip paths (GRPO with clip_ratio=0,
    # REINFORCE++) where ratio*adv is fed straight into the loss. ±20
    # caps the ratio at e^{±20} ≈ 5e8 / 2e-9 — both already meaningless,
    # so the clamp loses no useful signal. Matches verl/slime/OpenRLHF.
    logratio = (policy_logprobs - old_logprobs).clamp(min=-20.0, max=20.0)
    ratio = logratio.exp()

    # Side-channel mask applied AFTER the PPO clip when an IS correction
    # needs to gate gradient on the *output* of the clip (currently only
    # ICEPOP). Initialised here so the post-flavor block can read it
    # unconditionally regardless of which IS branch fired.
    is_correction_post_mask: torch.Tensor | None = None

    # TOPR and CISPO are NOT ratio transforms that get plugged into a PPO
    # surrogate — they replace the surrogate with a REINFORCE-style
    # gradient. We compute their per-token objective up front and skip the
    # flavor's clip logic. (Combining either with PPO clipping double-clips
    # and disagrees with the published gradient; see the docstrings on
    # ``topr_per_token_objective`` and ``cispo_per_token_objective``.)
    if config.is_correction in ("topr", "cispo"):
        if config.is_correction == "topr":
            per_token_objective = topr_per_token_objective(
                ratio, advantages_bt, policy_logprobs,
                positive_clip=config.topr_positive_clip,
                negative_clip=config.topr_negative_clip,
            )
        else:  # cispo
            # CISPO clips the IS ratio to [1-eps_lo, 1+eps_hi]. We
            # reuse ``clip_ratio`` / ``clip_ratio_high`` (the standard
            # PPO clip knobs) so a user tuning one set of clip values
            # gets consistent behavior across PPO/DAPO/CISPO. Falls
            # back to a symmetric clip when clip_ratio_high is None.
            cispo_lo = config.clip_ratio if config.clip_ratio > 0 else 0.2
            cispo_hi = (
                config.clip_ratio_high
                if config.clip_ratio_high is not None and config.clip_ratio_high > 0
                else cispo_lo
            )
            per_token_objective = cispo_per_token_objective(
                ratio, advantages_bt, policy_logprobs,
                clip_low=cispo_lo, clip_high=cispo_hi,
            )
        # ``ratio`` itself is still useful for the metric; ``effective_ratio``
        # is the *clipped* value (forward-only) so mean_ratio reflects what
        # actually gates the gradient. clipped frac is which tokens the
        # CISPO/TOPR clip activated on.
        if config.is_correction == "cispo":
            cispo_lo_local = cispo_lo  # noqa: F821 — defined just above
            cispo_hi_local = cispo_hi
            clipped = ((ratio < 1.0 - cispo_lo_local) | (ratio > 1.0 + cispo_hi_local)).float()
        else:  # topr
            # TOPR clips on negative-advantage samples to [0, neg_clip].
            clipped = ((advantages_bt <= 0) & (ratio > config.topr_negative_clip)).float()
        effective_ratio = ratio  # for metrics only — gradient lives in per_token_objective
        # Skip the flavor's clip surrogate by jumping to the OPSM/aggregation
        # block. We do this with a sentinel.
        _topr_or_cispo_path = True
    else:
        _topr_or_cispo_path = False
        if config.is_correction == "none":
            effective_ratio = ratio
        elif config.is_correction == "tis":
            effective_ratio = tis_ratio(ratio, config.tis_max_ratio)
        elif config.is_correction == "icepop":
            # ICEPOP: zero out tokens whose ratio falls outside
            # [1/cap, cap]. Stronger filtering than TIS's one-sided
            # clamp — drops contributions from extreme outliers
            # rather than capping them at the boundary. The
            # stop-gradient detach prevents the policy from gaming
            # the band.
            cap = float(config.icepop_cap) if config.icepop_cap > 0 else 2.0
            in_band = ((ratio >= 1.0 / cap) & (ratio <= cap)).float().detach()
            # Pass ratio through unchanged; the mask is applied to the
            # final per_token_objective after the PPO clip. Applying
            # ``ratio * in_band`` here would let the dual-clip's lower
            # bound rescue zeroed-out negative-advantage tokens (verl
            # equivalent: pg_losses *= rollout_is_weights post-clip).
            effective_ratio = ratio
            is_correction_post_mask = in_band
        elif config.is_correction == "gspo":
            # GSPO: sequence-level geometric-mean ratio. Uses the
            # straight-through identity ``log_prob - log_prob.detach()
            # + seq_avg_negkl.detach()`` so forward = exp(seq-mean
            # log-ratio), backward = per-token gradient through the
            # sequence mean. Reference: Qwen / verl `core_algos.py
            # :1571-1586`. Stable for long-horizon RL where token-
            # level ratios are noisy.
            with torch.no_grad():
                seq_lens = response_mask.sum(dim=1).clamp(min=1.0)
                neg_kl = (policy_logprobs - old_logprobs).clamp(min=-20.0, max=20.0)
                neg_kl_seq = (neg_kl * response_mask).sum(dim=1) / seq_lens
            # One-sided ``max=10.0`` matches verl's GSPO clamp
            # (core_algos.py:1583). The lower bound is unconstrained:
            # very small seq-ratios on long-drift sequences are
            # numerically harmless (≥ 0) and a symmetric floor would
            # bias the gradient at exactly the "very off-policy"
            # sequences GSPO is supposed to surface.
            log_seq_ratio = (
                policy_logprobs - policy_logprobs.detach()
                + neg_kl_seq.detach().unsqueeze(1)
            ).clamp(max=10.0)
            effective_ratio = log_seq_ratio.exp()
            # GSPO uses sequence-level ratios; advantages should also
            # be sequence-averaged so the gradient magnitude is
            # independent of sequence length. Without this, longer
            # sequences contribute disproportionately because the per-
            # token advantages get summed against a single seq-ratio.
            with torch.no_grad():
                seq_lens_adv = response_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                seq_avg_adv = (advantages_bt * response_mask).sum(
                    dim=1, keepdim=True,
                ) / seq_lens_adv
                advantages_bt = seq_avg_adv.expand_as(advantages_bt)
        elif config.is_correction == "opsm":
            # OPSM doesn't modify ratio — it's a sample mask applied later.
            effective_ratio = ratio
        elif config.is_correction == "kimi15":
            raise ConfigError(
                "is_correction='kimi15' is not implemented — the Kimi team's "
                "paper describing the variant is not yet public. Use 'tis', "
                "'topr', or 'cispo' instead."
            )
        else:
            raise ConfigError(
                f"unified_pg_loss: unknown is_correction={config.is_correction!r}."
            )

    # ---- flavor branches (skipped for TOPR/CISPO — they already produced
    # per_token_objective above) ----------------------------------------
    clip_ratio = config.clip_ratio
    clip_high = config.clip_ratio_high if config.clip_ratio_high is not None else clip_ratio
    clip_low = config.clip_ratio_low if config.clip_ratio_low is not None else clip_ratio

    def _apply_clip_dual(ratio_tensor, adv, lo, hi):
        """Standard PPO surrogate min with optional dual-clip lower bound."""
        surr1 = ratio_tensor * adv
        surr2 = ratio_tensor.clamp(1.0 - lo, 1.0 + hi) * adv
        out = torch.min(surr1, surr2)
        if config.dual_clip_ratio is not None:
            # For advantage < 0, cap the downside at dual_clip_ratio * adv.
            dual = config.dual_clip_ratio * adv
            out = torch.where(adv < 0, torch.max(out, dual), out)
        # ``clipped`` reports tokens where the clip actually constrained
        # the gradient — i.e., ``min(surr1, surr2) == surr2`` (so the
        # clipped value is what entered the loss). Threshold-based
        # detection (ratio < 1−lo or > 1+hi) over-counts: with adv > 0
        # and ratio < 1−lo, surr1 < surr2 — min picks surr1, no clip
        # bite, but the threshold check would still flag the token.
        # slime/verl convention: ``pg_losses2 > pg_losses1`` ⇔
        # ``surr2 < surr1`` (since loss = −surrogate).
        clipped = torch.lt(surr2, surr1).float()
        return out, clipped

    if not _topr_or_cispo_path:
        if config.flavor == "grpo":
            if clip_ratio > 0:
                per_token_objective, clipped = _apply_clip_dual(
                    effective_ratio, advantages_bt, clip_low, clip_high,
                )
            else:
                per_token_objective = effective_ratio * advantages_bt
                clipped = torch.zeros_like(effective_ratio)
        elif config.flavor == "ppo":
            if clip_ratio <= 0:
                raise ConfigError("PPO requires clip_ratio > 0; set LossConfig.clip_ratio.")
            per_token_objective, clipped = _apply_clip_dual(
                effective_ratio, advantages_bt, clip_low, clip_high,
            )
        elif config.flavor == "dapo":
            # DAPO = PPO with clip_higher asymmetry; token-level objective toggles
            # the normalization at the aggregation step (below).
            if clip_ratio <= 0:
                raise ConfigError("DAPO requires clip_ratio > 0; set LossConfig.clip_ratio.")
            per_token_objective, clipped = _apply_clip_dual(
                effective_ratio, advantages_bt, clip_low, clip_high,
            )
        elif config.flavor == "reinforce_plusplus":
            # No clipping; rely on IS correction alone.
            per_token_objective = effective_ratio * advantages_bt
            clipped = torch.zeros_like(effective_ratio)
        elif config.flavor == "rloo":
            # RLOO uses the same PG math as GRPO at the loss level; advantages
            # are already LOO-computed by the caller.
            if clip_ratio > 0:
                per_token_objective, clipped = _apply_clip_dual(
                    effective_ratio, advantages_bt, clip_low, clip_high,
                )
            else:
                per_token_objective = effective_ratio * advantages_bt
                clipped = torch.zeros_like(effective_ratio)
        else:
            raise ConfigError(
                f"unified_pg_loss: unknown flavor={config.flavor!r}. "
                f"See LossFlavor in viberl.core.config."
            )

    # ICEPOP post-mask: apply AFTER the PPO clip so out-of-band tokens
    # contribute exactly zero to the surrogate, regardless of advantage
    # sign. Multiplying ratio by the mask BEFORE the clip would let the
    # lower clip bound (1 − clip_low) rescue zeroed values for negative
    # advantages, defeating ICEPOP's purpose.
    if is_correction_post_mask is not None:
        per_token_objective = per_token_objective * is_correction_post_mask
        clipped = clipped * is_correction_post_mask

    # ---- apply sample-level OPSM mask if provided -----------------------
    # `dropped_sample_frac` = fraction of samples that OPSM masked OUT
    # (i.e., set to 0 weight). 0.0 means no samples were dropped; 1.0 means
    # all of them were — usually a config-value mistake.
    #
    # When OPSM drops a sample we:
    #   (a) zero its contribution in the policy surrogate (per_token_objective),
    #   (b) zero its contribution in response_mask so that BOTH the loss
    #       denominator AND the KL penalty exclude it. Otherwise dropped
    #       samples would still pay KL cost and drag the policy toward the
    #       reference, contradicting the reason we dropped them.
    dropped_sample_frac = 0.0
    effective_mask = response_mask
    if sample_mask_b is not None:
        if sample_mask_b.dim() != 1 or sample_mask_b.shape[0] != per_token_objective.shape[0]:
            raise ConfigError(
                f"unified_pg_loss: sample_mask_b shape {tuple(sample_mask_b.shape)} "
                f"must be [B={per_token_objective.shape[0]}]."
            )
        per_token_objective = per_token_objective * sample_mask_b.unsqueeze(1)
        effective_mask = response_mask * sample_mask_b.unsqueeze(1)
        dropped_sample_frac = float(1.0 - sample_mask_b.mean().detach())

    # ---- mask + aggregate -----------------------------------------------
    # ``loss_agg_mode`` selects between three aggregation styles.
    # DAPO+token_level keeps its dedicated branch (which is the
    # "seq-mean-token-sum" semantically); other flavors honour
    # config.loss_agg_mode if present.
    agg_mode = getattr(config, "loss_agg_mode", "token-mean")
    # GSPO mathematically requires sequence-level aggregation: the
    # ratio is per-sequence (geometric mean) and using token-mean
    # would weight long sequences proportionally to their length,
    # breaking the GSPO derivation. verl forces seq-mean-token-mean
    # at core_algos.py:1597-1599; we do the same.
    if config.is_correction == "gspo":
        agg_mode = "seq-mean-token-mean"
    if config.flavor == "dapo" and config.dapo_token_level_loss:
        # Token-level: sum over tokens, mean over samples. Each token contributes
        # independently — reduces the bias toward short sequences that per-sample
        # mean introduces. (DAPO §3.3 — "Token-Level Policy Gradient Loss".)
        # Denominator is the count of NON-dropped samples so OPSM doesn't
        # shrink the per-sample gradient by the dropped fraction.
        # Numerator uses ``effective_mask`` (== response_mask × sample_mask)
        # so dropped samples contribute zero — using ``response_mask``
        # alone here would double-count (per_token_objective is already
        # zeroed for dropped samples, but using the right mask keeps the
        # loss-magnitude / metric semantics consistent).
        if sample_mask_b is None:
            n_kept = per_token_objective.shape[0]
        else:
            n_kept = max(1.0, float(sample_mask_b.sum().detach()))
        per_sample_sum = (per_token_objective * effective_mask).sum(dim=1)
        policy_loss = -per_sample_sum.sum() / n_kept
    elif agg_mode == "seq-mean-token-sum":
        # Sum within sequence, mean across sequences. Same as DAPO's
        # token-level but available for non-DAPO flavors when the user
        # wants long-response-favoring weighting.
        if sample_mask_b is None:
            n_kept = per_token_objective.shape[0]
        else:
            n_kept = max(1.0, float(sample_mask_b.sum().detach()))
        per_sample_sum = (per_token_objective * effective_mask).sum(dim=1)
        policy_loss = -per_sample_sum.sum() / n_kept
    elif agg_mode == "seq-mean-token-mean":
        # Mean within sequence, mean across sequences. Length-balanced.
        per_sample_lens = effective_mask.sum(dim=1).clamp(min=1.0)
        per_sample_mean = (per_token_objective * effective_mask).sum(dim=1) / per_sample_lens
        # Active samples = those with non-zero kept tokens.
        active = (effective_mask.sum(dim=1) > 0).float()
        n_active = active.sum().clamp(min=1.0)
        policy_loss = -(per_sample_mean * active).sum() / n_active
    elif agg_mode == "seq-mean-token-sum-norm":
        # Sum within sequence, divide by a fixed horizon, mean across
        # sequences. The horizon defaults to the response_mask's tensor
        # width (the padded T) so loss scale is invariant to the actual
        # response length distribution. Use this when comparing sweeps
        # with different ``max_response_tokens`` values.
        if sample_mask_b is None:
            n_kept = per_token_objective.shape[0]
        else:
            n_kept = max(1.0, float(sample_mask_b.sum().detach()))
        horizon = float(effective_mask.shape[1])
        per_sample_sum = (per_token_objective * effective_mask).sum(dim=1)
        policy_loss = -per_sample_sum.sum() / (n_kept * horizon)
    else:
        # Default: token-mean over kept response tokens. Both numerator
        # and denominator use ``effective_mask`` so OPSM-dropped tokens
        # contribute neither to the loss nor to the average — otherwise
        # kept-sample loss is inflated by 1/(1-dropped_frac).
        mask_sum = effective_mask.sum().clamp(min=1.0)
        policy_loss = -(per_token_objective * effective_mask).sum() / mask_sum

    loss = policy_loss

    # ---- metrics ---------------------------------------------------------
    n_kept_tokens = float(effective_mask.sum().detach())
    # When every sample was OPSM-dropped the "mean over kept tokens"
    # metrics have no meaningful value — emit NaN so downstream plots /
    # alerts show a gap instead of a misleading zero.
    if n_kept_tokens == 0:
        metrics: dict[str, float] = {
            "policy_loss": float(policy_loss.detach()),
            "mean_ratio": float("nan"),
            "mean_advantage": float("nan"),
            "clip_frac": float("nan"),
            "response_tokens": 0.0,
            "dropped_sample_frac": dropped_sample_frac,
        }
    else:
        mask_sum_detached = effective_mask.sum().detach()
        metrics = {
            "policy_loss": float(policy_loss.detach()),
            # All averaged over KEPT response tokens only. "Kept" = in
            # response AND not OPSM-dropped.
            "mean_ratio": float((ratio * effective_mask).sum().detach() / mask_sum_detached),
            "mean_advantage": float((advantages_bt * effective_mask).sum().detach() / mask_sum_detached),
            "clip_frac": float((clipped * effective_mask).sum().detach() / mask_sum_detached),
            "response_tokens": n_kept_tokens,
            "dropped_sample_frac": dropped_sample_frac,
        }
        # Also expose the EFFECTIVE ratio that actually gates the
        # gradient. For ``is_correction in {none, tis, opsm}`` this
        # equals ``mean_ratio``; for GSPO it's the per-sequence
        # geometric ratio (often very different from per-token); for
        # ICEPOP this is BEFORE the post-mask zeroing — pair with
        # ``clip_frac`` to see the gating effect. The metric reflects
        # what actually multiplies advantages.
        metrics["effective_mean_ratio"] = float(
            (effective_ratio.detach() * effective_mask).sum() / mask_sum_detached
        )

    # ---- KL penalty ------------------------------------------------------
    # We compute and emit ``mean_kl`` whenever a reference is provided,
    # even if ``kl_coef == 0``. The adaptive KL controller starts at 0 and
    # ramps up only after observing ``mean_kl > target``; gating metric
    # emission on ``kl_coef > 0`` would starve the controller (it would
    # always read mean_kl=0 from metrics, never escape the zero trap, and
    # silently behave like a fixed-zero coef forever). Gradient
    # contribution is still gated on coef > 0 — a zero coef contributes
    # nothing to the loss.
    if reference_logprobs is not None:
        if reference_logprobs.shape != policy_logprobs.shape:
            raise ConfigError(
                f"unified_pg_loss: reference_logprobs {tuple(reference_logprobs.shape)} "
                f"!= policy_logprobs {tuple(policy_logprobs.shape)}."
            )
        # Optional IS-correction: K3 expectation converges to
        # KL(π_θ || π_ref) only under x ~ π_θ; rollout samples come
        # from π_old. Reweighting by ``π_θ/π_old = exp(policy - old)
        # = ratio`` makes the estimator unbiased.
        # Symmetric clamp [0.1, 5.0] — single-sided ``max=5.0`` lets
        # tiny ratios (e.g. 1e-6 on a heavily off-policy token) zero
        # the KL contribution at exactly the tokens where drift is
        # severe. The adaptive controller would then under-observe KL
        # and never ramp coef. Detach so the policy can't game the
        # IS weight.
        if getattr(config, "kl_unbiased", False):
            kl_is_ratio = ratio.detach().clamp(min=0.1, max=5.0)
        else:
            kl_is_ratio = None
        kl_per_token = compute_kl(
            policy_logprobs, reference_logprobs,
            estimator=config.kl_type,
            importance_ratio=kl_is_ratio,
        )
        # KL uses effective_mask so OPSM-dropped samples contribute neither
        # to numerator nor denominator. When everything is dropped we
        # clamp to 1.0 to avoid 0/0; the resulting kl_loss is 0 which
        # adds no gradient.
        kl_denom = effective_mask.sum().clamp(min=1.0).detach()
        kl_loss = (kl_per_token * effective_mask).sum() / kl_denom
        # KL applied loss-side only. Reward-side KL would require a
        # caller that subtracts kl_coef * per-step-kl from rewards
        # before computing advantages; that path needs a value head +
        # GAE to be meaningful (Phase 2). Removing the flag avoids a
        # footgun where setting it would silently disable KL with no
        # compensation.
        if config.kl_coef > 0:
            loss = loss + config.kl_coef * kl_loss
        metrics["kl_loss"] = float(kl_loss.detach())
        metrics["mean_kl"] = metrics["kl_loss"]
        # Two complementary diagnostics:
        #   - ``mean_logp_abs_diff``: mean(|logp_ref − logp_policy|).
        #     Symmetric L1 over log-probs. Cheap, monotonic in drift,
        #     and not bounded by the K3 clamp. Useful for "is policy
        #     drifting at all" — but it's NOT a KL estimate.
        #   - ``mean_kl_unclamped``: K3 estimator without the |diff|≤20
        #     clamp. This is what users want when investigating "is
        #     mean_kl flat at 10 because of the clamp or because that's
        #     the real value?". Costs one extra exp + sub.
        with torch.no_grad():
            raw_diff = reference_logprobs.detach() - policy_logprobs.detach()
            l1_drift = (raw_diff.abs() * effective_mask).sum() / kl_denom
            metrics["mean_logp_abs_diff"] = float(l1_drift)
            unclamped_k3 = (raw_diff.exp() - raw_diff - 1.0)
            mean_kl_unclamped = (unclamped_k3 * effective_mask).sum() / kl_denom
            metrics["mean_kl_unclamped"] = float(mean_kl_unclamped)

    return LossOutput(loss=loss, metrics=metrics)
