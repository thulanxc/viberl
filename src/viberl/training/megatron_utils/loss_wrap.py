"""
viberl.training.megatron_utils.loss_wrap — wrap unified_pg_loss for Megatron.

Megatron's ``forward_backward_func`` schedule expects each microbatch
forward to return ``(output_tensor, loss_callback)``, where
``loss_callback(output_tensor) → (loss, metrics_dict)``. Megatron then
scales the loss internally before ``.backward()`` — and which scaling
it applies depends on the ``calculate_per_token_loss`` flag on the
``TransformerConfig``:

- ``calculate_per_token_loss=False`` (default): Megatron divides the
  loss by ``num_microbatches``. Standard "average across microbatches"
  semantics.
- ``calculate_per_token_loss=True``: Megatron multiplies the loss by
  ``cp_size / num_microbatches``. The intent is "you give me a
  per-token sum; I'll average across micro-batches and account for
  context-parallel slicing".

NeMo-RL forces ``calculate_per_token_loss=True`` and counter-scales
the loss inside its ``LossPostProcessor``: multiply by
``num_microbatches / cp_size`` so the user-facing loss is unmodified.
We follow the same pattern — it's the cleanest because user code
(``unified_pg_loss``) returns the loss it wants to optimize without
needing to know how many microbatches Megatron will run.

Two correctness safeguards copied from slime / AReaL:

1. **CP zero-loss safeguard**: when a microbatch has zero loss-mask
   tokens (rare but happens with very small batches + CP > 1), the
   user loss can be a constant 0 disconnected from the autograd
   graph. This deadlocks the CP-gather backward pass on other ranks
   that DO have loss-contributing tokens. Add ``loss + 0 * logits.sum()``
   to keep the graph traversal alive on every rank — slime
   ``loss.py:1183-1188``, AReaL ``engine.py:1756``.

2. **Detach metrics**: ``unified_pg_loss`` returns ``metrics: dict[str, float]``
   already, so detach is automatic. We just need to forward them through
   Megatron's expected ``(loss, metrics_dict)`` shape.

Used by: viberl.training.megatron.MegatronBackend.forward_backward.
Uses: torch, viberl.training.losses.unified_pg_loss.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from viberl.core.config import LossConfig
from viberl.training.backend import LossOutput
from viberl.training.losses import unified_pg_loss
from viberl.training.megatron_utils.tp_gather import (
    parallel_entropy_from_logits,
    parallel_log_probs_from_logits,
)


@dataclass
class MicrobatchInputs:
    """Per-microbatch tensors flowing into the loss callback.

    Constructed by ``MegatronBackend._prepare_microbatch`` and stashed on
    the data iterator that ``forward_backward_func`` consumes. The names
    mirror the keys ``unified_pg_loss`` reads.

    Shapes:
        input_ids:      [B, T]  token ids (prompt + response)
        labels:         [B, T-1] left-shifted target token ids
        response_mask:  [B, T-1] 1 where label is a response token, 0 else
        old_logprobs:   [B, T-1] π_old per-token logprobs
        advantages:     [B] sample-level advantages (broadcast in loss)
        ref_logprobs:   [B, T-1] | None — reference policy logprobs for KL
        infer_logprobs: [B, T-1] | None — inference-engine bf16 stamp
        model_versions: list[str] | None — for OPSM staleness; None if not OPSM
        version_index:  dict[str,int] | None — buffer's authoritative ordering
    """

    input_ids: torch.Tensor
    labels: torch.Tensor
    response_mask: torch.Tensor
    old_logprobs: torch.Tensor
    advantages: torch.Tensor
    ref_logprobs: torch.Tensor | None = None
    infer_logprobs: torch.Tensor | None = None
    model_versions: list[str] | None = None
    version_index: dict[str, int] | None = None


def make_loss_callback(
    inputs: MicrobatchInputs,
    *,
    loss_config: LossConfig,
    runtime_kl_coef: float | None,
    num_microbatches: int,
    context_parallel_size: int = 1,
    calculate_entropy: bool = False,
    counter_scale_megatron: bool = True,
) -> Callable[[torch.Tensor], tuple[torch.Tensor, dict[str, float]]]:
    """Build the per-microbatch loss callback for Megatron's schedule.

    Args:
        inputs: per-microbatch tensors (see ``MicrobatchInputs``).
        loss_config: viberl ``LossConfig`` (flavor, IS correction, KL knobs).
        runtime_kl_coef: trainer-supplied override for ``loss_config.kl_coef``
            from the adaptive controller. None → use loss_config unchanged.
        num_microbatches: how many microbatches the schedule will run.
            Used for the counter-scale below.
        context_parallel_size: CP world size. v1 backend forces this to 1
            but the parameter is here so the same wrapper covers Phase 2.
        calculate_entropy: whether to compute the entropy term for
            metrics. Adds one extra all-reduce; off by default.
        counter_scale_megatron: when True (the default), counter-scale
            the returned loss by ``num_microbatches / context_parallel_size``
            to neutralize Megatron's internal per-microbatch averaging
            (with ``calculate_per_token_loss=True``). Set False if you
            already handle this elsewhere.

    Returns a closure ``loss_fn(parallel_logits) → (loss, metrics_dict)``
    with the signature Megatron's schedule expects.
    """
    # Effective KL coef: adaptive controller overrides loss_config when set.
    effective_kl_coef = (
        runtime_kl_coef if runtime_kl_coef is not None else loss_config.kl_coef
    )

    def _loss_fn(parallel_logits: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        # parallel_logits: [B, T, V_local] (vocab-parallel from GPTModel
        # with parallel_output=True). Megatron's schedule passes it
        # straight from forward_step.

        # Drop the last position so logits and labels align: position i
        # predicts token i+1. Megatron's GPTModel emits a logit per
        # input position; we shifted labels in MicrobatchInputs already
        # but shape may be [B, T] vs [B, T-1] — slice to match.
        if parallel_logits.shape[1] != inputs.labels.shape[1]:
            parallel_logits = parallel_logits[:, : inputs.labels.shape[1], :]

        # Per-token logprob under current policy, TP-gathered.
        policy_logprobs = parallel_log_probs_from_logits(
            parallel_logits, inputs.labels,
        )  # [B, T-1]

        # Entropy is opt-in because each call adds 2 all-reduces over
        # the TP group.
        entropy = (
            parallel_entropy_from_logits(parallel_logits)
            if calculate_entropy else None
        )

        # Build a config-with-runtime-kl override. ``LossConfig`` is
        # frozen so use ``model_copy``.
        effective_cfg = (
            loss_config.model_copy(update={"kl_coef": effective_kl_coef})
            if effective_kl_coef != loss_config.kl_coef
            else loss_config
        )

        # ``unified_pg_loss`` accepts advantages as either [B] (sample-
        # level) or [B, T] (per-token). Pass through; the loss broadcasts
        # internally.
        out: LossOutput = unified_pg_loss(
            policy_logprobs=policy_logprobs,
            old_logprobs=inputs.old_logprobs,
            advantages=inputs.advantages,
            response_mask=inputs.response_mask,
            config=effective_cfg,
            reference_logprobs=inputs.ref_logprobs,
            sample_mask_b=None,  # OPSM mask is computed by the caller and pre-applied
        )

        loss = out.loss
        metrics = dict(out.metrics)

        if entropy is not None and inputs.response_mask.any():
            # Mean entropy over kept tokens (response only).
            mask_sum = inputs.response_mask.sum().clamp(min=1.0)
            mean_entropy = (entropy * inputs.response_mask).sum() / mask_sum
            metrics["mean_entropy"] = float(mean_entropy.detach())

        # CP zero-loss safeguard. When the microbatch has no
        # loss-contributing tokens, the loss above is connected to the
        # autograd graph only through ``response_mask`` (zeros). Other
        # CP ranks may have non-zero loss, and their CP-gather backward
        # waits for our reduce-scatter — which never fires unless we
        # touch ``parallel_logits``. Adding ``+ 0 * logits.sum()``
        # guarantees the graph traversal regardless of mask content.
        # CP=1 is also covered (the term is exactly zero). Slime calls
        # this out at loss.py:1183-1188; AReaL at engine.py:1756.
        loss = loss + 0.0 * parallel_logits.sum()

        # Megatron counter-scale. With ``calculate_per_token_loss=True``,
        # the schedule applies ``loss * cp_size / num_microbatches``
        # before backward. Multiplying here by the inverse keeps the
        # user-visible loss invariant. NeMo-RL train.py:432-442.
        if counter_scale_megatron and num_microbatches > 1:
            scale = float(num_microbatches) / float(max(1, context_parallel_size))
            loss = loss * scale

        return loss, metrics

    return _loss_fn
