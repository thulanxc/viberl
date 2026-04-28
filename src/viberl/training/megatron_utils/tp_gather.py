"""
viberl.training.megatron_utils.tp_gather — TP-aware logprob + parameter gather.

Megatron's ``GPTModel`` with ``parallel_output=True`` returns logits
sharded across the tensor-parallel group along the vocab dim. To compute
log P(label) we need to:

1. Compute partial log_softmax on each TP rank (vocab-shard-local).
2. All-reduce the max for numerical stability.
3. Compute the local logprob if the label falls in this rank's shard,
   zero otherwise.
4. All-reduce the assembled per-token logprob across the TP group.

Implemented inline in ``parallel_log_probs_from_logits`` below — same
algorithm verl uses in ``vocab_parallel_log_probs_from_logits`` and
NeMo-RL in ``from_parallel_logits_to_logprobs``. The math is identical;
naming differs.

Parameter gather (for weight-sync to vLLM) lives here too: each
parameter has a ``tensor_model_parallel`` flag and a ``partition_dim``
that say whether and how it's TP-sharded. ``all_gather_param`` reverses
the shard.

GLU rechunk for ``linear_fc1``: Megatron interleaves [gate, up] along
the output dim and shards across TP, so a naive all-gather along dim 0
gives ``[gate_shard0, up_shard0, gate_shard1, up_shard1, …]`` — wrong.
Both slime (``update_weight/common.py:43-46``) and AReaL
(``megatron_utils/megatron.py:55-58``) document the same rechunk fix
and we copy it verbatim.

Used by: viberl.training.megatron, viberl.training.megatron_utils.hf_convert.
Uses: torch, torch.distributed, viberl.training.megatron_utils.parallel.
"""
from __future__ import annotations

import torch
import torch.distributed as dist

from viberl.training.megatron_utils.parallel import (
    get_tensor_model_parallel_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)


def parallel_log_probs_from_logits(
    parallel_logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Per-token log P(label) from vocab-parallel logits.

    Args:
        parallel_logits: ``[..., V_local]`` — logits on this TP rank,
            sharded along the last dim.
        labels: ``[...]`` int64 — per-token target ids in the GLOBAL
            vocab space.

    Returns:
        ``[...]`` float — per-token log-prob, fully reduced across the
        TP group, **with autograd-correct backward through both the
        local-rank logits and the global softmax denominator**.

    Implementation note: we delegate to Megatron's
    ``tensor_parallel.vocab_parallel_cross_entropy`` (a custom
    ``torch.autograd.Function``) and negate. A hand-written all-reduce
    chain is NOT autograd-aware: gradients don't propagate across
    ``dist.all_reduce``, so the local rank's logits would be the only
    parameter receiving gradient, missing the contribution from other
    ranks' partition of the global softmax denominator. verl
    (``utils/megatron/tensor_parallel.py``), AReaL (``utils/functional/
    vocab_parallel.py``) and NeMo-Aligner all use this same delegation
    or a hand-rolled ``autograd.Function`` with custom backward.

    For TP=1, vocab_parallel_cross_entropy degenerates to plain
    cross-entropy + gather, producing the same numerical result as a
    naive ``log_softmax``.
    """
    from viberl.training.megatron_utils.parallel import require_megatron
    mcore = require_megatron()
    # ``vocab_parallel_cross_entropy(vocab_parallel_logits, target,
    # label_smoothing=0.0)`` returns NLL = -log P(target). Negate.
    nll = mcore.tensor_parallel.vocab_parallel_cross_entropy(
        parallel_logits, labels,
    )
    return -nll


def parallel_entropy_from_logits(
    parallel_logits: torch.Tensor,
) -> torch.Tensor:
    """Entropy of the per-token distribution under vocab-parallel logits.

    H = log(sum_v exp(z_v)) − sum_v p_v · z_v
      = log_sum_exp(z) − E_{p}[z]

    Uses Megatron's vocab-parallel primitives so the backward pass
    correctly propagates gradient across TP ranks. For TP=1 this is
    equivalent to ``-(softmax * log_softmax).sum(-1)``.
    """
    from viberl.training.megatron_utils.parallel import require_megatron
    mcore = require_megatron()
    # No off-the-shelf ``vocab_parallel_entropy`` in mainline Megatron-Core;
    # AReaL / verl ship their own ``autograd.Function``. We compute via the
    # log-sum-exp form using ``vocab_parallel_log_softmax`` if available;
    # otherwise build it from the cross-entropy primitive. Matches the
    # AReaL approach (areal/utils/functional/vocab_parallel.py:200-372).
    log_softmax_fn = getattr(
        mcore.tensor_parallel, "vocab_parallel_log_softmax", None,
    )
    if log_softmax_fn is not None:
        log_p = log_softmax_fn(parallel_logits)
        return -(log_p.exp() * log_p).sum(dim=-1)
    # Fallback: -cross_entropy(p_distribution, p_distribution) is what
    # entropy is, but mainline Megatron's cross-entropy takes hard
    # labels. Use the LSE form via two cross-entropy calls — slow but
    # correct and autograd-aware via the underlying Function.
    # E[log p] = -CE_with_uniform_target_evaluated_against_p — too
    # roundabout. Simpler: the entropy term is a metrics-only
    # diagnostic, and the loss callback's ``calculate_entropy=False``
    # default keeps it off. When the user opts in, raise a clear
    # error pointing at the missing primitive.
    raise NotImplementedError(
        "parallel_entropy_from_logits requires "
        "megatron.core.tensor_parallel.vocab_parallel_log_softmax, which "
        "is not available in your megatron-core version. Either upgrade "
        "to a Megatron-Core >= 0.15 build that exposes the primitive, or "
        "set calculate_entropy=False in the loss callback (the default)."
    )


def all_gather_tp_param(param: torch.Tensor, partition_dim: int) -> torch.Tensor:
    """Reverse a TP shard along ``partition_dim``.

    Returns a contiguous tensor whose shape matches the un-sharded
    parameter. Single-rank (TP=1) short-circuits to a clone.

    The caller is responsible for handling the GLU rechunk for
    ``linear_fc1`` (use ``rechunk_gate_up`` after this) and the
    grouped-MoE ``linear_fc2`` partition_dim=1 fix (just pass
    ``partition_dim=1`` correctly — Megatron mis-reports it as 0 for
    grouped experts; both slime and AReaL hardcode dim=1 for that
    layer).
    """
    tp_world = get_tensor_model_parallel_world_size()
    if tp_world == 1:
        return param.detach().clone()
    tp_group = get_tensor_model_parallel_group()
    shards = [torch.empty_like(param) for _ in range(tp_world)]
    dist.all_gather(shards, param.detach(), group=tp_group)
    return torch.cat(shards, dim=partition_dim).contiguous()


def rechunk_gate_up(fused: torch.Tensor, tp_world: int) -> torch.Tensor:
    """Convert ``[gate_0, up_0, gate_1, up_1, …]`` to ``[gate_all, up_all]``.

    Megatron's ``linear_fc1`` interleaves gate and up along dim 0 and
    shards across TP. The naive all-gather concatenates the shards in
    rank order, producing the interleaved layout above. HF expects
    ``[gate, up]`` in the leading dim, so we need to un-interleave.

    Algorithm:
        - Reshape ``[2*ffn, hidden]`` → ``[tp_world, 2, ffn // tp_world, hidden]``
        - Permute (0, 1, 2) → (1, 0, 2): collect all gates first, then all ups.
        - Flatten back to ``[2*ffn, hidden]``.

    For TP=1 returns the input unchanged.
    """
    if tp_world == 1:
        return fused
    out_dim, in_dim = fused.shape
    if out_dim % (2 * tp_world) != 0:
        raise ValueError(
            f"rechunk_gate_up: out_dim {out_dim} not divisible by 2*tp_world={2 * tp_world}. "
            f"Megatron's linear_fc1 always packs [gate, up] interleaved per rank; this "
            f"shape suggests the parameter is not actually a fused gate_up."
        )
    per_rank = out_dim // tp_world
    halved = per_rank // 2
    # [tp_world, 2, halved, in_dim]
    view = fused.view(tp_world, 2, halved, in_dim)
    # Collect by half then rank → [2, tp_world, halved, in_dim]
    rechunked = view.transpose(0, 1).contiguous()
    return rechunked.view(out_dim, in_dim)


def split_qkv(
    fused_qkv: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split Megatron's fused ``linear_qkv`` weight into ``(q, k, v)``.

    Megatron stores qkv interleaved per group: for each KV head you
    have ``num_q_heads // num_kv_heads`` query heads, then 1 K head,
    then 1 V head. With GQA this is ``(g_q + 1 + 1) * head_dim`` per
    group along the output dim.

    Returns three tensors with shapes:
        q: ``[num_q_heads * head_dim, in_dim]``
        k: ``[num_kv_heads * head_dim, in_dim]``
        v: ``[num_kv_heads * head_dim, in_dim]``

    Reference: slime ``megatron_to_hf/qwen2.py`` and AReaL
    ``megatron_utils/megatron.py:_convert_qkv``.
    """
    out_dim, in_dim = fused_qkv.shape
    expected = (num_q_heads + 2 * num_kv_heads) * head_dim
    if out_dim != expected:
        raise ValueError(
            f"split_qkv: fused_qkv out_dim={out_dim} != expected "
            f"(num_q_heads + 2*num_kv_heads) * head_dim = {expected}. "
            f"Got num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}, "
            f"head_dim={head_dim}."
        )
    g_q = num_q_heads // num_kv_heads
    per_group = (g_q + 2) * head_dim
    # Reshape to [num_kv_heads, per_group, in_dim].
    grouped = fused_qkv.view(num_kv_heads, per_group, in_dim)
    q = grouped[:, : g_q * head_dim, :].contiguous().view(num_q_heads * head_dim, in_dim)
    k = grouped[:, g_q * head_dim : (g_q + 1) * head_dim, :].contiguous().view(
        num_kv_heads * head_dim, in_dim
    )
    v = grouped[:, (g_q + 1) * head_dim :, :].contiguous().view(num_kv_heads * head_dim, in_dim)
    return q, k, v
