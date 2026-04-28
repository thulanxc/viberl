"""
tests/test_megatron_backend.py — CPU-runnable tests for the Megatron backend.

The full backend can only run on a CUDA host with megatron-core +
mbridge installed; that's the @pytest.mark.gpu surface. What CAN be
exercised on CPU + macOS:

1. Config validation: PP/CP/EP > 1 → ConfigError; LoRA + Megatron →
   BackendError at construction time.
2. Cross-config warnings: backend != megatron + non-default megatron_*
   fields → UserWarning.
3. Loss-wrap counter-scaling math: ``make_loss_callback`` with a
   stub-logits tensor must multiply the loss by ``num_microbatches``
   when ``counter_scale_megatron=True``.
4. TP-gather correctness for TP=1 (degenerates to plain log_softmax).
5. GLU rechunk algorithm (numpy-level test, no Megatron).
6. QKV split with GQA shapes.
7. Module-level imports succeed without megatron-core present (lazy
   import discipline).

The full forward/backward + weight-export roundtrip is tested under
``@pytest.mark.gpu`` and skipped here.
"""
from __future__ import annotations

import warnings

import pytest


# ---------------------------------------------------------------------------
# Lazy-import discipline: package import must not require megatron-core.
# ---------------------------------------------------------------------------

def test_megatron_module_imports_without_megatron_core() -> None:
    """``viberl.training.megatron`` and helpers must import on a box with no
    megatron-core. A failure here indicates we accidentally added a
    top-level ``import megatron``.
    """
    import importlib

    # The main module + every helper.
    for path in [
        "viberl.training.megatron",
        "viberl.training.megatron_utils",
        "viberl.training.megatron_utils.parallel",
        "viberl.training.megatron_utils.tp_gather",
        "viberl.training.megatron_utils.hf_convert",
        "viberl.training.megatron_utils.loss_wrap",
    ]:
        # If this raises, we eagerly imported megatron somewhere.
        importlib.import_module(path)


def test_require_megatron_raises_clear_error_when_missing() -> None:
    """``require_megatron()`` must raise BackendError (not ImportError)
    with an actionable hint."""
    from viberl.core.errors import BackendError
    from viberl.training.megatron_utils.parallel import require_megatron

    try:
        import megatron.core  # noqa: F401
        pytest.skip("megatron-core is installed; require_megatron returns it.")
    except ImportError:
        pass

    with pytest.raises(BackendError) as exc:
        require_megatron()
    msg = str(exc.value)
    assert "megatron-core is not installed" in msg
    assert "pip install" in msg


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

def _valid_base() -> dict:
    from viberl.core.config import EnvConfig, ModelConfig
    return {
        "model": ModelConfig(name="mock"),
        "env": EnvConfig(name="mock"),
    }


def test_config_pp_gt_1_with_megatron_rejects() -> None:
    from viberl.core.config import TrainingConfig, ViberlConfig
    from viberl.core.errors import ConfigError
    with pytest.raises(ConfigError) as exc:
        ViberlConfig(
            **_valid_base(),
            training=TrainingConfig(
                backend="megatron",
                num_gpus=2,
                megatron_pipeline_model_parallel_size=2,
            ),
        )
    assert "megatron_pipeline_model_parallel_size" in str(exc.value)


def test_config_cp_gt_1_with_megatron_rejects() -> None:
    from viberl.core.config import TrainingConfig, ViberlConfig
    from viberl.core.errors import ConfigError
    with pytest.raises(ConfigError) as exc:
        ViberlConfig(
            **_valid_base(),
            training=TrainingConfig(
                backend="megatron",
                num_gpus=2,
                megatron_context_parallel_size=2,
            ),
        )
    assert "megatron_context_parallel_size" in str(exc.value)


def test_config_ep_gt_1_with_megatron_rejects() -> None:
    from viberl.core.config import TrainingConfig, ViberlConfig
    from viberl.core.errors import ConfigError
    with pytest.raises(ConfigError) as exc:
        ViberlConfig(
            **_valid_base(),
            training=TrainingConfig(
                backend="megatron",
                num_gpus=2,
                megatron_expert_model_parallel_size=2,
            ),
        )
    assert "megatron_expert_model_parallel_size" in str(exc.value)


def test_config_tp_exceeds_num_gpus_rejects() -> None:
    from viberl.core.config import TrainingConfig, ViberlConfig
    from viberl.core.errors import ConfigError
    with pytest.raises(ConfigError) as exc:
        ViberlConfig(
            **_valid_base(),
            training=TrainingConfig(
                backend="megatron",
                num_gpus=2,
                megatron_tensor_model_parallel_size=4,
            ),
        )
    assert "exceeds" in str(exc.value)


def test_config_megatron_fields_with_fsdp2_warns() -> None:
    from viberl.core.config import TrainingConfig, ViberlConfig
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ViberlConfig(
            **_valid_base(),
            training=TrainingConfig(
                backend="fsdp2",
                num_gpus=2,
                megatron_tensor_model_parallel_size=2,
            ),
        )
    msgs = [str(w.message) for w in caught]
    assert any("megatron_*" in m for m in msgs)


def test_config_valid_megatron_tp_only_succeeds() -> None:
    from viberl.core.config import TrainingConfig, ViberlConfig
    cfg = ViberlConfig(
        **_valid_base(),
        training=TrainingConfig(
            backend="megatron",
            num_gpus=2,
            megatron_tensor_model_parallel_size=2,
        ),
    )
    assert cfg.training.backend == "megatron"
    assert cfg.training.megatron_tensor_model_parallel_size == 2


# ---------------------------------------------------------------------------
# Backend construction guards (LoRA + Megatron incompatibility, etc.)
# ---------------------------------------------------------------------------

def test_backend_rejects_lora_at_construction() -> None:
    """MegatronBackend v1 doesn't support LoRA; must fail loudly."""
    from viberl.core.config import (
        InferenceConfig, LossConfig, ModelConfig, TrainingConfig,
    )
    from viberl.core.errors import BackendError
    from viberl.training.megatron import MegatronBackend

    # Use mock model so the early validation triggers before we try to
    # connect to torch.distributed / build a real model.
    model_cfg = ModelConfig(name="mock")
    train_cfg = TrainingConfig(
        backend="megatron", lora_enabled=True, num_gpus=1,
    )
    loss_cfg = LossConfig()
    infer_cfg = InferenceConfig(engine="mock", weight_sync="mock")

    with pytest.raises(BackendError) as exc:
        MegatronBackend(
            model_config=model_cfg,
            training_config=train_cfg,
            loss_config=loss_cfg,
            inference_config=infer_cfg,
        )
    assert "LoRA" in str(exc.value)


# ---------------------------------------------------------------------------
# tp_gather: math (TP=1 path only — degenerate but exercises the algorithm)
# ---------------------------------------------------------------------------

def test_parallel_log_probs_tp1_matches_plain_log_softmax() -> None:
    """TP=1 reduces to standard log_softmax + gather. Compare numerically."""
    torch = pytest.importorskip("torch")
    # Bring up a single-rank distributed group + Megatron parallel state
    # so the TP-gather helpers can read ``world_size=1``.
    pytest.importorskip("megatron.core", reason="needs megatron-core")
    from viberl.training.megatron_utils.parallel import (
        destroy_megatron_parallel,
        init_distributed_if_needed,
        init_megatron_parallel,
    )
    from viberl.training.megatron_utils.tp_gather import (
        parallel_log_probs_from_logits,
    )

    init_distributed_if_needed()
    init_megatron_parallel(tensor_model_parallel_size=1)
    try:
        torch.manual_seed(0)
        logits = torch.randn(2, 5, 32)
        labels = torch.randint(0, 32, (2, 5))
        got = parallel_log_probs_from_logits(logits, labels)
        # Reference: plain log_softmax + gather.
        ref = torch.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        assert torch.allclose(got, ref, atol=1e-5)
    finally:
        destroy_megatron_parallel()


# ---------------------------------------------------------------------------
# GLU rechunk: pure-tensor test, no Megatron
# ---------------------------------------------------------------------------

def test_rechunk_gate_up_unsmears_tp_shards() -> None:
    """``rechunk_gate_up`` must convert ``[g0, u0, g1, u1]`` to ``[g_all, u_all]``."""
    torch = pytest.importorskip("torch")
    from viberl.training.megatron_utils.tp_gather import rechunk_gate_up

    # Construct a synthetic fused tensor that simulates TP=2 all-gather
    # output: rank-0 had (gate0, up0), rank-1 had (gate1, up1), and
    # cat-along-dim-0 produced [g0, u0, g1, u1].
    in_dim = 4
    halved = 3
    g0 = torch.full((halved, in_dim), 1.0)
    u0 = torch.full((halved, in_dim), 2.0)
    g1 = torch.full((halved, in_dim), 3.0)
    u1 = torch.full((halved, in_dim), 4.0)
    fused = torch.cat([g0, u0, g1, u1], dim=0)  # [12, 4]
    out = rechunk_gate_up(fused, tp_world=2)
    # Expected: [g0, g1, u0, u1] — all gates first, then all ups.
    expected = torch.cat([g0, g1, u0, u1], dim=0)
    assert torch.equal(out, expected)


def test_rechunk_gate_up_tp1_passthrough() -> None:
    """TP=1 should return the input unchanged."""
    torch = pytest.importorskip("torch")
    from viberl.training.megatron_utils.tp_gather import rechunk_gate_up
    fused = torch.randn(8, 4)
    out = rechunk_gate_up(fused, tp_world=1)
    assert torch.equal(out, fused)


# ---------------------------------------------------------------------------
# QKV split: GQA shape correctness
# ---------------------------------------------------------------------------

def test_split_qkv_gqa_shapes() -> None:
    torch = pytest.importorskip("torch")
    from viberl.training.megatron_utils.tp_gather import split_qkv

    head_dim = 4
    num_q_heads = 8
    num_kv_heads = 2
    in_dim = 16
    g_q = num_q_heads // num_kv_heads
    out_dim = (num_q_heads + 2 * num_kv_heads) * head_dim
    fused = torch.arange(out_dim * in_dim, dtype=torch.float32).view(out_dim, in_dim)
    q, k, v = split_qkv(
        fused,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    assert q.shape == (num_q_heads * head_dim, in_dim)
    assert k.shape == (num_kv_heads * head_dim, in_dim)
    assert v.shape == (num_kv_heads * head_dim, in_dim)
    # Sanity: reassembling in Megatron's interleaved layout reproduces
    # ``fused``.
    grouped_q = q.view(num_kv_heads, g_q * head_dim, in_dim)
    grouped_k = k.view(num_kv_heads, head_dim, in_dim)
    grouped_v = v.view(num_kv_heads, head_dim, in_dim)
    reassembled = torch.cat([grouped_q, grouped_k, grouped_v], dim=1).view(out_dim, in_dim)
    assert torch.equal(reassembled, fused)


def test_split_qkv_wrong_shape_raises() -> None:
    torch = pytest.importorskip("torch")
    from viberl.training.megatron_utils.tp_gather import split_qkv
    fused = torch.zeros(7, 4)  # not a valid (q + 2kv) * head_dim
    with pytest.raises(ValueError) as exc:
        split_qkv(fused, num_q_heads=8, num_kv_heads=2, head_dim=4)
    assert "expected" in str(exc.value)


# ---------------------------------------------------------------------------
# loss_wrap: counter-scale math (TP=1, mock logits)
# ---------------------------------------------------------------------------

def test_loss_callback_counter_scale_multiplies_by_num_microbatches() -> None:
    """When ``counter_scale_megatron=True``, the callback should
    multiply the loss by ``num_microbatches`` (cp=1) so Megatron's
    internal divide cancels.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.core", reason="needs megatron-core for tp_gather")
    from viberl.core.config import LossConfig
    from viberl.training.megatron_utils.loss_wrap import (
        MicrobatchInputs,
        make_loss_callback,
    )
    from viberl.training.megatron_utils.parallel import (
        destroy_megatron_parallel,
        init_distributed_if_needed,
        init_megatron_parallel,
    )

    init_distributed_if_needed()
    init_megatron_parallel(tensor_model_parallel_size=1)
    try:
        torch.manual_seed(0)
        B, T, V = 2, 5, 16  # noqa: N806
        logits = torch.randn(B, T, V, requires_grad=True)
        labels = torch.randint(0, V, (B, T))
        old_lp = torch.zeros(B, T)
        mask = torch.ones(B, T)
        adv = torch.tensor([1.0, 1.0])

        inputs = MicrobatchInputs(
            input_ids=labels,  # input/label aliasing OK for test
            labels=labels,
            response_mask=mask,
            old_logprobs=old_lp,
            advantages=adv,
        )
        cfg = LossConfig(flavor="grpo", is_correction="none", clip_ratio=0.0, kl_coef=0.0)

        # 1 microbatch — counter-scale is no-op.
        cb_one = make_loss_callback(
            inputs=inputs, loss_config=cfg, runtime_kl_coef=None,
            num_microbatches=1, context_parallel_size=1,
            counter_scale_megatron=True,
        )
        loss_one, _ = cb_one(logits)

        # 4 microbatches — loss should be 4× the scale-1 case.
        cb_four = make_loss_callback(
            inputs=inputs, loss_config=cfg, runtime_kl_coef=None,
            num_microbatches=4, context_parallel_size=1,
            counter_scale_megatron=True,
        )
        loss_four, _ = cb_four(logits)
        assert torch.allclose(loss_four, loss_one * 4.0, atol=1e-5)

        # counter_scale_megatron=False — no multiplier even with N>1.
        cb_no = make_loss_callback(
            inputs=inputs, loss_config=cfg, runtime_kl_coef=None,
            num_microbatches=4, context_parallel_size=1,
            counter_scale_megatron=False,
        )
        loss_no, _ = cb_no(logits)
        assert torch.allclose(loss_no, loss_one, atol=1e-5)
    finally:
        destroy_megatron_parallel()


def test_loss_callback_cp_zero_safeguard_keeps_grad_path() -> None:
    """Even with all-zero ``response_mask``, the loss must remain
    connected to ``parallel_logits`` so other ranks don't deadlock at
    CP-gather. ``loss + 0 * logits.sum()`` is the safeguard."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.core", reason="needs megatron-core for tp_gather")
    from viberl.core.config import LossConfig
    from viberl.training.megatron_utils.loss_wrap import (
        MicrobatchInputs,
        make_loss_callback,
    )
    from viberl.training.megatron_utils.parallel import (
        destroy_megatron_parallel,
        init_distributed_if_needed,
        init_megatron_parallel,
    )

    init_distributed_if_needed()
    init_megatron_parallel(tensor_model_parallel_size=1)
    try:
        torch.manual_seed(0)
        B, T, V = 1, 4, 8  # noqa: N806
        logits = torch.randn(B, T, V, requires_grad=True)
        labels = torch.randint(0, V, (B, T))
        zero_mask = torch.zeros(B, T)  # ← no loss-contributing tokens
        inputs = MicrobatchInputs(
            input_ids=labels,
            labels=labels,
            response_mask=zero_mask,
            old_logprobs=torch.zeros(B, T),
            advantages=torch.tensor([0.0]),
        )
        cfg = LossConfig(flavor="grpo", is_correction="none", clip_ratio=0.0, kl_coef=0.0)
        cb = make_loss_callback(
            inputs=inputs, loss_config=cfg, runtime_kl_coef=None,
            num_microbatches=1, context_parallel_size=1,
        )
        loss, _ = cb(logits)
        # Backward: ``logits.grad`` should be defined (non-None) because
        # the safeguard keeps the graph traversal alive.
        loss.backward()
        assert logits.grad is not None
    finally:
        destroy_megatron_parallel()
