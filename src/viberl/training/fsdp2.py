"""
viberl.training.fsdp2 — training backend using PyTorch FSDP2.

FSDP2 (Fully Sharded Data Parallel v2, the ``fully_shard`` composable
API) shards parameters, gradients, and optimizer state across
data-parallel workers, making models too large for one GPU trainable.

What this file implements:
    - Single-GPU and multi-GPU FSDP2 wrapping (via ``torchrun``-driven
      ``WORLD_SIZE``/``RANK`` env vars).
    - Optional CPU offload (``CPUOffloadPolicy``) for large models.
    - Gradient checkpointing (``use_reentrant=False`` is the only safe
      mode for FSDP2).
    - LR scheduling: linear warmup + constant / cosine / linear decay.
    - PEFT LoRA training when ``TrainingConfig.lora_enabled=True``.
    - Reference model handling: separate frozen model when KL is on,
      OR temporary adapter-disable on the LoRA path. Sharded with the
      same mesh as the policy in distributed mode.
    - Atomic checkpoints: write to ``<path>.tmp``, fsync, ``os.replace``.
      Crash mid-save leaves either the old or new file, never partial.
    - HF safetensors export via ``save_hf_export(path)``.

What this file does NOT yet implement (raises with a clear hint):
    - ``cuda_ipc`` / ``bucketed_nccl`` weight-sync transports inside the
      backend itself (the Ray runner handles bucketed NCCL externally).
    - Pipeline parallelism, expert parallelism (Phase 2).
    - DCP (``torch.distributed.checkpoint``) sharded saves (Phase 2 for
      >7B models on a single host).

Key design notes:
    - Model loaded via Hugging Face transformers ``AutoModelForCausalLM``;
      tokenizer matches.
    - Loss path: pad response tokens to a common length per microbatch,
      run forward, compute per-token logprobs of the emitted tokens via
      cross_entropy (avoids materializing the full [B, T, V] softmax),
      then call ``unified_pg_loss``.
    - Reader-writer concurrency between ``forward_backward`` (reader)
      and ``swap_weights``-equivalent paths is handled in the inference
      server, not here.

Dependency: ``torch`` and ``transformers`` are core (pyproject.toml).
Imported at module load time.

Used by: trainer when ``TrainingConfig.backend == "fsdp2"``.
Uses: core.config, core.types, core.errors, inference.base,
training.backend, training.losses, transformers, torch.
"""
from __future__ import annotations

import logging
from typing import Any

import torch

from viberl.core.config import InferenceConfig, LossConfig, ModelConfig, TrainingConfig
from viberl.core.errors import BackendError
from viberl.core.types import StepBatch
from viberl.inference.base import WeightBundle
from viberl.training.backend import LossOutput, TrainingBackend
from viberl.training.losses import compute_advantages, unified_pg_loss

logger = logging.getLogger(__name__)


class FSDP2Backend:
    """Real training backend built on HF transformers + PyTorch.

    For Phase 0 this is essentially a single-process torch wrapper; the FSDP2
    wrapping path is stubbed behind a flag (`use_fsdp2`) that you should only
    set when actually running on >=2 GPUs. Single-GPU runs use plain torch.

    Args:
        model_config: which model to load.
        training_config: optimizer and backend config.
        loss_config: for loss computation inside forward_backward.
        inference_config: used when producing WeightBundles on
            get_current_weights; determines the bundle's `mode`.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        training_config: TrainingConfig,
        loss_config: LossConfig,
        inference_config: InferenceConfig,
    ) -> None:
        self._model_cfg = model_config
        self._training_cfg = training_config
        self._loss_cfg = loss_config
        self._inference_cfg = inference_config
        self._step_count = 0
        self._is_distributed = False

        if training_config.expert_tensor_parallel_size > 1:
            raise BackendError(
                f"FSDP2Backend: expert_tensor_parallel_size="
                f"{training_config.expert_tensor_parallel_size} > 1 is Phase 2 "
                f"(MoE expert sharding is not yet wired into the FSDP2 mesh). "
                f"Set expert_tensor_parallel_size=1 or wait for the MoE backend."
            )
        # Adaptive KL controller. Trainer calls ``set_kl_coef`` to
        # update this between steps; the loss reads from here instead of
        # the (frozen) loss_cfg.kl_coef. None = use loss_cfg unchanged.
        self._runtime_kl_coef: float | None = None
        # Populated by _maybe_fsdp2_wrap when the policy model is FSDP-
        # wrapped; reused immediately afterwards to wrap the reference
        # model on the same mesh. Empty dict for the single-device path.
        self._ref_shard_kwargs: dict[str, Any] = {}
        self._mesh: Any = None

        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        self._dtype = dtype_map[model_config.dtype]

        logger.info("FSDP2Backend: loading model %s (dtype=%s)", model_config.name, model_config.dtype)
        # ``dtype=`` is the canonical kwarg in transformers >=4.55;
        # ``torch_dtype=`` is a still-functional alias that emits a
        # ``warning_once`` in 4.57+ ("torch_dtype is deprecated! Use
        # dtype instead!"). Use the new name to keep logs clean.
        self._model = AutoModelForCausalLM.from_pretrained(
            model_config.name,
            dtype=self._dtype,
            trust_remote_code=model_config.trust_remote_code,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_config.tokenizer_name or model_config.name,
            trust_remote_code=model_config.trust_remote_code,
        )

        # Reference model for KL regularization. Loaded only when
        # ``loss_config.kl_coef > 0`` to avoid the ~1× memory overhead
        # otherwise. The ref is FROZEN (requires_grad=False, .eval()) and
        # never wrapped with FSDP2 — it's a forward-only sidecar. For
        # multi-GPU FSDP runs we replicate the ref on each rank rather
        # than shard; this trades memory for skipping a second collective
        # group. For LoRA training we use a different shortcut: the base
        # model with adapters disabled IS the reference, so no second
        # model is needed (set in compute_ref_logprobs).
        self._ref_model = None
        # Load the ref model when EITHER kl_coef > 0 OR the user picked
        # the adaptive KL controller — even if initial coef is 0, the
        # controller can ramp it up after observing drift, but only if
        # there's a reference to compare against. Without this, an
        # ``AdaptiveKLController(initial_coef=0)`` user gets no ref
        # model loaded, no KL ever computed, and the controller starves.
        needs_ref = (
            (loss_config.kl_coef > 0 or loss_config.kl_ctl_type == "adaptive")
            and not training_config.lora_enabled
        )
        if needs_ref:
            logger.info(
                "FSDP2Backend: loading reference model (kl_coef=%g, kl_ctl_type=%s)",
                loss_config.kl_coef, loss_config.kl_ctl_type,
            )
            self._ref_model = AutoModelForCausalLM.from_pretrained(
                model_config.name,
                dtype=self._dtype,
                trust_remote_code=model_config.trust_remote_code,
            )
            self._ref_model.eval()
            for p in self._ref_model.parameters():
                p.requires_grad_(False)

        # Disable dropout on the policy model. Dropout makes the
        # forward pass non-deterministic, so the reference model and
        # policy model produce different logprobs on identical inputs
        # → spurious KL penalty even when the two are mathematically
        # the same network. The ref model is already in eval() above;
        # zeroing dropout on the policy module aligns the comparison.
        # We zero the rate in-place (rather than calling .eval(),
        # which would also disable batchnorm + grad-tracking).
        for module in self._model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0

        # Gradient checkpointing — applied to the policy model (the
        # ref model never has activations to checkpoint since we run it
        # under no_grad). Must be enabled BEFORE FSDP wrap so HF's
        # internal hooks see the unwrapped module structure. The
        # ``use_reentrant=False`` arg is required for FSDP2 — the
        # reentrant variant captures a non-deterministic backward graph
        # that FSDP2's prefetching can deadlock on.
        if training_config.gradient_checkpointing:
            try:
                self._model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False},
                )
                # HF caches forward outputs by default; that conflicts with
                # gradient checkpointing because the cached tensor refs
                # prevent the recomputation pass from rebuilding cleanly.
                if hasattr(self._model, "config") and hasattr(self._model.config, "use_cache"):
                    self._model.config.use_cache = False
                logger.info("FSDP2Backend: gradient_checkpointing enabled (use_reentrant=False)")
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "FSDP2Backend: gradient_checkpointing_enable raised %r. "
                    "Continuing WITHOUT gradient checkpointing — large models "
                    "may OOM during backward. Inspect the model class to see "
                    "whether it implements gradient_checkpointing_enable.",
                    exc,
                )

        # Apply LoRA BEFORE device placement + FSDP wrap so PEFT's structural
        # modifications happen on an unsharded model.
        if training_config.lora_enabled:
            from viberl.training.lora import apply_lora_to_model, is_lora_model
            logger.info("FSDP2Backend: applying LoRA (rank=%d, alpha=%d)",
                        training_config.lora_rank, training_config.lora_alpha)
            self._model = apply_lora_to_model(self._model, training_config)
            # Defensive sanity check — if PEFT silently returned something
            # that isn't a Peft model (e.g., due to an unexpected HF model
            # type), weight sync and the optimizer's trainable-param filter
            # both break silently. Catch it here.
            if not is_lora_model(self._model):
                raise BackendError(
                    "FSDP2Backend: lora_enabled=True but apply_lora_to_model "
                    "did not return a PEFT-wrapped model (got "
                    f"{type(self._model).__name__}). Common causes: "
                    "(a) PEFT is installed but the base model's class is not "
                    "in peft.mapping.TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING; "
                    "(b) lora_target_modules doesn't match any module name in the model."
                )

        # Device placement + optional FSDP2 wrap.
        if training_config.num_gpus > 1 and torch.cuda.is_available():
            self._is_distributed = self._maybe_fsdp2_wrap(training_config)

        if not self._is_distributed:
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._model.to(self._device)
        else:
            self._device = torch.device(f"cuda:{torch.distributed.get_rank()}")

        # Park the reference model on the same device as the policy.
        # In distributed mode, FSDP-wrap the ref model too so it
        # is sharded across ranks instead of replicated. For 7B at 8
        # ranks, this drops ref-model footprint from ~14 GB/rank
        # (replicated) to ~1.75 GB/rank (sharded). The forward call
        # still works under no_grad — FSDP2 supports inference-only
        # forward without optimizer state.
        if self._ref_model is not None:
            if self._is_distributed:
                try:
                    from torch.distributed._composable.fsdp import fully_shard
                    layers = _find_transformer_layers(self._ref_model)
                    for layer in layers:
                        fully_shard(layer, **self._ref_shard_kwargs)
                    fully_shard(self._ref_model, **self._ref_shard_kwargs)
                    logger.info(
                        "FSDP2Backend: reference model FSDP-wrapped (sharded "
                        "across %d ranks).",
                        torch.distributed.get_world_size(),
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "FSDP2Backend: ref_model fully_shard failed (%r). "
                        "Falling back to per-rank replication; this uses "
                        "~world_size× more memory for the ref model. Log "
                        "in experiences.md.",
                        exc,
                    )
                    self._ref_model.to(self._device)
            else:
                self._ref_model.to(self._device)

        # Optimizer — AdamW is the canonical starting point. For FSDP2-wrapped
        # models this still works; the optimizer state is sharded automatically
        # when gradients are.
        #
        # Two parameter groups: bias + ``*_norm`` weights skip weight
        # decay. The standard recipe across torchtitan / Megatron /
        # most published RL configs — applying weight decay to LayerNorm
        # weights and biases hurts loss without a corresponding
        # generalization benefit.
        decay_params: list[torch.Tensor] = []
        no_decay_params: list[torch.Tensor] = []
        for name, p in self._model.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith(".bias") or "norm" in name.lower():
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        param_groups: list[dict[str, Any]] = [
            {"params": decay_params, "weight_decay": training_config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        self._optimizer = torch.optim.AdamW(
            param_groups,
            lr=training_config.learning_rate,
        )

        # LR scheduler. ``warmup_steps`` was previously unused; we now
        # honor it via a LambdaLR computing one of three shapes.
        self._scheduler = _build_lr_scheduler(self._optimizer, training_config)

    def _maybe_fsdp2_wrap(self, training_config: TrainingConfig) -> bool:
        """Initialize torch.distributed (if needed) + wrap model with fully_shard.

        Returns True if the model is now FSDP2-wrapped, False if we fell back
        to single-device (e.g. because torchrun wasn't used and we can't
        initialize a process group from scratch here).

        Expected launch: `torchrun --nproc_per_node=N -m viberl.cli train ...`
        which sets RANK / WORLD_SIZE / LOCAL_RANK env vars. If those aren't
        set, we log a warning and run single-device.
        """
        import os


        if not os.environ.get("WORLD_SIZE"):
            logger.warning(
                "FSDP2Backend: TrainingConfig.num_gpus=%d but WORLD_SIZE env "
                "var isn't set. Launch viberl via torchrun to enable FSDP2 "
                "multi-GPU wrapping:\n"
                "    torchrun --nproc_per_node=%d -m viberl.cli train <cfg>\n"
                "Falling back to single-device mode.",
                training_config.num_gpus, training_config.num_gpus,
            )
            return False

        # Disable NCCL P2P + SHM transports when no NVLink is detected.
        # On standard cloud VMs (AWS p3, GCE A2, Azure NDv4 ...) the GPUs
        # don't have NVLink between them and the NCCL P2P/SHM paths fail
        # at init with cryptic "Cuda failure 'invalid device function'"
        # errors. We probe pynvml; if every GPU pair reports no peer
        # access, we set NCCL_P2P_DISABLE=1 + NCCL_SHM_DISABLE=1 unless
        # the user explicitly set them already.
        try:
            import pynvml  # type: ignore[import-not-found]
            pynvml.nvmlInit()
            n_dev = pynvml.nvmlDeviceGetCount()
            has_nvlink = False
            if n_dev >= 2:
                h0 = pynvml.nvmlDeviceGetHandleByIndex(0)
                h1 = pynvml.nvmlDeviceGetHandleByIndex(1)
                try:
                    status = pynvml.nvmlDeviceGetP2PStatus(
                        h0, h1, pynvml.NVML_P2P_CAPS_INDEX_NVLINK,
                    )
                    has_nvlink = status == pynvml.NVML_P2P_STATUS_OK
                except Exception:  # noqa: BLE001 — older pynvml lacks GetP2PStatus
                    has_nvlink = False
            if n_dev >= 2 and not has_nvlink:
                os.environ.setdefault("NCCL_P2P_DISABLE", "1")
                os.environ.setdefault("NCCL_SHM_DISABLE", "1")
                logger.info(
                    "FSDP2Backend: no NVLink detected — set NCCL_P2P_DISABLE "
                    "and NCCL_SHM_DISABLE to avoid NCCL init failures on "
                    "non-NVLink VMs."
                )
        except ImportError:
            pass  # pynvml not installed; let user opt in to env vars manually
        except Exception:  # noqa: BLE001
            pass  # any nvml issue: don't block training

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl")

        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)

        try:
            from torch.distributed._composable.fsdp import fully_shard
            from torch.distributed.device_mesh import init_device_mesh
        except ImportError as exc:
            logger.warning(
                "FSDP2Backend: torch.distributed._composable.fsdp not available "
                "(%s). Upgrade torch to >=2.5 for FSDP2 multi-GPU wrapping. "
                "Falling back to single-device.",
                exc,
            )
            return False

        mesh = init_device_mesh("cuda", (world_size,))
        self._mesh = mesh

        # CPU offload — declared in config but previously unwired.
        # CPUOffloadPolicy keeps optimizer state + grad shards on CPU,
        # which is decisive for fitting 13B+ models on 8×80 GB. Comes
        # with a non-trivial throughput hit (PCIe round-trips per
        # collective), so default off; users must opt in.
        offload_policy = None
        if training_config.fsdp2_cpu_offload:
            try:
                from torch.distributed._composable.fsdp import CPUOffloadPolicy
                offload_policy = CPUOffloadPolicy()
                logger.info("FSDP2Backend: CPU offload enabled (CPUOffloadPolicy)")
            except ImportError:
                logger.warning(
                    "FSDP2Backend: fsdp2_cpu_offload=True but CPUOffloadPolicy "
                    "is unavailable (likely torch < 2.6). Continuing without "
                    "CPU offload — large models may OOM."
                )
                offload_policy = None

        # Mixed-precision policy: parameters in the configured dtype
        # (typically bf16), gradient all-reduce in fp32. Without
        # ``reduce_dtype=fp32``, FSDP2 reduces grads in the param dtype
        # — bf16 reductions across many ranks lose precision in the
        # long-tail of small gradient values. fp32 reduce + bf16 params
        # is the torchtitan / verl default.
        mp_policy = None
        try:
            from torch.distributed._composable.fsdp import MixedPrecisionPolicy
            mp_policy = MixedPrecisionPolicy(
                param_dtype=self._dtype,
                reduce_dtype=torch.float32,
                cast_forward_inputs=True,
            )
            logger.info(
                "FSDP2Backend: MixedPrecisionPolicy(param=%s, reduce=fp32)",
                self._dtype,
            )
        except ImportError:
            logger.warning(
                "FSDP2Backend: MixedPrecisionPolicy unavailable (torch <2.5); "
                "grad all-reduce will run in param dtype, losing precision "
                "at large rank counts."
            )

        def _shard_kwargs() -> dict[str, Any]:
            kw: dict[str, Any] = {"mesh": mesh}
            if offload_policy is not None:
                kw["offload_policy"] = offload_policy
            if mp_policy is not None:
                kw["mp_policy"] = mp_policy
            return kw

        # Reused later for sharding the reference model. Keep it minimal
        # — no offload policy because the ref model holds no optimizer
        # state, and inference-only forward doesn't benefit from offload.
        # Apply the same MP policy so ref-fwd activations / reductions
        # match the policy model's numerical regime.
        self._ref_shard_kwargs = {"mesh": mesh}
        if mp_policy is not None:
            self._ref_shard_kwargs["mp_policy"] = mp_policy

        # Wrap each transformer layer first, then the whole model. This is the
        # standard FSDP2 pattern — per-layer sharding enables pipelining of
        # forward/backward across layers.
        try:
            layers = _find_transformer_layers(self._model)
            for layer in layers:
                fully_shard(
                    layer,
                    reshard_after_forward=training_config.fsdp2_reshard_after_forward,
                    **_shard_kwargs(),
                )
            fully_shard(self._model, **_shard_kwargs())
        except Exception as exc:
            logger.warning(
                "FSDP2Backend: fully_shard failed (%r). Falling back to "
                "single-device mode; log findings to experiences.md.",
                exc,
            )
            return False

        logger.info(
            "FSDP2Backend: FSDP2-wrapped on %d ranks (this is rank %d, local_rank %d).",
            world_size, rank, local_rank,
        )
        return True

    # ------------------------------------------------------------------
    # TrainingBackend Protocol
    # ------------------------------------------------------------------

    @property
    def current_version(self) -> str:
        return f"fsdp2-step-{self._step_count}"

    def set_kl_coef(self, coef: float) -> None:
        """Trainer-driven KL coefficient override (used by the adaptive controller)."""
        self._runtime_kl_coef = float(coef)

    def _set_grad_sync(self, enabled: bool) -> None:
        """Toggle FSDP2 gradient sync at backward.

        - When ``enabled=False``, the next backward accumulates grads
          locally (no all-reduce). Used for non-final microbatches when
          gradient_accumulation_steps or microbatch counts > 1.
        - When ``enabled=True``, the next backward triggers the
          standard all-reduce.

        Single-device runs (no FSDP wrap) are a no-op — gradient sync
        only matters when we have a process group.
        """
        if not self._is_distributed:
            return
        # FSDP2 (composable): set_requires_gradient_sync. Recurses into
        # sub-modules so per-layer fully_shard wraps are also covered.
        try:
            self._model.set_requires_gradient_sync(enabled, recurse=True)
        except (AttributeError, TypeError):
            # Older torch versions exposed ``set_is_last_backward`` /
            # ``no_sync`` instead. Skipping silently is safe — the
            # collectives still happen, you just lose the throughput
            # win (worse perf, not wrong result). Log once.
            if not getattr(self, "_warned_no_grad_sync", False):
                logger.warning(
                    "FSDP2Backend: set_requires_gradient_sync unavailable. "
                    "Microbatch gradient accumulation will trigger an "
                    "all-reduce per microbatch (slower but still correct). "
                    "Upgrade torch to >=2.5 for the optimization.",
                )
                self._warned_no_grad_sync = True

    async def forward_backward(self, batch: StepBatch) -> LossOutput:
        """Split the batch into microbatches and accumulate gradients.

        Behavior:
        - Microbatch size = TrainingConfig.micro_batch_size.
        - We process up to `ceil(batch.size / micro_batch_size)` microbatches.
          If the sampled batch is smaller than the configured effective
          batch (`micro_batch_size * gradient_accumulation_steps`), we just
          do fewer microbatches; we do not pad the sample count.
        - Per-microbatch loss is scaled by `1 / num_microbatches` before
          `.backward()` so that, after all microbatches, the accumulated
          gradient equals the mean-over-batch gradient. This matches what
          a single full-batch forward pass would compute.
        - **Critical**: advantages are computed over the **whole** batch
          up front, so that GRPO's per-group normalization sees all group
          members. Slicing advantages by microbatch is only correct because
          the computation was done up front with the full context.

        Returns a LossOutput whose `metrics` averages across microbatches,
        weighted by the number of response tokens each microbatch
        contributed. `loss` is a detached zero tensor — backward has
        already run on the real per-microbatch tensors; the returned
        `loss` is informational only (the Trainer logs
        metrics['policy_loss'] instead).
        """
        if batch.size == 0:
            return LossOutput(
                loss=torch.zeros((), requires_grad=False),
                metrics={"batch_size": 0.0},
            )

        # 1. Compute advantages over the FULL batch up front — GRPO groups
        #    must see all members of each group simultaneously.
        # ``compute_advantages`` dispatches on ``config.flavor``: GRPO for
        # grpo/ppo/dapo, leave-one-out for rloo, and group-mean (no std)
        # for reinforce_plusplus. Calling ``compute_grpo_advantage`` here
        # directly silently degraded the rloo/reinforce_plusplus paths to
        # GRPO advantages, contradicting the configured flavor.
        advantages_np = compute_advantages(
            batch.rewards,
            group_ids=batch.group_ids,
            config=self._loss_cfg,
        )

        # Optional second-pass advantage whitening across the full
        # batch (mean=0, std=1). GRPO already normalizes per group; this
        # additional standardization smooths the loss landscape across
        # groups and is the standard PPO recipe. Numpy-level for speed.
        if getattr(self._training_cfg, "advantage_whitening", True):
            mean = advantages_np.mean()
            std = advantages_np.std() + 1e-8
            advantages_np = (advantages_np - mean) / std

        # 2. Plan microbatches.
        mbs = max(1, self._training_cfg.micro_batch_size)
        num_micro = (batch.size + mbs - 1) // mbs

        # 2b. Pre-count tokens per microbatch so we can scale each
        # backward by ``mb_tokens / total_tokens``. With variable
        # response lengths, the previous uniform ``1/num_micro``
        # scale gave a different gradient than a single full-batch
        # forward would have computed (longer microbatches got
        # under-weighted, shorter ones over-weighted). verl uses an
        # equivalent global denominator in ``agg_loss()`` (verl
        # ``core_algos.py:1168``).
        mb_token_counts: list[float] = []
        for mb_idx in range(num_micro):
            start = mb_idx * mbs
            end = min(start + mbs, batch.size)
            if end <= start:
                continue
            mb_token_counts.append(
                float(sum(len(r) for r in batch.response_ids[start:end]))
            )
        total_tokens_planned = max(1.0, sum(mb_token_counts))

        # 3. Loop.
        aggregated_metrics: dict[str, float] = {}
        total_tokens = 0.0
        self._model.train()
        try:
            for mb_idx in range(num_micro):
                start = mb_idx * mbs
                end = min(start + mbs, batch.size)
                if end <= start:
                    break
                # Skip cross-rank gradient reduction on every
                # microbatch except the last. Without this, FSDP2 launches
                # one all-reduce per microbatch (N collectives instead of 1)
                # — typically 20-30% throughput hit at micro=4. The final
                # microbatch performs the all-reduce and produces the
                # accumulated gradient. ``set_requires_gradient_sync`` is
                # the FSDP2 control (FSDP1's ``no_sync`` context manager
                # was renamed in the composable API).
                is_last = mb_idx == num_micro - 1
                self._set_grad_sync(is_last)
                # Scale by token-share of this microbatch in the full
                # batch. Per-microbatch loss is already a token-mean,
                # so multiplying by ``mb_tokens / total_tokens`` makes
                # the summed-over-microbatches gradient equal to the
                # global token-mean's gradient.
                mb_scale = mb_token_counts[mb_idx] / total_tokens_planned
                mb_metrics, mb_tokens = self._forward_backward_microbatch(
                    batch=batch,
                    start=start,
                    end=end,
                    advantages_np=advantages_np[start:end],
                    scale=mb_scale,
                )
                # Accumulate metrics weighted by response_tokens for fair means.
                for k, v in mb_metrics.items():
                    if k == "response_tokens":
                        aggregated_metrics[k] = aggregated_metrics.get(k, 0.0) + v
                    else:
                        aggregated_metrics[k] = aggregated_metrics.get(k, 0.0) + v * mb_tokens
                total_tokens += mb_tokens
        except Exception:
            # If any microbatch fails (most often CUDA OOM on a long
            # response), zero out the partial gradient + restore default
            # sync state before re-raising. Otherwise the next call to
            # step_optimizer() would step on a half-batch of grads,
            # silently biasing the policy update.
            self._optimizer.zero_grad(set_to_none=True)
            self._set_grad_sync(True)
            raise
        # Restore default sync state (every backward triggers sync).
        self._set_grad_sync(True)

        # Normalize weighted accumulators.
        if total_tokens > 0:
            for k in list(aggregated_metrics.keys()):
                if k != "response_tokens":
                    aggregated_metrics[k] /= total_tokens
        aggregated_metrics["num_microbatches"] = float(num_micro)

        # Include grad_norm from the previous step_optimizer
        # call. Lives on self._last_grad_norm (set in step_optimizer)
        # so the metric appears alongside the loss it actually clipped.
        # First step has no prior grad_norm — emit 0.
        aggregated_metrics["grad_norm"] = float(getattr(self, "_last_grad_norm", 0.0) or 0.0)

        # Prompt-length stats over the full batch (not the
        # microbatch-weighted average — these are batch-static).
        if batch.size > 0:
            prompt_lens = [len(p) for p in batch.prompt_ids]
            aggregated_metrics["prompt_length/mean"] = float(sum(prompt_lens) / len(prompt_lens))
            aggregated_metrics["prompt_length/max"] = float(max(prompt_lens))
            response_lens = [len(r) for r in batch.response_ids]
            if response_lens:
                aggregated_metrics["response_length/p95"] = _p95(response_lens)
                aggregated_metrics["response_length/clip_ratio"] = float(
                    sum(1 for r in response_lens if r >= self._inference_cfg.max_model_len)
                    / max(1, len(response_lens))
                )
            # Advantage distribution. Helps spot pathological batches
            # where one outlier dominates the gradient.
            adv_arr = advantages_np if advantages_np.size else None
            if adv_arr is not None and adv_arr.size > 0:
                import numpy as _np
                aggregated_metrics["advantages/mean"] = float(adv_arr.mean())
                aggregated_metrics["advantages/min"] = float(adv_arr.min())
                aggregated_metrics["advantages/max"] = float(adv_arr.max())
                aggregated_metrics["advantages/std"] = float(adv_arr.std())
            # Group-reward triage. When a GRPO group has ALL rewards 0
            # or ALL 1, the within-group baseline equals every sample
            # → advantage = 0 → no learning signal. ``pct_mixed`` low
            # = wasted compute; flag this in the dashboard.
            if batch.group_ids:
                from collections import defaultdict
                groups: dict[str, list[float]] = defaultdict(list)
                for gid, r in zip(batch.group_ids, batch.rewards, strict=False):
                    groups[gid].append(float(r))
                if groups:
                    n_groups = len(groups)
                    n_pct_0 = sum(1 for vs in groups.values() if all(v <= 0.0 for v in vs))
                    n_pct_1 = sum(1 for vs in groups.values() if all(v > 0.0 for v in vs))
                    aggregated_metrics["baseline_reward/pct_0"] = n_pct_0 / n_groups
                    aggregated_metrics["baseline_reward/pct_1"] = n_pct_1 / n_groups
                    aggregated_metrics["baseline_reward/pct_mixed"] = (
                        1.0 - (n_pct_0 + n_pct_1) / n_groups
                    )
            # Tool-call counts: average per sample. The Step.metadata
            # carries them; we don't have direct access here so leave
            # as a TODO until the Trainer passes through.
            # Reflect the runtime KL coef (set by the adaptive
            # controller) when present, not the stale loss_cfg static
            # value. Falls back to loss_cfg when no runtime override.
            effective_kl_coef = (
                self._runtime_kl_coef
                if self._runtime_kl_coef is not None
                else self._loss_cfg.kl_coef
            )
            aggregated_metrics["actor/kl_coef"] = float(effective_kl_coef)

        # loss is an already-detached scalar: the real backward passes
        # have already run per-microbatch. We still set requires_grad=True
        # so that any caller who forwards this tensor to .backward() (per
        # the TrainingBackend Protocol's nominal contract) gets a no-op
        # rather than a "does not require grad" RuntimeError. The zero
        # value means no additional gradient accumulates.
        placeholder = torch.zeros((), requires_grad=True)
        return LossOutput(
            loss=placeholder,
            metrics=aggregated_metrics,
        )

    def _forward_backward_microbatch(
        self,
        batch: StepBatch,
        start: int,
        end: int,
        advantages_np,
        scale: float,
    ) -> tuple[dict[str, float], float]:
        """Forward+backward for one microbatch. Returns (metrics, response_tokens).

        Separated from `forward_backward` for readability; the slicing in
        the parent loop is explicit here, and this method does exactly one
        backward pass.
        """
        # 1. Pad this microbatch.
        sub = StepBatch(
            prompt_ids=batch.prompt_ids[start:end],
            response_ids=batch.response_ids[start:end],
            old_logprobs=batch.old_logprobs[start:end],
            rewards=batch.rewards[start:end],
            token_rewards=(
                batch.token_rewards[start:end] if batch.token_rewards is not None else None
            ),
            model_versions=batch.model_versions[start:end],
            group_ids=(batch.group_ids[start:end] if batch.group_ids else None),
        )
        padded_ids, response_mask, old_logprobs = _pad_batch(
            sub, self._tokenizer.pad_token_id or 0
        )
        padded_ids = padded_ids.to(self._device)
        response_mask = response_mask.to(self._device)
        old_logprobs = old_logprobs.to(self._device)
        # Infer-side logprobs (when present): pad into the same shape as
        # old_logprobs so the drift mask can compare train vs. infer
        # rather than train vs. train. With ``recompute_old_logprobs=True``,
        # ``batch.old_logprobs`` is the train-side recompute and
        # ``batch.infer_logprobs`` preserves the original inference stamp;
        # comparing old_logprobs to policy_logprobs in that case yields
        # diff=0 everywhere → drift mask never fires.
        infer_logprobs_padded: torch.Tensor | None = None
        if batch.infer_logprobs is not None:
            B_sub = old_logprobs.shape[0]  # noqa: N806
            T_sub = old_logprobs.shape[1]  # noqa: N806
            infer_logprobs_padded = torch.zeros(
                (B_sub, T_sub), dtype=torch.float32, device=self._device,
            )
            for i, (resp_ids, infer_lp) in enumerate(zip(
                sub.response_ids, batch.infer_logprobs[start:end], strict=True,
            )):
                if not infer_lp:
                    continue
                prompt_len = len(sub.prompt_ids[i])
                end_idx = min(prompt_len + len(infer_lp), T_sub)
                copy_len = end_idx - prompt_len
                if copy_len > 0:
                    infer_logprobs_padded[i, prompt_len:end_idx] = torch.tensor(
                        infer_lp[:copy_len], dtype=torch.float32, device=self._device,
                    )

        # 2. Forward pass.
        # Build attention_mask from pad positions. Decoder-only models
        # with RoPE generally tolerate a missing mask — causal masking
        # already prevents attention to future pad positions — but
        # several HF implementations (Qwen2.5, some Llama variants)
        # use it to set position_ids and to gate certain norm
        # denominators. Without it, train-side logits drift from the
        # values vLLM/SGLang produce at the same token positions,
        # inflating ``train_infer_kl`` even when weights are identical.
        pad_id = self._tokenizer.pad_token_id or 0
        attention_mask = (padded_ids != pad_id).long()
        outputs = self._model(padded_ids, attention_mask=attention_mask)
        logits = outputs.logits
        shift_logits = logits[:, :-1, :]
        shift_labels = padded_ids[:, 1:]
        shift_mask = response_mask[:, 1:]
        # Compute per-token logprobs of the emitted tokens.
        #
        # Naive: `log_probs = log_softmax(shift_logits.float(), dim=-1).gather(...)`
        # materializes a [B, T, V] fp32 tensor — for Qwen2.5 (V≈152k), that's
        # ~5 GB at B=8, T=1024, which is a major memory hit and unnecessary.
        #
        # Optimized: cross_entropy in a fused kernel returns the negative
        # log-prob of the label directly, without materializing the full
        # softmax. Same numeric result (±fp32 round-off), ~100× less memory.
        B, T_m1, V = shift_logits.shape  # noqa: N806 — B/T/V are standard tensor-shape names in ML code
        nll = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, V),
            shift_labels.reshape(-1),
            reduction="none",
        ).reshape(B, T_m1)
        policy_logprobs = (-nll).float()

        # Align `old_logprobs` with `policy_logprobs` after the next-token
        # shift.
        #
        # Sequence coordinates (unshifted): [p0..p_{L-1}, r0..r_{R-1}] where
        # L = prompt_len, R = resp_len. `_pad_batch` places old_lp at
        # indices [L .. L+R-1] (i.e. old_lp[L+i] == lp(r_i)).
        #
        # After the shift, `policy_logprobs[i] = log P(padded_ids[i+1])`:
        #   policy_logprobs[L-1] = log P(r_0)   ← matches old_lp[L]     = lp(r_0)
        #   policy_logprobs[L]   = log P(r_1)   ← matches old_lp[L+1]   = lp(r_1)
        #
        # So old_logprobs must be left-shifted by 1 (drop index 0) to align.
        # shift_mask already has that shift via response_mask[:, 1:].
        old_logprobs = old_logprobs[:, 1:]

        min_t = min(
            policy_logprobs.shape[1], old_logprobs.shape[1], shift_mask.shape[1]
        )
        policy_logprobs = policy_logprobs[:, :min_t]
        old_logprobs = old_logprobs[:, :min_t]
        response_mask_aligned = shift_mask[:, :min_t].float()

        # 3. Advantages (already computed over full batch; slice matches).
        advantages = torch.tensor(
            advantages_np, dtype=torch.float32, device=self._device
        )

        # 3b. OPSM sample mask (only when is_correction="opsm").
        #
        # OPSM is a sample-level filter, not a ratio transform — stale
        # samples with negative advantage get zero weight in the loss. The
        # caller (this function) has to build the [B] mask and pass it
        # through; otherwise is_correction="opsm" silently behaves like
        # "none" even though the config would appear valid.
        #
        # We derive `version_index` locally from the batch's own versions
        # plus current_version. Versions are indexed in first-seen order
        # within the batch, with `current_version` forced to the largest
        # index. This approximates the buffer's chronological ordering —
        # exact when the batch iteration order matches the chronological
        # order of weight updates, and a safe under-estimate otherwise
        # (smaller staleness means LESS aggressive filtering → no spurious
        # drops). For strict chronological accuracy, thread the buffer's
        # `_version_idx` through StepBatch.
        sample_mask_b = None
        # Per-sequence drift mask: drop sequences whose mean
        # exp(|train_logp - infer_logp|) exceeds the configured threshold.
        # Combines multiplicatively with the OPSM mask below if both are
        # set.
        seq_thresh = getattr(self._loss_cfg, "seq_logprob_error_threshold", None)
        if seq_thresh is not None and seq_thresh > 0.0:
            # Drift anchor: prefer infer-side logprobs when available so
            # ``recompute_old_logprobs=True`` runs still see real drift
            # (otherwise old==policy after recompute, mask is dead).
            if infer_logprobs_padded is not None:
                drift_anchor = infer_logprobs_padded[:, 1:][:, :min_t]
            else:
                drift_anchor = old_logprobs
            with torch.no_grad():
                diff = (policy_logprobs.detach() - drift_anchor.detach()).abs()
                per_seq_mult = (
                    (diff.exp() * response_mask_aligned).sum(dim=1)
                    / response_mask_aligned.sum(dim=1).clamp(min=1.0)
                )
                sample_mask_b = (per_seq_mult <= float(seq_thresh)).float()

        if self._loss_cfg.is_correction == "opsm":
            from viberl.training.losses import opsm_mask as _opsm_mask
            versions = list(batch.model_versions[start:end])
            if len(versions) == end - start:
                current = self.current_version
                # Prefer the buffer's authoritative version_index when the
                # batch carries one — it reflects the actual chronological
                # order of weight updates, regardless of how the batch was
                # shuffled. Falling back to a batch-local approximation
                # (first-seen order) miscounts staleness whenever the
                # batch order doesn't match update order; the
                # "under-estimate is safe" claim that used to live here
                # was wrong (the local order can flip newer/older just as
                # easily as it can drop older versions).
                if batch.version_index is not None and current in batch.version_index:
                    version_idx_to_use = dict(batch.version_index)
                else:
                    ordered = list(dict.fromkeys([*versions, current]))
                    if current in ordered:
                        ordered.remove(current)
                        ordered.append(current)
                    version_idx_to_use = {v: i for i, v in enumerate(ordered)}
                opsm_m = _opsm_mask(
                    advantages_b=advantages,
                    model_versions=versions,
                    current_version=current,
                    version_index=version_idx_to_use,
                    staleness_threshold=self._loss_cfg.opsm_staleness_threshold,
                )
                # Combine multiplicatively with the seq-drift mask
                # if it was built above. Both are 0/1 [B] tensors so the
                # product yields kept-by-both.
                sample_mask_b = (
                    opsm_m if sample_mask_b is None else sample_mask_b * opsm_m
                )

        # 3c. Reference logprobs for KL — only when we actually need them.
        # Two paths:
        #   (a) ``self._ref_model`` is loaded (non-LoRA path): forward
        #       under no_grad on the same shifted token positions.
        #   (b) LoRA training: temporarily disable adapters; the base
        #       weights ARE the reference. Cheaper than loading a full
        #       second model.
        # In both cases the resulting tensor has the same shape and shift
        # alignment as ``policy_logprobs``.
        reference_logprobs = None
        # Use the EFFECTIVE coef (runtime if set by adaptive controller,
        # else static config). Without honoring the runtime override
        # here, the adaptive controller's coef-bump after seeing drift
        # would never produce a reference forward pass — the controller
        # would never see KL go non-zero, and starve.
        effective_kl_coef = (
            self._runtime_kl_coef
            if self._runtime_kl_coef is not None
            else self._loss_cfg.kl_coef
        )
        # Compute ref logprobs whenever the policy may use a KL penalty:
        # adaptive controller is active (controller may ramp coef up),
        # OR static coef > 0. Skips when both indicate no KL ever.
        will_use_kl = (
            effective_kl_coef > 0
            or self._loss_cfg.kl_ctl_type == "adaptive"
        )
        if will_use_kl:
            with torch.no_grad():
                if self._ref_model is not None:
                    ref_logits = self._ref_model(
                        padded_ids, attention_mask=attention_mask,
                    ).logits[:, :-1, :]
                    ref_nll = torch.nn.functional.cross_entropy(
                        ref_logits.reshape(-1, V),
                        shift_labels.reshape(-1),
                        reduction="none",
                    ).reshape(B, T_m1)
                    reference_logprobs = (-ref_nll).float()[:, :min_t]
                elif self._training_cfg.lora_enabled and hasattr(self._model, "disable_adapter"):
                    # PEFT's ``disable_adapter()`` is a context manager that
                    # routes the forward through the base weights only.
                    with self._model.disable_adapter():
                        ref_logits = self._model(
                            padded_ids, attention_mask=attention_mask,
                        ).logits[:, :-1, :]
                        ref_nll = torch.nn.functional.cross_entropy(
                            ref_logits.reshape(-1, V),
                            shift_labels.reshape(-1),
                            reduction="none",
                        ).reshape(B, T_m1)
                        reference_logprobs = (-ref_nll).float()[:, :min_t]

        # Substitute the adaptive controller's current kl_coef when
        # set, otherwise fall through to the static loss_cfg value.
        loss_cfg = self._loss_cfg
        if self._runtime_kl_coef is not None:
            loss_cfg = self._loss_cfg.model_copy(
                update={"kl_coef": float(self._runtime_kl_coef)}
            )

        # 4. Loss + scale.
        loss_out = unified_pg_loss(
            policy_logprobs=policy_logprobs,
            old_logprobs=old_logprobs,
            advantages=advantages,
            response_mask=response_mask_aligned,
            config=loss_cfg,
            sample_mask_b=sample_mask_b,
            reference_logprobs=reference_logprobs,
        )

        # Entropy bonus. -entropy_coef * mean(H(π)) over response
        # tokens. Subtracts from the loss (entropy = exploration). The
        # full-vocab softmax adds memory; we only compute it when the
        # config opts in (entropy_coef > 0). Implementation uses the
        # logsumexp identity to avoid materializing the [B, T, V]
        # probability matrix twice:
        #   H(p) = log Σ exp(z) − Σ p_i z_i
        #        = lse(z) − (softmax(z) * z).sum()
        # For Qwen2.5 (V≈152k) the temporary is ~5 GB at B=4, T=2048;
        # users should pair entropy_coef with smaller microbatches.
        # entropy_coef lives on LossConfig (the YAML's ``loss:``
        # section) — that's where users set it. A duplicate previously
        # also existed on TrainingConfig and silently shadowed this
        # one; only LossConfig.entropy_coef is read.
        entropy_coef = float(getattr(self._loss_cfg, "entropy_coef", 0.0))
        if entropy_coef > 0.0:
            shift_logits_f = shift_logits.float()
            lse = torch.logsumexp(shift_logits_f, dim=-1)  # [B, T-1]
            # Note: probs * logits via softmax + sum. To save memory, we
            # could chunk over T; deferred until users hit OOM.
            probs = torch.softmax(shift_logits_f, dim=-1)
            mean_logit = (probs * shift_logits_f).sum(dim=-1)  # [B, T-1]
            entropy = lse - mean_logit  # H(p), [B, T-1]
            mask = response_mask_aligned
            ent_per_token = (entropy[:, :mask.size(1)] * mask).sum() / mask.sum().clamp(min=1.0)
            # Subtract: encourages exploration. The metric is RAW entropy
            # so dashboards show actual H(π); the loss adjustment uses
            # the negated form.
            loss_out = LossOutput(
                loss=loss_out.loss - entropy_coef * ent_per_token,
                metrics={
                    **loss_out.metrics,
                    "entropy": float(ent_per_token.detach()),
                },
            )

        scaled_loss = loss_out.loss * float(scale)
        scaled_loss.backward()

        # Emit train/infer KL — the moat metric for catching
        # silent training/inference divergence (fp16 softmax, MoE
        # routing drift, missing chat-template, ...). The two
        # logprob streams are already aligned by this point: policy_
        # logprobs is the training-time recompute, old_logprobs is
        # the inference-time stamp. Cost: one extra masked sum.
        # Emitted under metric key ``train_infer_kl`` so downstream
        # dashboards can plot it directly.
        from viberl.observability.metrics import compute_train_infer_kl
        try:
            train_infer_kl = compute_train_infer_kl(
                train_logprobs=policy_logprobs,
                infer_logprobs=old_logprobs,
                response_mask=response_mask_aligned,
            )
            loss_out.metrics.setdefault("train_infer_kl", float(train_infer_kl))
        except Exception:  # noqa: BLE001 — never let metrics break training
            pass

        # token_mult_prob_error = E[exp(|train - infer|)] over
        # response tokens. This is the field-canonical drift metric
        # (NeMo-RL, slime, ROLL all expose it). Healthy: ~1.00; sustained
        # >1.05 indicates train/infer divergence (precision/quantization/
        # tokenizer mismatch). Same-shape inputs as train_infer_kl.
        try:
            with torch.no_grad():
                diff = (policy_logprobs.detach() - old_logprobs.detach()).abs()
                mult = diff.exp() * response_mask_aligned
                mask_sum = response_mask_aligned.sum().clamp(min=1.0)
                tmpe = float(mult.sum() / mask_sum)
                loss_out.metrics.setdefault("token_mult_prob_error", tmpe)
                # max-seq variant: per-row max (worst-token in each
                # sequence), then mean across sequences.
                row_max = (mult / response_mask_aligned.clamp(min=1e-9)).max(dim=1).values
                # Replace inf (rows with no response tokens) with 1.0 baseline.
                row_max = torch.where(torch.isfinite(row_max), row_max, torch.ones_like(row_max))
                loss_out.metrics.setdefault("max_seq_mult_prob_error", float(row_max.mean()))
                # L1 drift: dashboard-friendly intuitive units (~0.05 = 5% logprob drift).
                # Slime's `train_rollout_logprob_abs_diff`.
                abs_diff = float((diff * response_mask_aligned).sum() / mask_sum)
                loss_out.metrics.setdefault("train_rollout_logprob_abs_diff", abs_diff)
                # IS clip frac (TIS / ICEPOP-style): fraction of tokens
                # whose ratio is outside [0.5, 2] band. Useful as a
                # quick-look "how off-policy is this batch". Use the
                # SIGNED log-ratio so both upper and lower bounds fire
                # — ``(-|diff|).exp()`` is bounded ≤ 1 and would render
                # the ratio>2 branch dead.
                signed_diff = (
                    policy_logprobs.detach() - old_logprobs.detach()
                ).clamp(min=-20.0, max=20.0)
                ratio_eff = signed_diff.exp() * response_mask_aligned
                clip_lo = (ratio_eff < 0.5).float() * response_mask_aligned
                clip_hi = (ratio_eff > 2.0).float() * response_mask_aligned
                tis_clipfrac = float(((clip_lo + clip_hi).sum()) / mask_sum)
                loss_out.metrics.setdefault("tis_clipfrac", tis_clipfrac)
                # OIS = exp(-mean_kl): stays near 1.0 when policy ≈ ref.
                k1 = ((policy_logprobs.detach() - old_logprobs.detach())
                      * response_mask_aligned).sum() / mask_sum
                loss_out.metrics.setdefault("ois", float((-k1).exp()))
        except Exception:  # noqa: BLE001
            pass

        # Extra step-data metrics aggregated across microbatches.
        loss_out.metrics.setdefault("response_length/mean", float(response_mask_aligned.sum(dim=1).float().mean()))
        loss_out.metrics.setdefault("response_length/max", float(response_mask_aligned.sum(dim=1).float().max()))

        tokens = float(loss_out.metrics.get("response_tokens", 0.0))
        return loss_out.metrics, tokens

    async def step_optimizer(self) -> float:
        # Capture grad_norm BEFORE clipping so we see the
        # actual scale. clip_grad_norm_ both clips in place AND returns
        # the pre-clip norm; we stash it for the next forward_backward
        # to fold into LossOutput.metrics.
        grad_norm: float | None = None
        if self._training_cfg.grad_clip > 0:
            gn = torch.nn.utils.clip_grad_norm_(
                self._model.parameters(), self._training_cfg.grad_clip,
            )
            grad_norm = float(gn)
        self._last_grad_norm = grad_norm  # consumed by next forward_backward
        self._optimizer.step()
        # Step the LR scheduler AFTER optimizer.step (PyTorch convention).
        sched = getattr(self, "_scheduler", None)
        if sched is not None:
            sched.step()
        self._optimizer.zero_grad(set_to_none=True)
        self._step_count += 1
        # Return the scheduler's current LR so the trainer's logged
        # ``effective_lr`` actually reflects the schedule. Falls back to
        # the static config value when no scheduler is wired (e.g. mock
        # backend tests).
        if sched is not None:
            return float(sched.get_last_lr()[0])
        return float(self._training_cfg.learning_rate)

    async def compute_log_probs(self, batch: StepBatch) -> StepBatch:
        """Recompute ``old_logprobs`` under the current policy.

        See ``TrainingBackend.compute_log_probs`` for the contract.
        Implementation detail: we run a single full-batch forward (no
        grad, no microbatching for the recomputation pass — the memory
        cost is dominated by activations, which we don't keep, so a
        bigger sub-batch is fine; if the user runs into OOM here they
        should chunk inside the loop instead of bumping batch size).

        Note: the returned ``old_logprobs`` are **per response token**,
        same shape as the input — we slice by response_mask, not stuff
        zeros for prompt tokens. This preserves the StepBatch invariant
        that ``len(old_logprobs[i]) == len(response_ids[i])``.

        Note 2: positions / shifting align with
        ``_forward_backward_microbatch``. We rebuild the same
        next-token-prediction shift the trainer uses so the recomputed
        logprobs match what ``forward_backward`` would have computed
        (ignoring the gradient path).
        """
        if batch.size == 0:
            return batch

        # Process in microbatches matching the trainer; this caps peak
        # memory and lets the recomputation reuse the rest of the
        # padding pipeline. We accumulate per-row response logprobs and
        # rebuild a list[list[float]] at the end (StepBatch contract).
        mbs = max(1, self._training_cfg.micro_batch_size)
        recomputed: list[list[float]] = []
        was_training = self._model.training
        self._model.eval()
        try:
            with torch.no_grad():
                for start in range(0, batch.size, mbs):
                    end = min(start + mbs, batch.size)
                    sub = StepBatch(
                        prompt_ids=batch.prompt_ids[start:end],
                        response_ids=batch.response_ids[start:end],
                        old_logprobs=batch.old_logprobs[start:end],
                        rewards=batch.rewards[start:end],
                        token_rewards=(
                            batch.token_rewards[start:end]
                            if batch.token_rewards is not None else None
                        ),
                        model_versions=batch.model_versions[start:end],
                        group_ids=(
                            batch.group_ids[start:end] if batch.group_ids else None
                        ),
                    )
                    pad_id = self._tokenizer.pad_token_id or 0
                    padded_ids, response_mask, _old_lp = _pad_batch(sub, pad_id)
                    padded_ids = padded_ids.to(self._device)
                    response_mask = response_mask.to(self._device)
                    # See _forward_backward_microbatch for why
                    # attention_mask matters even with causal masking.
                    attention_mask = (padded_ids != pad_id).long()

                    outputs = self._model(padded_ids, attention_mask=attention_mask)
                    logits = outputs.logits
                    shift_logits = logits[:, :-1, :]
                    shift_labels = padded_ids[:, 1:]
                    B, T_m1, V = shift_logits.shape  # noqa: N806

                    nll = torch.nn.functional.cross_entropy(
                        shift_logits.reshape(-1, V),
                        shift_labels.reshape(-1),
                        reduction="none",
                    ).reshape(B, T_m1)
                    # The shift is ``policy_logprobs[i] = log P(padded[i+1])``
                    # so position L-1 corresponds to response token 0; we
                    # therefore extract using the LEFT-SHIFTED response mask,
                    # mirroring _forward_backward_microbatch's alignment.
                    shift_mask = response_mask[:, 1:]
                    per_token_lp = (-nll).float()  # [B, T-1]

                    # Pull out only the response-token positions per row
                    # to reconstruct the StepBatch's list[list[float]].
                    for row_idx in range(per_token_lp.size(0)):
                        keep = shift_mask[row_idx].bool()
                        # The original old_logprobs[row] has one entry per
                        # response token (length R). Recomputed values are
                        # masked at the SAME R positions.
                        row_lp = per_token_lp[row_idx][keep].tolist()
                        recomputed.append([float(x) for x in row_lp])
        finally:
            if was_training:
                self._model.train()

        # The trainer's _pad_batch represents old_logprobs aligned to
        # response_ids of length R. We just produced length R per row;
        # but the StepBatch invariant says len(old_logprobs[i]) ==
        # len(response_ids[i]). Sanity-check before returning.
        for i, (lp_row, resp_row) in enumerate(zip(recomputed, batch.response_ids, strict=True)):
            if len(lp_row) != len(resp_row):
                raise BackendError(
                    f"FSDP2Backend.compute_log_probs: row {i} produced "
                    f"{len(lp_row)} logprobs for {len(resp_row)} response "
                    f"tokens. This is an alignment bug — check _pad_batch "
                    f"vs. the next-token shift in compute_log_probs."
                )

        # Preserve the inference-engine logprobs in
        # ``infer_logprobs`` so drift metrics + downstream IS variants
        # can still see them. Without this, replacing old_logprobs in
        # place loses the inference numerical signature forever.
        return batch.model_copy(update={
            "old_logprobs": recomputed,
            # Keep the original infer side. If a previous step already
            # populated infer_logprobs (chained recomputes — uncommon),
            # don't overwrite it — preserve the FIRST inference stamp.
            "infer_logprobs": batch.infer_logprobs or batch.old_logprobs,
        })

    async def get_current_weights(self) -> WeightBundle:
        """Materialize the current training weights for the inference side.

        Behavior depends on InferenceConfig.weight_sync:

        - "colocated_state_dict" (default): grabs the live `state_dict()` of
          the training model. Same-process handoff — the inference side just
          iterates this dict via vLLM's `load_weights` API. For FSDP2 wrapped
          models we fall back on `state_dict()` which does the all-gather
          transparently (PyTorch's FSDP2 exposes unflattened params when you
          call state_dict()). For plain-PyTorch (single-GPU, no FSDP2 wrap)
          this is just the raw model state_dict.

        - "mock": returns an empty bundle that the mock inference server
          ignores beyond recording the version.

        - "cuda_ipc" / "bucketed_nccl": not yet implemented in Phase 0.5.
          Raise with a clear message pointing at colocated_state_dict as
          the supported alternative.
        """
        mode = self._inference_cfg.weight_sync
        if mode == "mock":
            return WeightBundle(mode="mock", version=self.current_version)

        if mode == "colocated_state_dict":
            # For FSDP2-wrapped models: use get_model_state_dict to do the
            # all-gather on rank 0 only (the only rank that will send the
            # bundle to the inference server). Non-FSDP: direct reference.
            state_dict = await _gather_full_state_dict(self._model, self._is_distributed)
            return WeightBundle(
                mode="colocated_state_dict",
                version=self.current_version,
                state_dict=state_dict,
            )

        if mode == "lora_adapter_only":
            if not self._training_cfg.lora_enabled:
                raise BackendError(
                    "FSDP2Backend.get_current_weights: weight_sync="
                    "'lora_adapter_only' requires TrainingConfig.lora_enabled"
                    "=True. The model was not wrapped with PEFT LoRA, so "
                    "there is no adapter to extract."
                )
            if self._is_distributed:
                # Under FSDP2 each rank holds only its shard of the LoRA
                # adapter. Extracting per-rank would hand the inference
                # server 1/N of the adapter params — silent wrong weights.
                # Phase 1 will add an all-gather + rank-0 extract; until
                # then, fail loudly so users don't deploy corrupted LoRA
                # updates.
                raise BackendError(
                    "FSDP2Backend.get_current_weights: weight_sync="
                    "'lora_adapter_only' under multi-GPU FSDP2 is not yet "
                    "supported — each rank would only extract its shard of "
                    "the adapter. Use weight_sync='colocated_state_dict' "
                    "for multi-GPU LoRA runs (it all-gathers via "
                    "get_model_state_dict), or run single-GPU."
                )
            from viberl.training.lora import extract_lora_state_dict
            adapter_sd = extract_lora_state_dict(self._model)
            return WeightBundle(
                mode="lora_adapter_only",
                version=self.current_version,
                state_dict=adapter_sd,
            )

        if mode == "cuda_ipc":
            raise BackendError(
                "FSDP2Backend.get_current_weights: weight_sync='cuda_ipc' is "
                "reserved for cross-process IPC (Phase 1) and not yet wired. "
                "For same-process viberl (Phase 0.5 default), use "
                "weight_sync='colocated_state_dict'."
            )
        if mode == "bucketed_nccl":
            raise BackendError(
                "FSDP2Backend.get_current_weights: weight_sync='bucketed_nccl' "
                "is reserved for multi-node NCCL broadcast (Phase 1) and not "
                "yet wired. For same-process viberl (Phase 0.5 default), use "
                "weight_sync='colocated_state_dict'."
            )
        raise BackendError(
            f"FSDP2Backend.get_current_weights: unknown weight_sync mode={mode!r}. "
            f"See viberl.core.config.WeightSyncMode."
        )

    async def save_hf_export(self, path: str) -> None:
        """Export the policy in HuggingFace format (safetensors + config + tokenizer).

        Produces a directory at ``path`` that ``transformers``
        can load directly with ``AutoModelForCausalLM.from_pretrained``.
        Useful for shipping a checkpoint to vLLM / inference servers
        without the raw torch.save round-trip.

        Mechanics:
          1. Gather the full state_dict (FSDP2 → rank 0 unsharded).
          2. ``model.save_pretrained(path, state_dict=sd, safe_serialization=True)``.
          3. ``tokenizer.save_pretrained(path)`` so the load path has
             everything it needs.

        For 7B+ models on a single host this materializes ~14 GB on rank
        0 — same memory cost as save_checkpoint. Multi-rank sharded
        export is Phase-2 work (mirrors save_checkpoint's TODO).
        """
        import os
        os.makedirs(path, exist_ok=True)
        sd = await _gather_full_state_dict(self._model, self._is_distributed)
        # The FSDP2 wrap wraps self._model; ``save_pretrained`` reads
        # config from the underlying module and writes safetensors. We
        # pass ``state_dict=sd`` so the FSDP-aware all-gathered version
        # is what gets serialized (default would re-call state_dict on
        # the wrapper, which already works post-gather but is more
        # explicit this way).
        target_module = self._model
        # PEFT-wrapped models (LoRA) export as the merged base + adapter.
        # If the user wants the adapter only, they should save the
        # adapter via PEFT's own ``model.save_pretrained``; we always
        # emit the materialized full model here.
        if hasattr(target_module, "save_pretrained"):
            target_module.save_pretrained(
                path,
                state_dict=sd,
                safe_serialization=True,
            )
        else:
            raise BackendError(
                f"FSDP2Backend.save_hf_export: model class "
                f"{type(target_module).__name__} has no save_pretrained. "
                f"Expected a transformers AutoModel; if you wrapped a "
                f"non-HF model, export it manually."
            )
        if hasattr(self._tokenizer, "save_pretrained"):
            self._tokenizer.save_pretrained(path)
        logger.info("FSDP2Backend: exported HF-format model to %s", path)

    async def save_checkpoint(self, path: str) -> None:
        """Write a single-file checkpoint with model + optimizer + step_count + RNG.

        Phase B-1 format: a flat ``torch.save`` dict at ``path``. Multi-GPU
        FSDP2 currently materializes the full state_dict on rank 0 and saves
        from there — fine for ≤7B; will OOM the rank-0 host for very large
        models. Phase 2 will switch to per-rank sharded files (verl's
        pattern); the load path is forward-compatible because we read keys
        defensively.
        """
        import os
        import random as _random

        import numpy as _np

        # Atomic write: write to a tmp path, fsync, rename. A
        # SIGKILL during torch.save would otherwise leave a half-written
        # file at ``path`` that a later load_checkpoint may partially
        # consume. os.replace is atomic on POSIX (and Windows since
        # Python 3.3 with NTFS).
        tmp_path = f"{path}.tmp"
        # Capture provenance (git commit + dirty flag, wandb
        # run id) so a resumed run can stitch its history continuously.
        # Best-effort — failures don't block the save.
        provenance: dict[str, Any] = {}
        try:
            import subprocess
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True, check=False, timeout=2.0,
            )
            if commit.returncode == 0:
                provenance["git_commit"] = commit.stdout.strip()
            dirty = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True, text=True, check=False, timeout=2.0,
            )
            if dirty.returncode == 0:
                provenance["git_dirty"] = bool(dirty.stdout.strip())
        except Exception:  # noqa: BLE001 — best-effort
            pass
        try:
            import os as _os
            wandb_id = _os.environ.get("WANDB_RUN_ID")
            if wandb_id:
                provenance["wandb_run_id"] = wandb_id
        except Exception:  # noqa: BLE001
            pass

        # Wrap save+rename in try/finally so a partial ``.tmp`` is removed
        # on any exception (OOM during state_dict materialization, disk
        # full, SIGKILL between torch.save and os.replace, ...). Without
        # this, repeated checkpoint failures leak orphaned .tmp files.
        try:
            torch.save(
                {
                    "model": self._model.state_dict(),
                    "optimizer": self._optimizer.state_dict(),
                    "step_count": self._step_count,
                    "rng_state": torch.random.get_rng_state(),
                    "cuda_rng_state": (
                        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                    ),
                    # numpy + python RNG so envs / reward fns that use them
                    # resume deterministically.
                    "numpy_rng_state": _np.random.get_state(),
                    "python_rng_state": _random.getstate(),
                    "schema_version": 1,  # bump on breaking change
                    # Provenance — empty dict is fine if git/wandb absent.
                    "provenance": provenance,
                    # Persist scheduler state so resume continues the LR
                    # schedule from the same step (otherwise warmup re-runs).
                    # ``getattr`` because some test paths bypass __init__.
                    "scheduler": (
                        getattr(self, "_scheduler", None).state_dict()
                        if getattr(self, "_scheduler", None) is not None else None
                    ),
                },
                tmp_path,
            )
            # Best-effort fsync the data file before rename.
            try:
                with open(tmp_path, "rb") as _fh:
                    os.fsync(_fh.fileno())
            except OSError:
                pass
            os.replace(tmp_path, path)
        except BaseException:
            # Clean up any partial tmp; re-raise so the caller knows the
            # save failed. ``BaseException`` rather than ``Exception`` so
            # SIGINT / SystemExit also clean up.
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise

    async def load_checkpoint(self, path: str, *, force_load_incompatible: bool = False) -> None:
        """Inverse of ``save_checkpoint``. Restores model, optimizer, step
        count, and RNG state. ``model`` and ``optimizer`` MUST already be
        constructed (by ``__init__``) — load_checkpoint does not create
        them. So the typical flow is:

            backend = FSDP2Backend(cfg)             # builds skeleton
            await backend.load_checkpoint(path)     # restores tensors

        Behavior:
          - **Schema is strict** — loading a checkpoint with an unknown
            ``schema_version`` (or one missing entirely) raises
            ``BackendError``. Pass ``force_load_incompatible=True`` to
            override (with a loud warning). Fail-closed prevents silent
            half-resume when a future schema change adds mandatory fields.
          - **Loaded to CPU** then copied onto the model's device by
            ``load_state_dict`` — avoids materializing the full
            optimizer state on a single GPU at once, which OOMs on 7B+.
          - Strict load by default; if you LoRA-trained then load a non-LoRA
            checkpoint (or vice versa) you'll get a clear shape-mismatch
            error from ``load_state_dict`` rather than a silent partial load.
        """
        import os
        if not os.path.exists(path):
            raise BackendError(
                f"FSDP2Backend.load_checkpoint: file {path!r} does not exist."
            )
        # Load to CPU first. load_state_dict will iterate and
        # transfer tensors onto the model's device per-key, keeping peak
        # GPU memory close to model_size + adam_state instead of 3× that.
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

        # Schema check — fail-closed.
        ckpt_schema = ckpt.get("schema_version")
        if ckpt_schema != 1:
            msg = (
                f"FSDP2Backend.load_checkpoint: checkpoint schema_version="
                f"{ckpt_schema!r} but this code understands version 1. "
                f"Loading without an explicit override would risk a half-"
                f"resumed run (missing fields silently default). "
                f"Pass force_load_incompatible=True to override."
            )
            if not force_load_incompatible:
                raise BackendError(msg)
            logger.warning("%s [override active]", msg)

        if "model" in ckpt:
            self._model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            self._optimizer.load_state_dict(ckpt["optimizer"])
        if "step_count" in ckpt:
            self._step_count = int(ckpt["step_count"])
        # Restore scheduler state so warmup doesn't restart on resume.
        if ckpt.get("scheduler") is not None and getattr(self, "_scheduler", None) is not None:
            try:
                self._scheduler.load_state_dict(ckpt["scheduler"])
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "FSDP2Backend.load_checkpoint: scheduler state restore "
                    "failed: %r — schedule will restart from step 0.", exc,
                )
        if ckpt.get("rng_state") is not None:
            torch.random.set_rng_state(ckpt["rng_state"])
        if ckpt.get("cuda_rng_state") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
        # Restore numpy + python random for full reproducibility.
        if ckpt.get("numpy_rng_state") is not None:
            try:
                import numpy as _np
                _np.random.set_state(ckpt["numpy_rng_state"])
            except Exception as exc:  # noqa: BLE001
                logger.warning("FSDP2Backend.load_checkpoint: numpy RNG restore failed: %r", exc)
        if ckpt.get("python_rng_state") is not None:
            try:
                import random as _random
                _random.setstate(ckpt["python_rng_state"])
            except Exception as exc:  # noqa: BLE001
                logger.warning("FSDP2Backend.load_checkpoint: python RNG restore failed: %r", exc)
        logger.info(
            "FSDP2Backend: loaded checkpoint from %s (step_count=%d)",
            path, self._step_count,
        )

    async def shutdown(self) -> None:
        # Drop the ref model alongside the policy. Previously
        # only ``_model`` and ``_optimizer`` were nulled, so a long-
        # running process that recreated FSDP2Backend (e.g. for
        # multi-stage training) leaked one ref-model copy per cycle.
        # We always assign None and best-effort empty_cache; the
        # try/finally guards against torch.distributed.destroy raising
        # mid-shutdown.
        self._model = None  # type: ignore[assignment]
        self._ref_model = None
        self._optimizer = None  # type: ignore[assignment]
        try:
            if torch.distributed.is_initialized():
                try:
                    torch.distributed.destroy_process_group()
                except Exception:  # noqa: BLE001 — destroy can race with workers
                    pass
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _build_lr_scheduler(optimizer, training_config):
    """Build a ``torch.optim.lr_scheduler.LambdaLR`` matching the config.

    Three shapes, all with linear warmup over the first ``warmup_steps``:
      - constant: peak after warmup, then flat
      - cosine: cosine-decay from peak to ``min_lr_factor * peak``
      - linear: linear-decay from peak to ``min_lr_factor * peak``

    Returns the scheduler or None if `num_steps <= warmup_steps` (no
    decay window — degenerate config).
    """
    import math
    from torch.optim.lr_scheduler import LambdaLR

    warmup = max(0, int(training_config.warmup_steps))
    total = max(1, int(training_config.num_steps))
    decay_steps = max(1, total - warmup)
    min_factor = float(training_config.min_lr_factor)
    shape = training_config.lr_scheduler_type

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            # Linear warmup from 0 to 1 over [0, warmup).
            return float(step + 1) / float(max(1, warmup))
        if shape == "constant":
            return 1.0
        progress = float(step - warmup) / float(decay_steps)
        progress = max(0.0, min(1.0, progress))
        if shape == "cosine":
            # 0.5 * (1 + cos(pi * progress)) → 1.0 at 0, 0.0 at 1
            decayed = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_factor + (1.0 - min_factor) * decayed
        if shape == "linear":
            return min_factor + (1.0 - min_factor) * (1.0 - progress)
        return 1.0

    return LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _p95(values: list[int]) -> float:
    """Approximate 95th percentile (no SciPy dep). Linear-interpolated."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    # rank position for p95 in 1-indexed inclusive terms
    rank = 0.95 * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return float(sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac)


def _find_transformer_layers(model) -> list:
    """Return the list of transformer-block modules in an HF model.

    Walks the standard HF structure: `model.model.layers` for decoder-only
    (Qwen, Llama, Mistral, ...). Returns empty list if the model doesn't
    look like a standard decoder — caller should fall back to whole-model
    wrap only.
    """
    # Most HF CausalLMs have `.model.layers` (Qwen2/3, Llama, Mistral, ...).
    root = getattr(model, "model", None) or model
    layers = getattr(root, "layers", None)
    if layers is None:
        # Some models put them elsewhere — try common alternatives.
        for attr in ("transformer", "decoder", "gpt_neox"):
            sub = getattr(root, attr, None)
            if sub is not None and getattr(sub, "layers", None) is not None:
                layers = sub.layers
                break
    if layers is None:
        return []
    return list(layers)


async def _gather_full_state_dict(model, is_distributed: bool) -> dict:
    """Return a full (unsharded) state_dict, optimized for memory.

    For FSDP2-wrapped models: uses `StateDictOptions(full_state_dict=True,
    cpu_offload=True)`. `cpu_offload=True` is critical at 7B+ scale — without
    it, the gathered tensors sit on the training GPU alongside the sharded
    model and optimizer state, doubling memory pressure for the weight-sync
    window and often OOM'ing. With cpu_offload, the unsharded state_dict
    lives on CPU RAM (cheap, abundant) and the inference server copies
    pages back to GPU as needed.

    For non-wrapped (single-device) models: just calls state_dict() directly.
    No gather needed; tensors stay on the training GPU and the colocated
    vLLM server reads them via `model.load_weights(...)`.

    Runs in a thread when distributed so the (non-trivial) all-gather doesn't
    block the event loop.
    """
    import asyncio

    if not is_distributed:
        return model.state_dict()

    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
    )

    def _gather() -> dict:
        # cpu_offload=True: materialize on CPU, freeing GPU memory during the
        # weight-sync window. For 7B bf16 that's ~14 GB of CPU instead of GPU.
        options = StateDictOptions(full_state_dict=True, cpu_offload=True)
        return get_model_state_dict(model, options=options)

    return await asyncio.to_thread(_gather)


# ---------------------------------------------------------------------------
# Padding helper
# ---------------------------------------------------------------------------

def _pad_batch(
    batch: StepBatch,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad prompt+response sequences; return (ids, response_mask, old_logprobs).

    All three outputs have shape [B, T] where T = max(len(prompt_i) + len(response_i)).
    - ids: int64, padded with pad_token_id.
    - response_mask: float32, 1.0 at response positions, 0.0 elsewhere.
    - old_logprobs: float32, zero-padded; per-token logprob placed at the
      *same index* as the token itself in `ids`. I.e. old_logprobs[prompt_len+i]
      == lp(r_i). The caller (forward/backward pass) is responsible for
      left-shifting by 1 to align with `policy_logprobs` after next-token-
      prediction shift — see _forward_backward_microbatch for the shift.

    Edge cases:
    - Empty batch (no samples): returns empty [0, 1] tensors so downstream
      reshape logic doesn't divide by zero.
    - Any sample with empty response_ids: raises BackendError — this
      indicates the buffer pushed something it shouldn't have.
    """
    full_seqs = [p + r for p, r in zip(batch.prompt_ids, batch.response_ids, strict=True)]
    if not full_seqs:
        return (
            torch.zeros((0, 1), dtype=torch.long),
            torch.zeros((0, 1), dtype=torch.float32),
            torch.zeros((0, 1), dtype=torch.float32),
        )
    # Empty RESPONSE means no loss contribution from this sample → wasted
    # compute; upstream (scheduler/buffer) is supposed to reject these.
    # Catch them here as a belt-and-braces invariant violation rather than
    # training on mask-all-zero garbage.
    if any(len(r) == 0 for r in batch.response_ids):
        raise BackendError(
            "fsdp2._pad_batch: got a sample with empty response_ids. "
            "Training on a prompt-only sample produces no gradient. "
            "Check the upstream Step construction — response_ids must "
            "always contain at least one generated token."
        )
    max_len = max(len(s) for s in full_seqs)

    B = len(full_seqs)  # noqa: N806 — batch-size variable; uppercase is ML convention
    ids = torch.full((B, max_len), pad_token_id, dtype=torch.long)
    response_mask = torch.zeros((B, max_len), dtype=torch.float32)
    old_lp = torch.zeros((B, max_len), dtype=torch.float32)

    for i, (full, resp_ids, resp_lp) in enumerate(
        zip(full_seqs, batch.response_ids, batch.old_logprobs, strict=True)
    ):
        ids[i, : len(full)] = torch.tensor(full, dtype=torch.long)
        prompt_len = len(full) - len(resp_ids)
        response_mask[i, prompt_len : prompt_len + len(resp_ids)] = 1.0
        old_lp[i, prompt_len : prompt_len + len(resp_lp)] = torch.tensor(
            resp_lp, dtype=torch.float32
        )
    return ids, response_mask, old_lp


# Protocol conformance check.
_: type[TrainingBackend] = FSDP2Backend  # type: ignore[assignment,misc]
