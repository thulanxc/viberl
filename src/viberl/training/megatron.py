"""
viberl.training.megatron — Megatron-Core training backend (TP-only v1).

Implements the ``TrainingBackend`` Protocol on top of Megatron-Core's
``GPTModel`` + ``DistributedOptimizer`` + ``forward_backward_func``
schedule. Reuses ``viberl.training.losses.unified_pg_loss`` as the
loss math — Megatron just supplies the parallelism + microbatch
plumbing.

**Scope of v1**:

* Tensor parallelism (any TP world size).
* Single pipeline stage (PP=1) — multi-stage 1F1B / interleaved
  schedules are deferred to Phase 2 because they require careful
  loss aggregation across stages and a non-trivial input-id
  generator. The skeleton hardens against PP > 1 at construction.
* Data parallelism is implicit (DP = world_size / TP).
* No context parallel (CP=1), no expert parallel (EP=1), no MoE.
* No FP8 path. No memory offload. No async checkpointing.
* HF model loading + state-dict export delegated to ``mbridge``.

**What you get**:

* Real Megatron-Core training loop driven by the same ``Trainer``
  that drives FSDP2.
* Same loss function, same metrics, same KL controller wiring.
* HF-named state dict for vLLM weight sync via the colocated path
  (``InferenceConfig.weight_sync='colocated_state_dict'``).

**What's hardcoded** (in keeping with the convergent settings across
verl / slime / NeMo-RL / AReaL — deviating here causes silent
correctness bugs, so the user should not be exposed to these knobs):

* ``order='tp-cp-ep-dp-pp'`` — all three frameworks use this.
* ``calculate_per_token_loss=True`` — NeMo-RL pattern; lets
  ``unified_pg_loss`` return a user-meaningful loss without us
  threading num_microbatches into it.
* ``use_distributed_optimizer=True`` — DistributedOptimizer is
  required for memory-tractable 7B+ training.
* ``variable_seq_lengths=True`` on the ``TransformerConfig`` —
  enables dynamic seq length per microbatch (needed because rollout
  trajectories are ragged).
* ``parallel_output=True`` on ``GPTModel`` — keeps logits
  TP-sharded so we don't pay an extra all-gather to re-shard them
  for the loss.

Used by: viberl.trainer._make_training_backend when backend='megatron'.
Uses: torch, megatron-core (lazy), mbridge (lazy), viberl.training.losses,
viberl.training.megatron_utils.{parallel,tp_gather,hf_convert,loss_wrap}.
"""
from __future__ import annotations

import logging
from typing import Any

import torch

from viberl.core.config import (
    InferenceConfig,
    LossConfig,
    ModelConfig,
    TrainingConfig,
)
from viberl.core.errors import BackendError
from viberl.core.types import StepBatch
from viberl.inference.base import WeightBundle
from viberl.training.backend import LossOutput, TrainingBackend
from viberl.training.losses import compute_advantages
from viberl.training.megatron_utils.hf_convert import (
    build_bridge,
    export_megatron_to_hf,
    load_hf_weights_into_megatron,
)
from viberl.training.megatron_utils.loss_wrap import (
    MicrobatchInputs,
    make_loss_callback,
)
from viberl.training.megatron_utils.parallel import (
    destroy_megatron_parallel,
    get_data_parallel_group,
    init_distributed_if_needed,
    init_megatron_parallel,
    is_pipeline_last_stage,
    require_megatron,
)

logger = logging.getLogger(__name__)


class MegatronBackend:
    """Megatron-Core training backend, TP-only v1.

    Args mirror ``FSDP2Backend`` so ``Trainer._make_training_backend``
    can swap between them based on ``TrainingConfig.backend``.

    Construction order (each step is load-bearing — see comments):
        1. ``init_distributed_if_needed`` — bring up torch.distributed.
        2. ``init_megatron_parallel`` — Megatron parallel state + seed.
        3. ``build_bridge`` — mbridge AutoBridge for the HF model.
        4. Build ``GPTModel`` via the bridge's provider.
        5. Wrap in DDP (``DistributedDataParallel``) — required for
           Megatron's ``finalize_model_grads_func`` hooks.
        6. ``load_hf_weights_into_megatron`` — copy HF safetensors into
           the constructed model.
        7. Build optimizer (``DistributedOptimizer``).
        8. Build LR scheduler (``OptimizerParamScheduler``).
        9. Register training hooks (``finalize_model_grads_func``,
           ``no_sync_func``, ``grad_sync_func``).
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
        self._runtime_kl_coef: float | None = None
        self._last_grad_norm: float | None = None

        # v1 hard-validation: PP / CP / EP > 1 not supported. Cross-config
        # validator already catches this, but we re-check at construction
        # for the case where a backend is built directly (tests).
        if training_config.megatron_pipeline_model_parallel_size != 1:
            raise BackendError(
                "MegatronBackend v1 is TP-only. "
                f"megatron_pipeline_model_parallel_size="
                f"{training_config.megatron_pipeline_model_parallel_size} "
                "is not supported (set to 1)."
            )
        if training_config.megatron_context_parallel_size != 1:
            raise BackendError(
                "MegatronBackend v1 does not support context parallel. "
                "Set megatron_context_parallel_size=1."
            )
        if training_config.megatron_expert_model_parallel_size != 1:
            raise BackendError(
                "MegatronBackend v1 does not support expert parallel. "
                "Set megatron_expert_model_parallel_size=1."
            )
        if training_config.lora_enabled:
            raise BackendError(
                "MegatronBackend v1 does not support LoRA. Use FSDP2 for "
                "LoRA training: set TrainingConfig.backend='fsdp2'."
            )

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        self._dtype = dtype_map[model_config.dtype]
        self._param_dtype = self._dtype

        # 1. Distributed bootstrap.
        init_distributed_if_needed()

        # 2. Megatron parallel state + TP seed.
        init_megatron_parallel(
            tensor_model_parallel_size=training_config.megatron_tensor_model_parallel_size,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            seed=training_config.seed,
        )

        # 3-5. Bridge → model → DDP wrap. ``mbridge`` exposes:
        #   bridge.get_model(...)  -> list[GPTModel] (one per VPP chunk)
        #   bridge.set_extra_args(...)  -> override TransformerConfig
        # We force the cross-framework-convergent settings here.
        self._bridge = build_bridge(model_config.name, dtype=self._dtype)
        self._bridge.set_extra_args(
            tensor_model_parallel_size=training_config.megatron_tensor_model_parallel_size,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            sequence_parallel=(
                training_config.megatron_tensor_model_parallel_size > 1
            ),
            params_dtype=self._param_dtype,
            pipeline_dtype=self._param_dtype,
            bf16=self._dtype == torch.bfloat16,
            fp16=self._dtype == torch.float16,
            calculate_per_token_loss=training_config.megatron_per_token_loss,
            variable_seq_lengths=True,  # ragged trajectories
            parallel_output=True,       # keep logits TP-sharded
            use_cpu_initialization=False,
        )
        # 4-5. Build the model (returns list of GPTModel chunks; for PP=1
        # we always have a single-element list).
        logger.info(
            "MegatronBackend: building GPTModel for %s (TP=%d, dtype=%s)",
            model_config.name,
            training_config.megatron_tensor_model_parallel_size,
            model_config.dtype,
        )
        self._model_chunks: list[Any] = self._bridge.get_model(
            wrap_with_ddp=True,
            virtual_pipeline_model_parallel_size=None,
        )
        if len(self._model_chunks) != 1:
            raise BackendError(
                f"MegatronBackend v1: expected 1 model chunk (PP=1) but got "
                f"{len(self._model_chunks)}. The bridge returned a multi-chunk "
                f"layout — likely virtual_pipeline_model_parallel_size leaked "
                f"in from somewhere."
            )
        self._model = self._model_chunks[0]
        self._device = next(self._model.parameters()).device

        # 6. Load HF safetensors.
        load_hf_weights_into_megatron(
            self._bridge, self._model, model_config.name,
        )

        # 7. Optimizer (DistributedOptimizer).
        self._optimizer = self._build_optimizer()

        # 8. LR scheduler.
        self._lr_scheduler = self._build_lr_scheduler()

        # 9. Wire training hooks on the model's TransformerConfig.
        # Both must be set AFTER the optimizer is built so we can
        # reference ``optimizer.scale_loss``. verl's
        # ``register_megatron_training_hooks`` (megatron_utils.py:
        # 1312-1347) is the canonical reference. Without these:
        #   - ``finalize_model_grads_func``: embedding grads aren't
        #     reduced across PP boundaries (no-op for PP=1, but a
        #     latent bug if PP>1 lands later).
        #   - ``grad_scale_func``: MoE aux losses + MTP losses won't
        #     be scaled by the optimizer's loss scale (no-op for
        #     bf16 dense models, but breaks fp16 / future MoE).
        self._wire_training_hooks()

        # Cache HF vocab size for pad-removal on export. Read from the
        # bridge's stored hf_config (set by ``from_pretrained``).
        try:
            self._hf_vocab_size = int(self._bridge.hf_config.vocab_size)
        except AttributeError:
            self._hf_vocab_size = None  # type: ignore[assignment]

        # Cache pad_token_id for ``_build_microbatch_inputs``. Megatron
        # GPTModel doesn't carry a tokenizer; we load the HF tokenizer
        # once here so padded positions get the model's actual pad
        # token (or 0 if the tokenizer defines none — same fallback
        # FSDP2 uses).
        try:
            from transformers import AutoTokenizer  # type: ignore[import-untyped]
            tok = AutoTokenizer.from_pretrained(
                model_config.name, trust_remote_code=model_config.trust_remote_code,
            )
            self._pad_token_id = int(
                tok.pad_token_id if tok.pad_token_id is not None else 0
            )
        except Exception as exc:  # noqa: BLE001 — tokenizer load is best-effort
            logger.warning(
                "MegatronBackend: tokenizer load failed (%r); pad_token_id=0.",
                exc,
            )
            self._pad_token_id = 0

    # ------------------------------------------------------------------
    # Internal builders
    # ------------------------------------------------------------------

    def _build_optimizer(self) -> Any:
        """Construct a Megatron ``DistributedOptimizer`` for the model.

        Mirrors the convergent settings across verl/slime/NeMo-RL: Adam,
        DistributedOptimizer=True, dtype-aware (bf16/fp16/fp32).
        """
        mcore = require_megatron()
        from megatron.core.optimizer import (  # type: ignore[import-untyped]
            OptimizerConfig,
            get_megatron_optimizer,
        )

        opt_cfg = OptimizerConfig(
            optimizer="adam",
            lr=self._training_cfg.learning_rate,
            min_lr=self._training_cfg.learning_rate * self._training_cfg.min_lr_factor,
            weight_decay=self._training_cfg.weight_decay,
            clip_grad=self._training_cfg.grad_clip,
            adam_beta1=0.9,
            adam_beta2=0.95,
            adam_eps=1e-8,
            use_distributed_optimizer=self._training_cfg.megatron_use_distributed_optimizer,
            bf16=self._dtype == torch.bfloat16,
            fp16=self._dtype == torch.float16,
            params_dtype=self._param_dtype,
            # fp16 needs a loss scaler; Megatron handles it via these
            # initial / min loss-scale knobs. bf16 ignores them.
            initial_loss_scale=2.0**15,
            min_loss_scale=1.0,
        )
        # ``model_chunks=`` is the modern Megatron API (>=0.7). The old
        # ``model=`` form was removed; we don't try both. Pin
        # megatron-core>=0.14 in pyproject so this is always valid.
        return get_megatron_optimizer(config=opt_cfg, model_chunks=self._model_chunks)

    def _reduce_metrics_across_dp(self, metrics: dict[str, float]) -> dict[str, float]:
        """All-reduce metric scalars across the DP group (mean).

        No-op when DP=1 or distributed isn't initialized. Sorts keys
        before pack so all ranks reduce the same vector — without that
        an asymmetric metric set across ranks would deadlock the
        all-reduce. ``losses_reduced`` is uniform across DP for PP=1
        (the schedule produces the same dict shape), but defensive
        sort costs nothing.
        """
        import torch.distributed as dist
        if not metrics or not dist.is_available() or not dist.is_initialized():
            return metrics
        try:
            dp_group = get_data_parallel_group()
        except Exception:  # noqa: BLE001 — Megatron not initialized yet
            return metrics
        if dist.get_world_size(dp_group) <= 1:
            return metrics
        keys = sorted(metrics.keys())
        device = self._device if hasattr(self, "_device") else torch.device("cpu")
        vals = torch.tensor(
            [metrics[k] for k in keys], dtype=torch.float64, device=device,
        )
        dist.all_reduce(vals, op=dist.ReduceOp.SUM, group=dp_group)
        vals /= dist.get_world_size(dp_group)
        return {k: float(vals[i].item()) for i, k in enumerate(keys)}

    def _wire_training_hooks(self) -> None:
        """Attach ``finalize_model_grads_func`` and ``grad_scale_func``
        to the model's TransformerConfig, AFTER optimizer construction.

        Mirrors verl's ``register_megatron_training_hooks``. We skip
        ``no_sync_func`` / ``grad_sync_func`` because they're only
        meaningful when ``overlap_grad_reduce=True`` and v1 leaves
        that at the mbridge default (False).
        """
        mcore = require_megatron()
        # Locate the TransformerConfig the model was built with. Megatron
        # exposes it via ``mcore.utils.get_model_config(model)`` in newer
        # versions; for older builds it's stashed on ``model.config``.
        get_cfg = getattr(mcore.utils, "get_model_config", None)
        config = get_cfg(self._model) if get_cfg is not None else getattr(
            self._model, "config", None,
        )
        if config is None:
            logger.warning(
                "MegatronBackend: cannot locate TransformerConfig on the "
                "wrapped model; training hooks will not be wired. PP=1 + "
                "bf16 dense models tolerate this; flip megatron-core to "
                ">=0.14 if you need stricter behavior."
            )
            return
        finalize_fn = getattr(mcore.distributed, "finalize_model_grads", None)
        if finalize_fn is not None:
            config.finalize_model_grads_func = finalize_fn
        scale_fn = getattr(self._optimizer, "scale_loss", None)
        if scale_fn is not None:
            config.grad_scale_func = scale_fn

    def _build_lr_scheduler(self) -> Any:
        """Megatron's ``OptimizerParamScheduler`` — linear warmup + decay."""
        from megatron.core.optimizer_param_scheduler import (  # type: ignore[import-untyped]
            OptimizerParamScheduler,
        )

        decay_style_map = {
            "constant": "constant",
            "cosine": "cosine",
            "linear": "linear",
        }
        decay_style = decay_style_map[self._training_cfg.lr_scheduler_type]

        return OptimizerParamScheduler(
            optimizer=self._optimizer,
            init_lr=0.0,
            max_lr=self._training_cfg.learning_rate,
            min_lr=self._training_cfg.learning_rate * self._training_cfg.min_lr_factor,
            lr_warmup_steps=self._training_cfg.warmup_steps,
            lr_decay_steps=self._training_cfg.num_steps,
            lr_decay_style=decay_style,
            start_wd=self._training_cfg.weight_decay,
            end_wd=self._training_cfg.weight_decay,
            wd_incr_steps=self._training_cfg.num_steps,
            wd_incr_style="constant",
        )

    # ------------------------------------------------------------------
    # Protocol
    # ------------------------------------------------------------------

    @property
    def current_version(self) -> str:
        return f"megatron-step-{self._step_count}"

    def set_kl_coef(self, coef: float) -> None:
        self._runtime_kl_coef = float(coef)

    async def forward_backward(self, batch: StepBatch) -> LossOutput:
        """Microbatched forward+backward via Megatron's schedule.

        Layout matches FSDP2: compute advantages over the FULL batch
        first (so GRPO grouping sees all members), then split into
        microbatches and feed Megatron's ``forward_backward_func``.
        """
        if batch.size == 0:
            return LossOutput(
                loss=torch.zeros((), requires_grad=False),
                metrics={"batch_size": 0.0},
            )

        # 1. Full-batch advantage computation (GRPO-aware).
        advantages_np = compute_advantages(
            batch.rewards,
            group_ids=batch.group_ids,
            config=self._loss_cfg,
        )
        if getattr(self._training_cfg, "advantage_whitening", True):
            mean = advantages_np.mean()
            std = advantages_np.std() + 1e-8
            advantages_np = (advantages_np - mean) / std
        advantages_t = torch.from_numpy(advantages_np).to(
            device=self._device, dtype=torch.float32,
        )

        # 2. Microbatch plan.
        mbs = max(1, self._training_cfg.micro_batch_size)
        num_micro = (batch.size + mbs - 1) // mbs

        # 3. Build per-microbatch inputs up front, then hand to Megatron's
        #    schedule via a list-iter. Megatron's no-PP schedule consumes
        #    ``next(data_iterator)`` once per microbatch.
        mb_list: list[MicrobatchInputs] = []
        for mb_idx in range(num_micro):
            start = mb_idx * mbs
            end = min(start + mbs, batch.size)
            if end <= start:
                break
            mb_list.append(self._build_microbatch_inputs(
                batch=batch,
                start=start,
                end=end,
                advantages_slice=advantages_t[start:end],
            ))
        actual_num_micro = len(mb_list)
        if actual_num_micro == 0:
            return LossOutput(
                loss=torch.zeros((), requires_grad=False),
                metrics={"batch_size": 0.0},
            )

        # 4. Zero gradients + zero per-chunk grad buffers (verl
        #    transformer_impl.py:464 — ``optimizer.zero_grad`` alone is
        #    insufficient for Megatron's DDP).
        self._optimizer.zero_grad(set_to_none=True)
        for chunk in self._model_chunks:
            zg = getattr(chunk, "zero_grad_buffer", None)
            if zg is not None:
                zg()

        # 5. Run schedule.
        from megatron.core.pipeline_parallel import (  # type: ignore[import-untyped]
            get_forward_backward_func,
        )
        forward_backward_func = get_forward_backward_func()

        # ``forward_step_func(batch_iter, model)`` — Megatron's expected
        # signature. We close over the per-microbatch inputs so each call
        # to ``next(batch_iter)`` returns a fresh ``MicrobatchInputs``.
        mb_iter = iter(mb_list)

        def forward_step(data_iter, model):
            inputs: MicrobatchInputs = next(data_iter)
            output = self._model_forward(model, inputs)
            loss_fn = make_loss_callback(
                inputs=inputs,
                loss_config=self._loss_cfg,
                runtime_kl_coef=self._runtime_kl_coef,
                num_microbatches=actual_num_micro,
                context_parallel_size=1,
                calculate_entropy=False,
                counter_scale_megatron=self._training_cfg.megatron_per_token_loss,
            )
            return output, loss_fn

        self._model.train()
        try:
            losses_reduced = forward_backward_func(
                forward_step_func=forward_step,
                data_iterator=mb_iter,
                model=self._model_chunks,
                num_microbatches=actual_num_micro,
                seq_length=1,         # Megatron probes shape via p2p comm
                micro_batch_size=1,   # variable_seq_lengths=True overrides
                forward_only=False,
            )
        except Exception:
            # Failure mid-backward: zero partial grads to prevent
            # next step_optimizer from stepping on a half batch.
            self._optimizer.zero_grad(set_to_none=True)
            for chunk in self._model_chunks:
                zg = getattr(chunk, "zero_grad_buffer", None)
                if zg is not None:
                    zg()
            raise

        # 6. Aggregate metrics. ``losses_reduced`` is a list of dicts —
        #    one per microbatch on the last PP stage; empty otherwise.
        #    For PP=1 every rank sees all entries; we then all-reduce
        #    across DP so dashboards on different ranks agree.
        aggregated: dict[str, float] = {}
        if is_pipeline_last_stage() and losses_reduced:
            for mb_metrics in losses_reduced:
                for k, v in mb_metrics.items():
                    aggregated[k] = aggregated.get(k, 0.0) + float(v)
            for k in list(aggregated.keys()):
                aggregated[k] /= actual_num_micro
        # DP-side mean reduction so every rank reports the same
        # numbers. Without this, slime/NeMo-RL's logs disagree across
        # ranks under multi-DP. Verl's ``postprocess_batch_func`` does
        # the equivalent.
        aggregated = self._reduce_metrics_across_dp(aggregated)

        # Loss tensor returned to caller is informational — backward has
        # already run inside the schedule.
        return LossOutput(
            loss=torch.zeros((), requires_grad=False),
            metrics=aggregated,
        )

    async def compute_log_probs(self, batch: StepBatch) -> StepBatch:
        """Recompute ``old_logprobs`` under the current policy (no grad).

        Single-pass forward via the same microbatching path; we don't
        need ``forward_backward_func`` here because ``forward_only=True``
        + a tiny no-op loss callback would still pay the schedule
        overhead.

        TODO Phase 2: thread ``forward_only=True`` through the schedule
        so PP > 1 works. v1 is PP=1 so direct forward is correct.
        """
        if batch.size == 0:
            return batch

        from viberl.training.megatron_utils.tp_gather import (
            parallel_log_probs_from_logits,
        )

        was_training = self._model.training
        self._model.eval()
        recomputed: list[list[float]] = []
        try:
            with torch.no_grad():
                mbs = max(1, self._training_cfg.micro_batch_size)
                for start in range(0, batch.size, mbs):
                    end = min(start + mbs, batch.size)
                    sub_advantages = torch.zeros(end - start, dtype=torch.float32, device=self._device)
                    inputs = self._build_microbatch_inputs(
                        batch=batch,
                        start=start,
                        end=end,
                        advantages_slice=sub_advantages,  # unused in compute_log_probs
                    )
                    parallel_logits = self._model_forward(self._model, inputs)
                    if parallel_logits.shape[1] != inputs.labels.shape[1]:
                        parallel_logits = parallel_logits[:, : inputs.labels.shape[1], :]
                    logp = parallel_log_probs_from_logits(parallel_logits, inputs.labels)
                    # Slice out the response-token logprobs per row to
                    # match StepBatch's list-of-lists contract.
                    for row in range(logp.shape[0]):
                        mask_row = inputs.response_mask[row].bool()
                        recomputed.append(logp[row][mask_row].detach().cpu().tolist())
        finally:
            if was_training:
                self._model.train()

        return batch.model_copy(update={
            "old_logprobs": recomputed,
            # Use ``is not None`` (not ``or``) so an empty list still
            # falls through to old_logprobs as the inference anchor.
            "infer_logprobs": (
                batch.infer_logprobs
                if batch.infer_logprobs is not None
                else batch.old_logprobs
            ),
        })

    async def step_optimizer(self) -> float:
        """Apply gradients via Megatron's ``optimizer.step()`` and step LR sched.

        Megatron's ``DistributedOptimizer.step()`` returns
        ``(update_successful, grad_norm, num_zeros_in_grad)``. For bf16
        ``update_successful`` is always True; for fp16 it can be False
        on overflow. v1 raises on the False case (matches verl's
        deliberate strict policy).
        """
        update_successful, grad_norm, _num_zeros = self._optimizer.step()
        if not update_successful:
            raise BackendError(
                "MegatronBackend.step_optimizer: optimizer.step() reported "
                "update_successful=False. With fp16 this means gradient "
                "overflow; lower learning_rate or switch to bfloat16."
            )
        self._last_grad_norm = float(grad_norm) if grad_norm is not None else None
        # LR scheduler step uses Megatron's ``step(increment=1)``.
        self._lr_scheduler.step(increment=1)
        self._optimizer.zero_grad(set_to_none=True)
        for chunk in self._model_chunks:
            zg = getattr(chunk, "zero_grad_buffer", None)
            if zg is not None:
                zg()
        self._step_count += 1
        # Effective LR. Megatron's ``OptimizerParamScheduler.get_lr``
        # requires a ``param_group`` arg in 0.14+; calling it without
        # args raises TypeError. Read from the optimizer directly,
        # which verl/AReaL also do (verl optimizer.py:116, AReaL
        # megatron_engine.py:668).
        for pg in self._optimizer.param_groups:
            return float(pg["lr"])
        return float(self._training_cfg.learning_rate)

    async def get_current_weights(self) -> WeightBundle:
        """Materialize a ``{hf_name: tensor}`` bundle for vLLM.

        Always uses the ``colocated_state_dict`` mode for v1: the
        Megatron model and the inference engine live in the same
        process, so we hand off a Python dict directly. Cross-process
        modes (``cuda_ipc``, ``bucketed_nccl``) raise — they need a
        Phase-2 NCCL bridge that v1 doesn't ship.
        """
        if self._inference_cfg.weight_sync != "colocated_state_dict":
            raise BackendError(
                f"MegatronBackend v1 only supports "
                f"weight_sync='colocated_state_dict'; got "
                f"{self._inference_cfg.weight_sync!r}. Cross-process "
                f"weight transports for Megatron require the Phase-2 "
                f"NCCL bridge."
            )
        sd = export_megatron_to_hf(
            self._bridge, self._model, hf_vocab_size=self._hf_vocab_size,
        )
        return WeightBundle(
            mode="colocated_state_dict",
            state_dict=sd,
            version=self.current_version,
        )

    async def save_checkpoint(self, path: str) -> None:
        """Persist the model + optimizer in Megatron distributed format.

        Uses ``megatron.core.dist_checkpointing.save`` — the same path
        slime / NeMo-RL / verl all use. The resulting checkpoint is
        topology-aware (sharded by TP/PP/DP) so a future load with a
        different parallelism layout requires the
        ``FullyParallelLoadStrategyWrapper`` — out of v1 scope.
        """
        from megatron.core import dist_checkpointing  # type: ignore[import-untyped]
        from megatron.core.dist_checkpointing.strategies.fully_parallel import (  # type: ignore[import-untyped]
            FullyParallelSaveStrategyWrapper,
        )
        from megatron.core.dist_checkpointing.serialization import (  # type: ignore[import-untyped]
            get_default_save_sharded_strategy,
        )

        sharded_state_dict = self._model.sharded_state_dict()
        # Optimizer state is sharded too — important for resuming with
        # the same TP/PP topology.
        optim_sd = self._optimizer.sharded_state_dict(sharded_state_dict)
        sharded_state_dict["optimizer"] = optim_sd
        sharded_state_dict["step"] = self._step_count

        save_strategy = get_default_save_sharded_strategy("torch_dist")
        save_strategy = FullyParallelSaveStrategyWrapper(
            save_strategy, get_data_parallel_group(),
        )
        dist_checkpointing.save(
            sharded_state_dict, path, sharded_strategy=save_strategy,
        )
        # Barrier so no rank reads from ``path`` before all writers
        # finish. Without this a follow-up load_checkpoint racing
        # against a slow writer can see partial state.
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        logger.info("MegatronBackend: saved checkpoint to %s", path)

    async def shutdown(self) -> None:
        """Tear down parallel state. Idempotent."""
        try:
            destroy_megatron_parallel()
        except Exception as exc:  # noqa: BLE001 — best-effort cleanup
            logger.warning("MegatronBackend.shutdown: %r", exc)

    # ------------------------------------------------------------------
    # Internal: microbatch construction + forward
    # ------------------------------------------------------------------

    def _build_microbatch_inputs(
        self,
        *,
        batch: StepBatch,
        start: int,
        end: int,
        advantages_slice: torch.Tensor,
    ) -> MicrobatchInputs:
        """Pad rows ``[start:end]`` and assemble a ``MicrobatchInputs``.

        ``advantages_slice`` must already be the slice for ``[start:end]``
        — caller is responsible. Avoids an extra slice + the previous
        conditional that mixed full-batch and per-microbatch shapes.
        """
        # Same padding logic as fsdp2._pad_batch but inlined here so we
        # don't import the FSDP2 backend.
        pad_id = self._pad_token_id  # cached from HF tokenizer in __init__
        prompt = batch.prompt_ids[start:end]
        response = batch.response_ids[start:end]
        old_lp = batch.old_logprobs[start:end]
        full_lens = [len(p) + len(r) for p, r in zip(prompt, response, strict=True)]
        max_len = max(full_lens)

        B = end - start  # noqa: N806
        ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=self._device)
        response_mask = torch.zeros((B, max_len), dtype=torch.float32, device=self._device)
        old_lp_t = torch.zeros((B, max_len), dtype=torch.float32, device=self._device)
        for i, (p, r, lp) in enumerate(zip(prompt, response, old_lp, strict=True)):
            seq = p + r
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self._device)
            response_mask[i, len(p) : len(p) + len(r)] = 1.0
            old_lp_t[i, len(p) : len(p) + len(lp)] = torch.tensor(
                lp, dtype=torch.float32, device=self._device,
            )

        # Next-token shift: model emits logit[i] = log P(tok[i+1]).
        # Drop the last position from labels/mask/old_lp so they align
        # with the shifted logits.
        labels = ids[:, 1:]
        response_mask = response_mask[:, 1:]
        old_lp_t = old_lp_t[:, 1:]

        ref_lp = None  # v1 doesn't run a separate Megatron ref model
        infer_lp = None  # could populate from batch.infer_logprobs if recompute_for_metrics_only is set; v2

        return MicrobatchInputs(
            input_ids=ids,
            labels=labels,
            response_mask=response_mask,
            old_logprobs=old_lp_t,
            advantages=advantages_slice,
            ref_logprobs=ref_lp,
            infer_logprobs=infer_lp,
            model_versions=batch.model_versions[start:end] if batch.model_versions else None,
            version_index=batch.version_index,
        )

    def _model_forward(self, model: Any, inputs: MicrobatchInputs) -> torch.Tensor:
        """Run one forward pass through the Megatron ``GPTModel``.

        Returns ``parallel_logits`` (vocab-parallel shard, last dim is
        the local vocab slice). Position ids and attention mask are
        derived from input shape; Megatron's GPTModel handles RoPE +
        causal mask internally given the shape.
        """
        input_ids = inputs.input_ids
        # Megatron GPTModel uses 0-based position ids (per-row) and a
        # broadcasted causal attention mask.
        seq_len = input_ids.shape[1]
        position_ids = torch.arange(
            seq_len, dtype=torch.long, device=input_ids.device,
        ).unsqueeze(0).expand_as(input_ids)
        # ``attention_mask=None`` lets Megatron fall back to its
        # internal causal mask. We use this rather than passing one
        # because the shape Megatron expects (``[1,1,T,T]`` triangular)
        # differs from HF's per-token mask.
        return model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=None,
        )


# Sanity Protocol-conformance check.
_: type[TrainingBackend] = MegatronBackend  # type: ignore[assignment,misc]
