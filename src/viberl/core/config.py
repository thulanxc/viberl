"""
viberl.core.config — all user-facing configs, flat and typed.

One config class per concern. Composition happens in ViberlConfig (the top level).
No deep Hydra hierarchies. No dynamic key lookup. Every field is typed.

Load from YAML:
    ViberlConfig.from_yaml("examples/gsm8k/config.yaml")

Build programmatically:
    ViberlConfig(
        model=ModelConfig(name="Qwen/Qwen2.5-7B-Instruct"),
        training=TrainingConfig(learning_rate=1e-6),
        ...
    )

Used by: trainer, cli, buffer, losses, inference, training backends.
Uses: pydantic v2, pyyaml.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from viberl.core.errors import ConfigError

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(description="HF model id, e.g. 'Qwen/Qwen2.5-7B-Instruct'.")
    tokenizer_name: str | None = None  # defaults to `name`
    trust_remote_code: bool = False
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

TrainingBackendName = Literal["fsdp2", "megatron", "mock"]


class TrainingConfig(BaseModel):
    """Optimizer + backend + parallelism choices for the training side.

    Backends:
        "mock"      — CPU-only no-op backend. For tests and the minimal_mock example.
        "fsdp2"     — PyTorch FSDP2. Single-GPU or multi-GPU DP (via fully_shard).
        "megatron"  — Megatron-Core. Skeleton in Phase 1; full impl is Phase 2.

    LoRA: set `lora_enabled=True` to wrap the model with PEFT LoRA. Reduces
    trainable parameters + enables sub-millisecond weight sync via the
    `lora_adapter_only` inference weight_sync mode.

    Most numeric defaults below are conservative starting points that have
    not been exhaustively tuned; they are flagged with `# TODO: verify` where
    we are least sure. If you run viberl on real hardware and find better
    values, please update the default and log the finding in experiences.md.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    backend: TrainingBackendName = "fsdp2"
    num_gpus: int = 1
    learning_rate: float = 1e-6  # TODO: verify — copied from common GRPO recipes, not tuned
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    num_steps: int = 1000
    warmup_steps: int = 10
    seed: int = 42

    # LR scheduler. ``warmup_steps`` was previously declared but
    # silently unused — ``step_optimizer`` returned the constant
    # learning_rate forever. ``lr_scheduler_type`` selects the schedule:
    #   - "constant"    : flat after warmup
    #   - "cosine"      : cosine decay from peak to ``min_lr_factor`` * lr
    #   - "linear"      : linear decay from peak to ``min_lr_factor`` * lr
    # All three apply linear warmup over the first ``warmup_steps``.
    lr_scheduler_type: Literal["constant", "cosine", "linear"] = "constant"
    min_lr_factor: float = 0.1

    # Periodic greedy evaluation. ``eval_freq=0`` disables. When > 0,
    # the trainer runs ``num_eval_rollouts`` greedy rollouts every
    # ``eval_freq`` steps and emits ``eval/mean_reward`` and
    # ``eval/pass_at_1`` (a 1-greedy-attempt accuracy proxy).
    eval_freq: int = 0
    num_eval_rollouts: int = 32

    # PPO mini-epochs. With ``ppo_epochs > 1`` the trainer performs
    # multiple optimizer passes over the same rollout batch, recomputing
    # ``policy_logprobs`` at the start of every epoch. Combined with
    # ``recompute_old_logprobs=True`` this reproduces the canonical PPO
    # recipe: ``π_old`` is frozen for K mini-epochs while ``π_θ``
    # updates K times. ppo_epochs=1 (default) is the original single-pass
    # behavior.
    ppo_epochs: int = 1

    # Running reward normalization. When True, the trainer maintains
    # a running mean/std of episode rewards and standardizes new rewards
    # before pushing them into the loss. Helps with reward scales that
    # drift across training (curriculum / dynamic-difficulty envs).
    reward_running_norm: bool = False

    # Advantage whitening (masked_whiten over response tokens). On
    # by default — standard PPO recipe makes the loss numerically
    # better-behaved without changing the optimum. Disable only if
    # debugging GRPO-specific behavior.
    advantage_whitening: bool = True

    # NOTE: ``loss_agg_mode`` lives on ``LossConfig`` because
    # ``unified_pg_loss`` only sees that config. Keeping a duplicate
    # here would be unreachable (the loss function does not consume
    # TrainingConfig).

    # FSDP2-specific (ignored by other backends)
    fsdp2_reshard_after_forward: bool = True
    fsdp2_cpu_offload: bool = False

    # Megatron-specific (ignored by other backends).
    # v1 Megatron support is TP-only: PP / CP / EP fields exist on the
    # config so a forward-compatible YAML can declare them, but values
    # > 1 raise BackendError at construction (no schedule wiring yet).
    # ``order='tp-cp-ep-dp-pp'`` is hardcoded inside the backend and
    # matches what verl / slime / AReaL all do — exposing the order
    # would let users break it. ``use_distributed_optimizer`` is the
    # field-canonical default for memory; turn off only when debugging.
    megatron_tensor_model_parallel_size: int = 1
    megatron_pipeline_model_parallel_size: int = 1
    megatron_context_parallel_size: int = 1
    megatron_expert_model_parallel_size: int = 1
    megatron_use_distributed_optimizer: bool = True
    # Whether to set ``calculate_per_token_loss=True`` on the
    # TransformerConfig. **Default False** because the True path also
    # requires the loss callback to return a 3-tuple ``(loss, num_tokens,
    # metrics)`` so Megatron's schedule can pass ``num_tokens`` into
    # ``finalize_model_grads_func``; with our 2-tuple the True path
    # leaves total_num_tokens=0 and DDP's ``gradient_scaling_factor``
    # collapses to 1.0 → DP all-reduce sums grads instead of averaging
    # → gradients are dp_size× too large. Default False keeps the
    # standard token-mean loss + correct DP averaging. Flip True only
    # if you also rewrite ``loss_wrap.make_loss_callback`` to return
    # the 3-tuple form (Phase 2).
    megatron_per_token_loss: bool = False

    # Expert-tensor-parallel size (MoE models only). Separate dimension
    # from regular tensor_parallel because expert sharding has different
    # constraints than non-expert tensor sharding. ``1`` (default) is
    # the only fully-supported value; values > 1 raise NotImplementedError
    # at backend construction (FSDP2 expert sharding is Phase 2). The
    # field is reserved on the config so a forward-compatible YAML can
    # already declare it.
    expert_tensor_parallel_size: int = 1

    # Gradient checkpointing (a.k.a. activation checkpointing). Trades
    # ~30% throughput for ~50% activation memory savings. Mandatory for
    # 7B+ training on 80 GB GPUs once batch_size > ~2; without it FSDP2
    # OOMs on the residual stream + attention probabilities. Implemented
    # via HF's ``model.gradient_checkpointing_enable`` (use_reentrant=
    # False matches the FSDP2 backward graph; reentrant=True deadlocks).
    gradient_checkpointing: bool = False

    # When True, the loss anchors against ``infer_logprobs`` (the bf16
    # inference-engine stamp) instead of the recomputed fp32
    # train-side logprobs. Useful when you want to skip the recompute
    # forward pass for speed AND accept a small numerical drift.
    # Combine with ``recompute_for_metrics_only=True`` to still get
    # drift metrics without paying the gradient cost.
    use_rollout_logprobs: bool = False

    # When True, the recompute forward pass runs but its output is used
    # only for drift metrics (``train_infer_kl``, ``token_mult_prob_error``)
    # — the loss still anchors against whatever ``use_rollout_logprobs``
    # selects. Independent of ``recompute_old_logprobs``: that flag
    # decides whether the recompute happens AT ALL; this one decides
    # whether the result is used as the gradient anchor or just for
    # observability.
    recompute_for_metrics_only: bool = False

    # PPO old-logprob recomputation. When True, the trainer calls
    # ``backend.compute_log_probs(batch)`` once per step before
    # ``forward_backward`` and replaces ``batch.old_logprobs`` with the
    # current training model's logprobs. This is the canonical PPO
    # recipe — π_old is the policy at the start of the step, not the
    # inference engine's bf16 stamp. Mandatory for stable PPO when
    # mini-epochs > 1; recommended for any async / off-policy setup.
    # Cost: ~30% throughput hit (one extra forward pass / step). Default
    # False to preserve original behaviour; flip to True once you have
    # baselines to compare against.
    recompute_old_logprobs: bool = False

    # LoRA path (requires the `lora` extra: `pip install -e ".[lora]"`)
    lora_enabled: bool = False
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    @field_validator("num_gpus")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v < 1:
            raise ConfigError(
                f"TrainingConfig.num_gpus must be >= 1, got {v}. "
                f"Set it in your yaml or override on the CLI (--training.num_gpus 8)."
            )
        return v

    @field_validator("micro_batch_size", "gradient_accumulation_steps")
    @classmethod
    def _positive_batch_dims(cls, v: int, info) -> int:
        if v < 1:
            raise ConfigError(
                f"TrainingConfig.{info.field_name} must be >= 1, got {v}. "
                f"Zero / negative values would produce sample(0) deep in the "
                f"buffer with an opaque error message."
            )
        return v


# ---------------------------------------------------------------------------
# Inference (rollout)
# ---------------------------------------------------------------------------

InferenceEngineName = Literal["vllm", "sglang", "mock"]
WeightSyncMode = Literal[
    "colocated_state_dict",  # same-process training+inference; pass full state_dict directly
    "lora_adapter_only",     # <1ms LoRA adapter hot-swap; requires TrainingConfig.lora_enabled
    "cuda_ipc",              # same-node, separate-process GPU IPC (Phase 2)
    "bucketed_nccl",         # multi-node NCCL broadcast (Phase 2)
    "mock",                  # no-op for tests and CPU demos
]


class InferenceConfig(BaseModel):
    """Inference engine + weight-sync strategy.

    engine="mock" selects the CPU-only fake server; everything else in the
    config is ignored by mock (it just records versions).

    Numeric defaults here have not been exhaustively tuned — see the TODOs.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    engine: InferenceEngineName = "vllm"
    weight_sync: WeightSyncMode = "colocated_state_dict"
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.85  # TODO: verify — common vLLM default, may OOM on some setups
    max_model_len: int = 8192
    enable_prefix_caching: bool = True
    # vLLM ``sleep_mode`` releases the KV cache between weight syncs so
    # colocated training (FSDP2 + vLLM in the same process) doesn't OOM
    # on a 7B+ model. Defaults True. Set False only if you have a vllm
    # version that doesn't support sleep_mode or if you're running
    # disaggregated (vLLM on its own GPUs) and don't need KV release.
    enable_sleep_mode: bool = True
    # vLLM sleep level. 1 = release KV cache only (faster wake; right
    # for 7B colocated). 2 = release weights + KV (slower wake but
    # frees more memory; required for 70B+ colocated). Ignored when
    # enable_sleep_mode=False.
    sleep_level: int = 1
    # vLLM LoRA support. Must be enabled at engine init (vLLM checks this
    # when ``LoRARequest`` is passed to ``generate``); cannot be turned
    # on later. Auto-enabled when ``weight_sync="lora_adapter_only"``
    # via the ``CrossConfig`` validator. Direct override supported for
    # the file-path LoRA mode (``load_lora_adapter`` from disk).
    enable_lora: bool = False
    # Max LoRA rank vLLM should pre-allocate kernels for. Pass-through
    # to vllm.LLM(max_lora_rank=...). 16 matches the default in
    # ``TrainingConfig.lora_rank``; bump if you set a higher rank
    # there. Ignored when ``enable_lora=False``.
    max_lora_rank: int = 16
    # Per-engine extras (typed keys only). Engines should validate these themselves.
    extra: dict[str, str | int | float | bool] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Rollout (generation behavior + buffer behavior)
# ---------------------------------------------------------------------------

class RolloutConfig(BaseModel):
    """Rollout generation + buffer behavior.

    Two execution modes:

    - **sync (default)**: the trainer's step loop is strictly sequential —
      collect N rollouts, then sample a batch, then take a training step.
      Simpler; appropriate for debugging and for envs where the rollout
      cost is comparable to the training cost.

    - **async (async_enabled=True)**: rollouts stream into the buffer
      continuously while training consumes them. Bounded by
      max_concurrent_rollouts in flight and by staleness_alpha versions
      of drift. This is the ROLL-Flash-style path.

    Staleness — two distinct knobs:
        max_staleness_steps (buffer policy): the hard acceptance bound.
          A step's weights-version is compared to the current training
          version; if older by more than max_staleness_steps, the push
          is rejected. This is the correctness knob — it bounds how
          off-policy any training gradient can be.
        staleness_alpha (scheduler capacity policy): the soft flow-control
          bound used ONLY in async mode. The scheduler keeps
              in_flight + buffer_size < max_concurrent_rollouts * (alpha+1)
          so rollouts don't pile up faster than training can consume them.
          ROLL Flash's ablation found alpha=2 optimal; keep that default.
        If you want rollouts more tolerant of old weights, raise
        max_staleness_steps. staleness_alpha does not affect buffer
        acceptance — only scheduler throughput.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    num_rollouts_per_step: int = 64
    group_size: int = 8  # GRPO group size (completions per prompt)
    max_response_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = -1
    max_turns: int = 1  # multi-turn envs override

    # Buffer acceptance bound (see docstring "Staleness"). Rejects rollouts
    # whose originating weights are older than this many versions.
    max_staleness_steps: int = 8

    # Async streaming mode (Phase 1)
    async_enabled: bool = False
    max_concurrent_rollouts: int = 64      # in-flight episodes cap under async
    # Scheduler capacity multiplier (see docstring "Staleness"). Does NOT
    # gate buffer acceptance — use max_staleness_steps for that.
    staleness_alpha: int = 2               # ROLL Flash default; 0 = strictly sync

    # Partial rollout / APRIL-style continuation (Phase 1; requires async_enabled)
    enable_partial_rollout: bool = False


# ---------------------------------------------------------------------------
# Loss — unified across PPO / GRPO / DAPO / REINFORCE++ / TIS / TOPR / CISPO / Kimi15
# ---------------------------------------------------------------------------

LossFlavor = Literal[
    "grpo",                 # Phase 0 default; per-group normalized advantages
    "ppo",                  # standard PPO clip
    "dapo",                 # DAPO = PPO + dynamic clip + token-level loss + overlong shaping
    "reinforce_plusplus",   # REINFORCE with per-group baseline + baseline subtraction
    "rloo",                 # REINFORCE leave-one-out (per-group LOO baseline)
]
IsCorrection = Literal[
    "none",                 # pure on-policy
    "tis",                  # truncated IS — ratio.clamp(max=tis_max_ratio)
    "topr",                 # tapered off-policy REINFORCE — asymmetric per advantage sign
    "cispo",                # clipped IS with stop-gradient (MiniMax M1 style)
    "icepop",               # zero-out tokens whose ratio falls outside [1/cap, cap] (slime)
    "gspo",                 # sequence-level geometric-mean ratio (Qwen, verl GSPO)
    "opsm",                 # off-policy sample masking (drop negative-adv stale samples)
    "kimi15",               # proprietary; raises NotImplementedError until paper public
]


class LossConfig(BaseModel):
    """Parameters for the unified policy-gradient loss.

    Use `flavor` + `is_correction` together. For example:
        flavor="grpo", is_correction="tis"  -> GRPO with truncated IS.
        flavor="ppo",  is_correction="none" -> vanilla PPO clip.
        flavor="dapo", is_correction="topr" -> DAPO with tapered off-policy correction.

    See src/viberl/training/losses.py for the exact math and references.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    flavor: LossFlavor = "grpo"
    is_correction: IsCorrection = "tis"

    # PPO/DAPO clip bounds
    clip_ratio: float = 0.2                     # ε in PPO's (1-ε, 1+ε); fallback for low/high
    clip_ratio_high: float | None = None     # DAPO clip-higher; None = symmetric (use clip_ratio)
    clip_ratio_low: float | None = None      # DAPO clip-lower; None = symmetric (use clip_ratio)
    dual_clip_ratio: float | None = None     # PPO-dual-clip (Ye et al.); None disables

    # DAPO-specific
    dapo_token_level_loss: bool = False         # True for DAPO token-level PG (no sequence mean)

    # KL penalty against the reference model. ``kl_coef = 0.0`` (default)
    # disables KL entirely and skips loading the reference model; > 0 means
    # the trainer will load a frozen copy of the model and add a KL term.
    kl_coef: float = 0.0
    # Estimator. k1 = log(p/p_ref) (biased, can be negative); k2 = ½(log p
    # − log p_ref)² (always non-negative, biased); k3 = exp(d) − d − 1
    # (Schulman, low-variance, non-negative). low_var_kl is verl's name for
    # k3 with the IS-corrected variant; we expose it as an alias for k3.
    # KL estimator. The ``+`` suffix (k3+ / low_var_kl+) is a
    # straight-through variant: forward = unbiased K3 sample, backward
    # = K2's smooth-near-zero gradient. Use the ``+`` form when training
    # near convergence where K3's gradient direction can flip sign.
    kl_type: Literal["k1", "k2", "k3", "low_var_kl", "k3+", "low_var_kl+"] = "k3"

    # IS-correct the KL estimator. When True, compute_kl multiplies by
    # the importance ratio ``exp(old_logp - policy_logp)`` so the
    # expectation is taken under π_old (the rollout policy) instead of
    # the current policy θ. Standard recipe in DeepSeek-V3.2 and slime;
    # off by default to preserve the simpler biased-but-stable estimator.
    kl_unbiased: bool = False
    # Where the KL term enters:
    #   "loss" (default): loss = pg_loss + kl_coef * kl  — the surrogate
    #     gradient gets pulled toward the reference. Most papers use this.
    #   "reward": per-token reward becomes ``r − kl_coef * kl`` BEFORE
    #     advantage; the policy gradient sees KL as a baseline-shaped
    #     return. Required for REINFORCE++ correctness; OpenAI's RLHF
    #     paper uses this.
    # Adaptive KL controller (DeepSeek/Schulman PI controller). When
    # ``kl_ctl_type="adaptive"``, ``kl_coef`` becomes the *initial* value;
    # the controller multiplies it up if observed KL > target by a margin,
    # down otherwise. Off by default to keep semantics predictable.
    kl_ctl_type: Literal["fixed", "adaptive"] = "fixed"
    kl_target: float = 6.0
    kl_horizon: int = 10000

    # IS clipping bounds
    tis_max_ratio: float = 2.0                  # TIS upper bound
    # ICEPOP zero-out band: tokens whose IS ratio falls outside
    # [1/icepop_cap, icepop_cap] get their gradient zeroed (vs TIS
    # which clamps to a single upper bound). Useful when inference-side
    # bf16 produces ratios that span 0.1–10× and you want to drop the
    # outliers entirely. Slime default is 2.0.
    icepop_cap: float = 2.0
    topr_positive_clip: float = 1.5             # TOPR: when advantage>0
    topr_negative_clip: float = 1.0             # TOPR: when advantage<0
    opsm_staleness_threshold: int = 1           # OPSM: samples older than this with A<0 are masked
    kimi15_clip: float = 2.0                    # placeholder — see paper ref in losses.py

    # GRPO / RLOO normalization
    advantage_normalize: bool = True
    advantage_eps: float = 1e-8

    # REINFORCE++ baseline
    # Only "group_mean" is implemented today. The "ema" option from the
    # paper is reserved for a future PR; until then, the field is fixed
    # to the implemented value to avoid silently mapping "ema" to
    # "group_mean".
    reinforce_plusplus_baseline_type: Literal["group_mean"] = "group_mean"

    # Entropy bonus
    entropy_coef: float = 0.0

    # Loss aggregation mode. ``unified_pg_loss`` reads this. Four modes:
    #   - "token-mean": mean over all response tokens (default).
    #   - "seq-mean-token-sum": sum within sequence, mean across sequences
    #     (DAPO recipe; favors long responses).
    #   - "seq-mean-token-mean": mean within sequence, mean across
    #     sequences (length-balanced).
    #   - "seq-mean-token-sum-norm": sum within sequence, divide by a
    #     fixed scale factor (RolloutConfig.max_response_tokens), mean
    #     across sequences. Stable across runs with different max
    #     response lengths — recommended when comparing sweeps with
    #     different response budgets. verl `core_algos.py:1167-1199`.
    loss_agg_mode: Literal[
        "token-mean",
        "seq-mean-token-sum",
        "seq-mean-token-mean",
        "seq-mean-token-sum-norm",
    ] = "token-mean"

    # Per-sequence train/infer drift mask. When set, sequences whose
    # mean ``exp(|train_logp - infer_logp|)`` exceeds the threshold are
    # zeroed out of the loss. 1.05 is a typical value (~5% multiplicative
    # drift); higher = more permissive. ``None`` disables (default).
    # Useful when bf16 inference + fp32 training produce tokens that
    # look off-policy but are actually numerical artifacts.
    seq_logprob_error_threshold: float | None = None


# ---------------------------------------------------------------------------
# Environment (which env, which dataset split, etc.)
# ---------------------------------------------------------------------------

class EnvConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str  # e.g. "gsm8k", "bfcl"; resolved by viberl.env.<name>
    split: str = "train"
    seed: int = 42
    # Free-form env-specific overrides (documented per env)
    extra: dict[str, str | int | float | bool] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Observability
# ---------------------------------------------------------------------------

class ObservabilityConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_name: str = "viberl-run"
    output_dir: str = "runs"
    log_every_n_steps: int = 10
    save_every_n_steps: int = 100
    # When True, every rollout's prompt/response/reward gets a line
    # in ``<output_dir>/<run_name>/generations.jsonl``. Useful for
    # spot-checking generations during a run; off by default because
    # the file grows linearly with rollouts.
    dump_generations: bool = False

    # ---- Weights & Biases ----
    # Default ON, matching verl's default (`logger: ["console", "wandb"]`).
    # When wandb is unavailable (not installed, no login, no network), the
    # logger lazily falls back to JSONL-only with a single warning — see
    # ``observability/logger.py``. Flip to False or set
    # ``wandb_mode="disabled"`` to silence the warning explicitly.
    wandb_enabled: bool = True
    wandb_project: str = "viberl"
    # Run name → ``wandb.init(name=...)``. Defaults to
    # ``ObservabilityConfig.run_name`` when unset; overridable when you
    # want the W&B name to differ from the on-disk run dir.
    wandb_name: str | None = None
    # Optional W&B team / entity. Falls back to ``WANDB_ENTITY`` env when
    # None.
    wandb_entity: str | None = None
    # Group runs in the W&B UI (e.g. "qwen25-0.5b-sweep"). Useful when
    # comparing several seeds / configs in one dashboard.
    wandb_group: str | None = None
    # Free-form tags shown in the W&B sidebar.
    wandb_tags: list[str] = Field(default_factory=list)
    # One-line description ("baseline run before X change").
    wandb_notes: str = ""
    # Mirrors W&B's own ``mode`` kwarg. ``online`` → live sync to
    # cloud / self-hosted server. ``offline`` → write to disk, sync
    # later via ``wandb sync``. ``disabled`` → no-op (cheaper than
    # flipping ``wandb_enabled=False`` because the surrounding code
    # paths still construct the run object).
    wandb_mode: Literal["online", "offline", "disabled"] = "online"
    # Suffix appended to the deterministic run id
    # ``f"{run_name}_{wandb_id_suffix}"``. AReaL's pattern: the same
    # (run_name, suffix) pair always resolves to the same W&B run, so a
    # crashed job can resume into its existing dashboard with
    # ``resume="allow"``. Set to ``"timestamp"`` if you want fresh runs
    # per launch (breaks resume — only use for ad-hoc experiments).
    wandb_id_suffix: str = "train"
    # When True, the trainer periodically logs a verl-style
    # ``val/generations`` ``wandb.Table`` of (prompt, response, reward,
    # version) rows for qualitative monitoring. Off-by-default because
    # rollout text contains user prompts + model output that some users
    # would rather not ship to a W&B dashboard.
    wandb_log_generations: bool = False
    # How many sample rows per ``log_generations`` call. Cheap; small
    # enough to not blow the W&B page on long runs.
    wandb_log_generations_n: int = 8


# ---------------------------------------------------------------------------
# Ray (multi-node orchestration)
# ---------------------------------------------------------------------------

class RayConfig(BaseModel):
    """Tuning knobs for the Ray-based multi-node runner (``viberl.distributed``).

    Only consulted when training is launched via ``viberl train-ray ...`` or
    ``viberl.distributed.RayTrainer.fit(...)``. Has no effect on the default
    single-process ``Trainer`` path.

    Fields:
        enabled: master switch. ``True`` = use Ray; ``False`` = ignore the
            rest of this config and refuse to construct ``RayTrainer``.
            Decoupled from "is the ``ray`` package installed" so that a
            CPU-only contributor can leave ``ray`` uninstalled and still
            pass the rest of validation.
        address: cluster address. ``None`` (default) = start a local Ray
            cluster on the calling machine (good for tests + single-machine
            multi-actor). ``"auto"`` = connect to an already-running cluster
            (the standard multi-node pattern: run ``ray start --head``
            elsewhere first). Any ``ray://...`` URL works too.
        num_inference_workers: how many ``RayInferenceActor``s to spawn.
            Each one hosts one ``InferenceServer`` (vLLM/SGLang/Mock).
            Increase to scale rollout throughput.
        num_training_workers: how many ``RayTrainingActor``s. Phase A
            supports 1 (single-rank training inside one actor); ``>1``
            raises until multi-rank-via-Ray lands in Phase B.
        num_rollout_workers: how many ``RayRolloutActor``s, each running
            the user's ``agent_fn`` in parallel. The biggest BFCL knob —
            BFCL is rollout-bound.
        inference_resources_per_worker / training_resources_per_worker /
        rollout_resources_per_worker: passed to ``ray.remote(num_cpus=...,
        num_gpus=...)``. Defaults assume CPU-only mock testing; override
        in YAML for GPU runs (typically ``{"num_gpus": 1.0}``).

    Cross-config invariant: when ``enabled=True``, all three worker counts
    must be ≥ 1.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    address: str | None = None
    num_inference_workers: int = 1
    num_training_workers: int = 1
    num_rollout_workers: int = 4
    inference_resources_per_worker: dict[str, float] = Field(
        default_factory=lambda: {"num_cpus": 1.0},
    )
    training_resources_per_worker: dict[str, float] = Field(
        default_factory=lambda: {"num_cpus": 1.0},
    )
    rollout_resources_per_worker: dict[str, float] = Field(
        default_factory=lambda: {"num_cpus": 1.0},
    )

    # ---- Cross-actor weight sync transport (Ray-mode only) ----
    #
    # "object_store": ray.put state_dict on the trainer side, ray.get on
    #     the inference actors. Plasma de-dups per node (zero-copy
    #     same-node, TCP cross-node). Slow for >7B models.
    # "nccl_collective": all participating actors join a Ray collective
    #     group; trainer broadcasts state_dict in fixed-size byte buckets
    #     via NCCL (or gloo on CPU for tests). Fast cross-node.
    # "gloo_collective": same protocol as nccl_collective but with the
    #     gloo backend forced. For CPU regression tests; not for production.
    #
    # The choice is independent of `InferenceConfig.weight_sync` — the
    # latter controls how the inference engine *reifies* received bytes
    # (always `colocated_state_dict` for the Ray path, since the engine
    # and the actor share a process).
    weight_sync_mode: Literal["object_store", "nccl_collective", "gloo_collective"] = "object_store"

    # Bucket size for nccl_collective / gloo_collective. 1 GiB by default —
    # large enough that NCCL kernel-launch overhead is amortized, small
    # enough that two such buffers fit on a 24 GB GPU alongside the model.
    nccl_bucket_bytes: int = 1_073_741_824

    # Name for the cross-actor collective group. Must be unique per
    # RayTrainer instance if multiple are launched against the same Ray
    # cluster (rare; primarily a safety hatch).
    collective_group_name: str = "viberl_weight_sync"

    # Timeout (seconds) for cross-actor collective group bootstrap. When
    # using nccl_collective / gloo_collective weight sync, every actor
    # must call ``init_collective_group`` and the call blocks until all
    # members join. If one actor fails to start (CUDA OOM, missing GPU,
    # bad NCCL_SOCKET_IFNAME, ...) the others wait forever. With this
    # timeout the driver's ``ray.get`` raises ``GetTimeoutError`` and
    # the failing actor's traceback shows up in the actor logs. The
    # default of 5 minutes accommodates large clusters where NCCL
    # bootstrap can take a while; lower it in tests.
    collective_init_timeout: float = 300.0

    @model_validator(mode="after")
    def _check_workers(self) -> RayConfig:
        if not self.enabled:
            return self
        for name, value in (
            ("num_inference_workers", self.num_inference_workers),
            ("num_training_workers", self.num_training_workers),
            ("num_rollout_workers", self.num_rollout_workers),
        ):
            if value < 1:
                raise ConfigError(
                    f"RayConfig.{name}={value}: must be >= 1 when ray.enabled=True."
                )
        if self.num_training_workers > 1:
            raise ConfigError(
                f"RayConfig.num_training_workers={self.num_training_workers}: "
                f"Phase B-1 only supports 1 (single-rank training inside one Ray "
                f"actor). Multi-rank training across actors via NCCL PG bootstrap "
                f"is Phase B-4. For multi-GPU training right now, run a single "
                f"training actor backed by torchrun-style FSDP2 inside the actor "
                f"(training_resources_per_worker = {{num_gpus: N}}), or wait "
                f"for B-4."
            )
        if self.nccl_bucket_bytes < 1024:
            raise ConfigError(
                f"RayConfig.nccl_bucket_bytes={self.nccl_bucket_bytes}: must be "
                f"≥ 1 KiB. Production default is 1 GiB."
            )
        return self


# ---------------------------------------------------------------------------
# Top-level config (what ViberlConfig.from_yaml returns)
# ---------------------------------------------------------------------------

def _deep_update(dst: dict[str, Any], src: dict[str, Any]) -> None:
    """Recursively merge ``src`` into ``dst`` in place.

    Sub-dicts are merged key-by-key; non-dict values overwrite. Used by
    ``ViberlConfig.validated_update`` to assemble the merged dict
    before re-validation.
    """
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v


class ViberlConfig(BaseModel):
    """The single object every part of viberl reads its parameters from.

    Load from yaml:
        cfg = ViberlConfig.from_yaml("examples/gsm8k/config.yaml")

    Override programmatically (RECOMMENDED — re-runs every validator):
        cfg = cfg.validated_update({"training": {"num_steps": 10}})

    Override via ``model_copy`` (NOT recommended; bypasses validators):
        cfg = cfg.model_copy(update={...})

    Pydantic's ``model_copy(update=...)`` does NOT re-run any
    ``model_validator`` — including the cross-config invariants in
    ``ViberlConfig._cross_config_validation``. Using it on critical
    fields (``num_gpus``, ``tensor_parallel_size``, weight-sync mode,
    etc.) will silently produce a Config object that looks valid but
    isn't. Prefer ``validated_update`` below; it dump+merge+
    revalidate's so every invariant fires.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: ModelConfig
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    rollout: RolloutConfig = Field(default_factory=RolloutConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    env: EnvConfig
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    ray: RayConfig = Field(default_factory=RayConfig)

    def validated_update(self, updates: dict[str, Any]) -> ViberlConfig:
        """Apply nested updates and re-run every validator.

        ``model_copy(update=...)`` skips validators — see the class
        docstring for the reasoning. ``validated_update`` does
        ``model_dump`` (full structural copy), recursively merges
        ``updates`` into the dict, and ``model_validate`` the result —
        so cross-config invariants (TP ≤ num_gpus, lora_only requires
        lora_enabled, …) fire exactly as on a fresh-from-yaml load.

        Example:
            cfg = cfg.validated_update({"training": {"num_steps": 10}})
            cfg = cfg.validated_update({"inference": {"tensor_parallel_size": 4}})

        Raising any validator turns into a ConfigError as usual.
        """
        merged = self.model_dump()
        _deep_update(merged, updates)
        return ViberlConfig.model_validate(merged)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ViberlConfig:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise ConfigError(f"Config file not found: {p}. Check the path.")
        with p.open() as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ConfigError(
                f"Config root must be a mapping, got {type(data).__name__}. "
                f"Check {p}: the file should start with `model:` / `env:` / etc., "
                f"not a list or scalar."
            )
        return cls.model_validate(data)

    @model_validator(mode="after")
    def _cross_config_validation(self) -> ViberlConfig:
        """Cross-subconfig consistency checks.

        Kept here (not inside individual configs) because these checks need
        fields from more than one section. Fail early with clear hints so
        users don't discover the inconsistency during training.
        """
        # OPSM threshold should not exceed buffer max staleness — if it does,
        # OPSM is unreachable (samples older than max_staleness are rejected
        # at push time, so they never reach the loss).
        if (
            self.loss.is_correction == "opsm"
            and self.loss.opsm_staleness_threshold > self.rollout.max_staleness_steps
        ):
            raise ConfigError(
                f"LossConfig.opsm_staleness_threshold="
                f"{self.loss.opsm_staleness_threshold} exceeds "
                f"RolloutConfig.max_staleness_steps="
                f"{self.rollout.max_staleness_steps}. "
                f"OPSM would never fire because the buffer rejects any "
                f"sample that would reach that threshold. Lower "
                f"opsm_staleness_threshold or raise max_staleness_steps."
            )
        # Megatron parallelism: PP / CP / EP > 1 not yet wired. The
        # backend raises with the same hint, but catching at config
        # construction time fails closer to the user-visible YAML.
        if self.training.backend == "megatron":
            for dim, val in [
                ("megatron_pipeline_model_parallel_size", self.training.megatron_pipeline_model_parallel_size),
                ("megatron_context_parallel_size", self.training.megatron_context_parallel_size),
                ("megatron_expert_model_parallel_size", self.training.megatron_expert_model_parallel_size),
            ]:
                if val != 1:
                    raise ConfigError(
                        f"TrainingConfig.{dim}={val} is not supported in v1 "
                        f"of the Megatron backend (TP-only). Set it to 1, or "
                        f"use backend='fsdp2' until PP/CP/EP support lands."
                    )
            tp = self.training.megatron_tensor_model_parallel_size
            if tp > self.training.num_gpus:
                raise ConfigError(
                    f"TrainingConfig.megatron_tensor_model_parallel_size={tp} "
                    f"exceeds TrainingConfig.num_gpus={self.training.num_gpus}. "
                    f"TP shards across the training GPUs; cannot exceed them."
                )
        # Megatron-specific knobs are silently ignored when the backend
        # is something else, but warn loudly so users notice. The values
        # are otherwise harmless (they're only read inside the Megatron
        # path), but a user setting them and then picking backend=fsdp2
        # by mistake should know.
        if self.training.backend != "megatron" and (
            self.training.megatron_tensor_model_parallel_size != 1
            or self.training.megatron_pipeline_model_parallel_size != 1
            or self.training.megatron_context_parallel_size != 1
            or self.training.megatron_expert_model_parallel_size != 1
        ):
            import warnings
            warnings.warn(
                f"TrainingConfig.backend={self.training.backend!r} but "
                f"megatron_* parallelism fields are non-default. Those "
                f"fields are only consumed by backend='megatron'; the "
                f"current run will silently ignore them.",
                stacklevel=2,
            )

        # LoRA adapter-only weight sync requires LoRA training.
        if self.inference.weight_sync == "lora_adapter_only" and not self.training.lora_enabled:
            raise ConfigError(
                "InferenceConfig.weight_sync='lora_adapter_only' requires "
                "TrainingConfig.lora_enabled=True. Either enable LoRA training "
                "or change weight_sync to 'colocated_state_dict' / 'mock'."
            )
        # SGLang's LoRA adapter loader is unimplemented (raises) — fail
        # at config-load time rather than at first weight swap. Until
        # ``SGLangServer.{load_lora_adapter,_apply_lora_adapter}`` are
        # wired through SGLang's HTTP / file-path LoRA API, this combo
        # is always broken.
        if (
            self.inference.engine == "sglang"
            and self.inference.weight_sync == "lora_adapter_only"
        ):
            raise ConfigError(
                "InferenceConfig.engine='sglang' + weight_sync='lora_adapter_only' "
                "is not implemented. SGLangServer's LoRA adapter loader raises on "
                "first call. Use engine='vllm' for LoRA training, or switch "
                "weight_sync to 'colocated_state_dict' for full-model sync."
            )
        # partial rollout requires async mode (the sync path doesn't create partials)
        if self.rollout.enable_partial_rollout and not self.rollout.async_enabled:
            raise ConfigError(
                "RolloutConfig.enable_partial_rollout=True requires "
                "RolloutConfig.async_enabled=True — partial rollouts are "
                "produced by the async scheduler; the sync path never creates them."
            )

        # enable_partial_rollout is currently a stub. No
        # InferenceServer (mock/vllm/sglang) actually produces a
        # PartialRolloutState from abort_request; they all return None.
        # Setting enable_partial_rollout=True therefore has no
        # observable effect today — the scheduler's resume code path
        # is unreachable. We warn rather than raise so users can keep
        # the flag in their YAML for forward-compat without crashing.
        if self.rollout.enable_partial_rollout:
            import warnings
            warnings.warn(
                "RolloutConfig.enable_partial_rollout=True is currently "
                "a no-op: no inference engine produces a PartialRolloutState "
                "(mock/vllm/sglang all return None from abort_request). "
                "The continuation infrastructure is plumbed but unreachable "
                "until per-engine partial-state production is wired (Phase 2).",
                stacklevel=2,
            )

        # Cross-config validators below -------------------------------

        # tensor_parallel_size > training.num_gpus is misconfigured —
        # the training side allocates the GPUs, and TP > num_gpus would
        # mean the inference engine wants more GPUs than the trainer
        # configured. Allowed equality (TP == num_gpus = colocated) and
        # strict less-than (TP < num_gpus = inference uses subset).
        if self.inference.tensor_parallel_size > self.training.num_gpus:
            raise ConfigError(
                f"InferenceConfig.tensor_parallel_size="
                f"{self.inference.tensor_parallel_size} exceeds "
                f"TrainingConfig.num_gpus={self.training.num_gpus}. "
                f"The inference engine cannot occupy more GPUs than the "
                f"trainer allocates (colocated runs share devices). Lower "
                f"tensor_parallel_size or raise num_gpus."
            )

        # kl_coef > 0 with model.dtype=float32 wastes VRAM.
        # The reference model also runs in fp32; for 7B that's ~28 GB
        # of memory just for the ref, before any FSDP shard. Warn loudly
        # — we do NOT raise because some users genuinely want fp32.
        if self.loss.kl_coef > 0 and self.model.dtype == "float32":
            import warnings
            warnings.warn(
                "LossConfig.kl_coef > 0 with ModelConfig.dtype='float32' "
                "doubles the reference-model memory footprint. For 7B+ "
                "this routinely OOMs. Recommended: dtype='bfloat16' "
                "(no quality regression on instruction-tuned models).",
                stacklevel=2,
            )

        # ray.weight_sync_mode='nccl_collective' requires
        # inference.weight_sync='colocated_state_dict' — the NCCL
        # broadcast path applies the same final state_dict that the
        # in-process colocated path would, just over the wire.
        if (
            self.ray.enabled
            and self.ray.weight_sync_mode in ("nccl_collective", "gloo_collective")
            and self.inference.weight_sync != "colocated_state_dict"
        ):
            raise ConfigError(
                f"RayConfig.weight_sync_mode={self.ray.weight_sync_mode!r} "
                f"requires InferenceConfig.weight_sync='colocated_state_dict' "
                f"(the broadcast path delivers a state_dict the inference "
                f"engine consumes via the colocated reload pipeline). Got "
                f"InferenceConfig.weight_sync="
                f"{self.inference.weight_sync!r}. Either set weight_sync to "
                f"'colocated_state_dict' or fall back to "
                f"RayConfig.weight_sync_mode='object_store'."
            )

        # PPO mini-epochs interact badly with current is_correction
        # variants. The IS correction (TIS, CISPO, TOPR, OPSM) is
        # applied to the PPO surrogate ratio ``π_θ / π_old``, which
        # changes within an update step as π_θ drifts. verl / AReaL
        # split this into two layers — a rollout-correction ratio
        # ``π_old / π_rollout`` (computed once, frozen across epochs)
        # and a fresh-each-epoch surrogate. We don't have that split
        # yet; combining ``ppo_epochs > 1`` with a non-trivial IS
        # correction silently changes the gradient within an update
        # step. Use ``recompute_old_logprobs=True`` to make ``π_old``
        # at least clean (training-side fp32) before the K passes.
        if (
            self.training.ppo_epochs > 1
            and self.loss.is_correction not in ("none",)
            and not self.training.recompute_old_logprobs
        ):
            import warnings
            warnings.warn(
                f"TrainingConfig.ppo_epochs={self.training.ppo_epochs} > 1 "
                f"with LossConfig.is_correction="
                f"{self.loss.is_correction!r} and "
                f"recompute_old_logprobs=False produces a known-biased "
                f"IS correction (the correction recomputes against the "
                f"drifting π_θ each epoch instead of staying fixed at "
                f"the proximal anchor). Set recompute_old_logprobs=True "
                f"so ``old_logprobs`` is the fp32 training recompute "
                f"(π_old), not the bf16 inference stamp (π_rollout). "
                f"Cleanest split (three-policy decoupled PPO) is "
                f"Phase-2 work.",
                stacklevel=2,
            )

        # lora_enabled + colocated_state_dict warning —
        # transmitting the full base weights every step defeats the
        # whole point of LoRA's tiny adapter. Strongly recommend
        # 'lora_adapter_only'. We do NOT raise because debugging
        # workflows occasionally want the full path.
        if self.training.lora_enabled and self.inference.weight_sync == "colocated_state_dict":
            import warnings
            warnings.warn(
                "TrainingConfig.lora_enabled=True with "
                "InferenceConfig.weight_sync='colocated_state_dict' will "
                "transfer the full base model on every step (~14 GB for 7B), "
                "negating LoRA's <1 ms hot-swap. Use weight_sync="
                "'lora_adapter_only' for the intended fast path.",
                stacklevel=2,
            )

        return self

    def to_yaml(self, path: str | Path) -> None:
        p = Path(path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w") as f:
            yaml.safe_dump(self.model_dump(), f, sort_keys=False)
