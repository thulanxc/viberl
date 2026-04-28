"""
viberl.training.backend — TrainingBackend Protocol and the LossOutput value type.

A TrainingBackend wraps a model + optimizer + parallelism. It consumes
StepBatches from the TrajectoryBuffer, runs forward/backward passes, takes
optimizer steps, and produces WeightBundles for the inference server to
consume on its weight-sync path.

Concrete implementations shipped in Phase 0:
- `MockTrainingBackend` (training/mock_backend.py) — CPU, no model, just
  exercises the shape.
- `FSDP2Backend` (training/fsdp2.py) — real PyTorch FSDP2, used for GSM8K
  and BFCL examples.

`LossOutput` is declared here (rather than in losses.py) so that any file
importing the Protocol sees the return type of `forward_backward` without
needing to pull in the torch-requiring losses module. This also keeps
`backend.py` lightweight and importable without torch for tests that just
want to type-check against the Protocol.

Used by: trainer, training.mock_backend, training.fsdp2, tests.
Uses: core.types (StepBatch), inference.base (WeightBundle).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from viberl.core.types import StepBatch
from viberl.inference.base import WeightBundle

if TYPE_CHECKING:
    import torch  # only for type annotations; no runtime import here


@dataclass
class LossOutput:
    """What a loss function (or forward_backward) returns.

    `loss` is a scalar tensor suitable for `.backward()`. For Phase 0 the
    loss is always differentiable wrt the policy parameters.

    `metrics` is a dict of scalars for logging (policy loss, entropy,
    clip fraction, KL, mean IS ratio, etc.). Values are plain floats so
    loggers don't have to special-case tensor handling.

    When using MockTrainingBackend (CPU, no real training), `loss` may
    be a dummy zero tensor but `metrics` still carries the computed
    advantage stats for downstream assertions.
    """
    loss: torch.Tensor
    metrics: dict[str, float] = field(default_factory=dict)


@runtime_checkable
class TrainingBackend(Protocol):
    """Contract for any training backend.

    Lifecycle inside one training step, as driven by the Trainer:
        1. backend.forward_backward(batch) -> LossOutput
           (internally: compute policy logprobs, advantages, loss, backward,
            accumulate grads across microbatches)
        2. backend.step_optimizer() -> float
           (apply grads, clip, step, zero_grad; returns effective LR)
        3. backend.get_current_weights() -> WeightBundle
           (produce a transport-specific bundle matching InferenceConfig
            .weight_sync; the inference server consumes it via swap_weights)

    `current_version` is the version string for the weights currently held
    by the training side. After `step_optimizer`, it should differ from the
    previous value (typically `"policy-step-N"`).

    All methods are `async` so backends can use asyncio for cross-device
    or cross-process coordination without forcing the Trainer to have two
    code paths.
    """

    @property
    def current_version(self) -> str:
        """String id for the weights currently held. Changes after every optimizer step."""
        ...

    async def forward_backward(self, batch: StepBatch) -> LossOutput:
        """One or more forward/backward passes over the batch, accumulating grads."""
        ...

    async def compute_log_probs(self, batch: StepBatch) -> StepBatch:
        """Recompute per-token log-probs of the rollout tokens under the
        *current* training model and return a new StepBatch with
        ``old_logprobs`` replaced.

        Why this exists: in async / off-policy RL, the rollouts come from
        an inference engine that may use different precision (bf16/fp16
        vs the trainer's fp32 path), so the inference-stamped
        ``old_logprobs`` carry numerical bias relative to the policy
        being optimized. PPO mini-epochs also need a stable per-step
        anchor: ``ratio_t = exp(log π_θ(a) - log π_θ_old(a))`` requires
        ``π_θ_old`` to be the policy *at the start of the optimizer step*,
        not whatever inference engine produced the data. Recomputing
        once per step on the training model gives both numerical
        consistency and a correct PPO anchor.

        The returned StepBatch is a copy with all other fields intact;
        callers can chain it into ``forward_backward`` directly.
        Implementations that don't (or can't) recompute may return the
        input batch unchanged — the docstring is permissive on that
        because mock / preference-style backends don't have a model
        forward to spend.

        Cost: one extra forward pass per step. For 7B at micro_batch=4
        this is ~30% over forward_backward alone (no .backward()), so
        recomputation is opt-in via TrainingConfig.recompute_old_logprobs.
        """
        ...

    async def step_optimizer(self) -> float:
        """Apply accumulated grads, clip, step, zero_grad. Returns effective lr."""
        ...

    async def get_current_weights(self) -> WeightBundle:
        """Produce a WeightBundle for the inference side to consume."""
        ...

    async def save_checkpoint(self, path: str) -> None:
        """Persist model + optimizer state. Path is absolute."""
        ...

    async def shutdown(self) -> None:
        """Release resources. Idempotent."""
        ...

    def set_kl_coef(self, coef: float) -> None:
        """Set the runtime KL coefficient for the next forward_backward.

        Used by the adaptive KL controller in ``Trainer``: each step the
        controller computes a new coef based on observed KL drift and
        calls this method on the backend before ``forward_backward``. A
        no-op stub is acceptable for backends without a KL term (mock
        backend); real backends substitute this value in place of
        ``LossConfig.kl_coef`` when computing the loss.

        The trainer guards the call with ``hasattr`` for back-compat,
        so a backend that omits this method falls through to fixed-coef
        behavior. Implementing it is recommended for any backend that
        actually computes a KL term.
        """
        ...
