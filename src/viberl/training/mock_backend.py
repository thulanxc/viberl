"""
viberl.training.mock_backend — CPU no-op TrainingBackend for tests + demos.

MockTrainingBackend lets the whole viberl loop turn over on a machine with
no GPU, no real model, and no torch.distributed. It:
- Accepts any StepBatch.
- Computes a dummy "loss" (sum of zeros) and returns a zero-grad LossOutput.
- Increments an internal step counter to produce monotonic `current_version`
  strings (`mock-step-0`, `mock-step-1`, ...).
- Produces a WeightBundle with `mode="mock"` on demand.

This is the backend the `examples/minimal_mock/` example uses, and it's
what the trainer tests run against to verify the loop behaves correctly
without depending on real training.

If you see suspiciously fast "training" (step takes < 1ms) in a real run,
check that your config does not accidentally select this backend. Backend
is picked via `TrainingConfig.backend` ("mock" selects this; "fsdp2"
selects the real FSDP2 backend).

Used by: examples/minimal_mock/, tests/test_trainer.py.
Uses: torch (for the loss tensor shape), core.types, core.config,
training.backend, inference.base.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from viberl.core.config import TrainingConfig
from viberl.core.types import StepBatch
from viberl.inference.base import WeightBundle
from viberl.training.backend import LossOutput, TrainingBackend

if TYPE_CHECKING:
    pass


class MockTrainingBackend:
    """A TrainingBackend that pretends to train. CPU only, no model.

    Args:
        config: TrainingConfig, read for `num_steps` (informational) and
            `seed` (informational). No numeric default is actually used.

    State:
        - step_count: monotonic counter, incremented on every
          `step_optimizer` call.
        - current_version: `"mock-step-{step_count}"`.
    """

    def __init__(self, config: TrainingConfig | None = None) -> None:
        self._config = config or TrainingConfig(backend="mock")
        self._step_count = 0

    @property
    def current_version(self) -> str:
        return f"mock-step-{self._step_count}"

    async def forward_backward(self, batch: StepBatch) -> LossOutput:
        import torch
        # Return a zero loss so the trainer loop has something to (not) backprop.
        # We keep requires_grad=True so the trainer's optimizer.step() path
        # (even if a no-op) does not complain.
        loss = torch.zeros((), requires_grad=True)
        return LossOutput(
            loss=loss,
            metrics={
                "mock/batch_size": float(batch.size),
                "mock/mean_reward": float(
                    sum(batch.rewards) / len(batch.rewards) if batch.rewards else 0.0
                ),
            },
        )

    async def compute_log_probs(self, batch: StepBatch) -> StepBatch:
        # Mock backend has no model; the contract permits returning the
        # input unchanged when there is no forward pass to spend. The
        # PPO-faithfulness benefit is real only on a real backend; this
        # path keeps tests + the minimal_mock example moving without
        # extra plumbing.
        return batch

    def set_kl_coef(self, coef: float) -> None:
        # Mock backend has no loss; this is a no-op stub that satisfies
        # the KL-controller contract so the trainer's hasattr-guarded
        # call path is symmetric across mock + real backends.
        return

    async def step_optimizer(self) -> float:
        self._step_count += 1
        return float(self._config.learning_rate)  # informational

    async def get_current_weights(self) -> WeightBundle:
        return WeightBundle(mode="mock", version=self.current_version)

    async def save_checkpoint(self, path: str) -> None:
        # No-op. MockTrainingBackend has no state worth saving.
        return

    async def shutdown(self) -> None:
        return


# Protocol conformance check.
_: type[TrainingBackend] = MockTrainingBackend  # type: ignore[assignment,misc]
