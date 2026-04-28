"""
viberl.training — the learning side: loss math and training backends.

Split into three concerns:
- `backend.py` — the TrainingBackend Protocol (what any training backend
  must provide).
- `losses.py` — pure functions: advantage estimators and the unified PG
  loss. Takes torch tensors, returns torch tensors + metrics. No I/O, no
  global state.
- `fsdp2.py` — the real FSDP2 training backend (uses torch + HF transformers;
  works on GPU, also works on CPU for very small models).
- `mock_backend.py` — a CPU-only no-op backend that exercises the trainer
  loop without loading a model. Used by the minimal_mock example and tests.
"""
from viberl.training.backend import LossOutput, TrainingBackend
from viberl.training.losses import (
    compute_grpo_advantage,
    compute_kl_k3,
    tis_ratio,
    unified_pg_loss,
)
from viberl.training.mock_backend import MockTrainingBackend

__all__ = [
    "LossOutput",
    "MockTrainingBackend",
    "TrainingBackend",
    "compute_grpo_advantage",
    "compute_kl_k3",
    "tis_ratio",
    "unified_pg_loss",
]
