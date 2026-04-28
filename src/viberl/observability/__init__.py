"""
viberl.observability — metrics computation and structured logging.

Two modules:
- `metrics.py` — pure functions for computing the metrics we care about
  in agentic RL: importance-ratio statistics, staleness percentiles,
  effective batch size under IS weighting, policy KL vs a reference.
  Takes plain lists or numpy arrays; no torch required. This keeps the
  metrics cheap and testable.
- `logger.py` — the JsonlLogger that writes run metrics to `runs/<name>/
  metrics.jsonl` and (optionally) to Weights & Biases.

Used by: trainer, tests.
"""
from viberl.observability.logger import JsonlLogger
from viberl.observability.metrics import (
    effective_batch_size,
    is_ratio_stats,
    staleness_percentile,
)

__all__ = [
    "JsonlLogger",
    "effective_batch_size",
    "is_ratio_stats",
    "staleness_percentile",
]
