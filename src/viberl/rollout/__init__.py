"""
viberl.rollout — streaming rollout scheduling (async mode).

When `RolloutConfig.async_enabled=True`, the Trainer delegates rollout
collection to the `RolloutScheduler` in `scheduler.py`. In sync mode the
Trainer runs its own sequential loop; this module is unused.

Two primitives:

- `RolloutScheduler` (`scheduler.py`) — the streaming driver. Keeps N
  episodes in flight at any time, bounded by staleness and in-flight
  caps. Emits a `BufferMetrics`-shaped summary on each weight swap.

- `PartialRolloutState` + `ContinuationManager` (`continuation.py`) —
  data type for interrupted rollouts and the helper that stashes /
  resumes them across weight updates.

see the design docs §4 for the overall design
and `docs/architecture.md` §10a for how it fits into the trainer loop.
"""
from viberl.rollout.continuation import ContinuationManager, PartialRolloutState
from viberl.rollout.scheduler import RolloutScheduler, SchedulerConfig

__all__ = [
    "ContinuationManager",
    "PartialRolloutState",
    "RolloutScheduler",
    "SchedulerConfig",
]
