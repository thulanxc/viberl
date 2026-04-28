"""
viberl.core.buffer — the TrajectoryBuffer.

Holds completed trajectories. Samples StepBatches for training. Tracks
versioned weights, staleness, and importance-ratio-relevant metrics.

Invariants (enforced by push/sample):
    B1. Every Step in the buffer satisfies all Step invariants (S1–S5).
    B2. Steps older than `max_staleness_steps` relative to current_version
        are evicted on sample (not on push — we keep them for re-scoring).
    B3. sample() never returns a StepBatch containing a step whose
        model_version is older than (current_version - max_staleness_steps).

This is a pure in-memory buffer for Phase 0. Phase 1 will add:
    - partial-rollout save/resume
    - disk-backed overflow
    - async producers via an asyncio queue

Used by: trainer, agent.sdk (pushes trajectories), training.losses (reads batches).
Uses: core.types, core.config, core.errors, stdlib (collections, random).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

from viberl.core.config import RolloutConfig
from viberl.core.errors import StaleWeightError
from viberl.core.types import Step, StepBatch, Trajectory, validate_step

if TYPE_CHECKING:
    # TYPE_CHECKING-only to avoid a circular import with
    # viberl.rollout.continuation (which imports TrajectoryBuffer). The
    # buffer accepts and returns `PartialRolloutState` in method
    # signatures, but never isinstance-checks or constructs it — so a
    # forward reference is sufficient at runtime.
    from viberl.rollout.continuation import PartialRolloutState


@dataclass
class BufferMetrics:
    """Snapshot of buffer state. Emitted every N steps by the trainer.

    Interpret:
        - size: total steps currently stored
        - mean_staleness: average (current_version_idx - step_version_idx)
        - p95_staleness: 95th percentile staleness (high p95 ⇒ buffer lagging)
        - reject_rate: fraction of pushes refused since the last metrics reset
        - mean_reward / max_reward: scalar-reward summary over stored steps
    """
    size: int = 0
    num_trajectories: int = 0
    current_version_idx: int = 0
    mean_staleness: float = 0.0
    p95_staleness: float = 0.0
    max_staleness: float = 0.0
    reject_rate: float = 0.0
    mean_reward: float = 0.0
    max_reward: float = 0.0

    num_partials: int = 0

    def as_dict(self) -> dict[str, float]:
        return {
            "buffer/size": float(self.size),
            "buffer/trajectories": float(self.num_trajectories),
            "buffer/current_version_idx": float(self.current_version_idx),
            "buffer/mean_staleness": self.mean_staleness,
            "buffer/p95_staleness": self.p95_staleness,
            "buffer/max_staleness": self.max_staleness,
            "buffer/reject_rate": self.reject_rate,
            "buffer/mean_reward": self.mean_reward,
            "buffer/max_reward": self.max_reward,
            "buffer/partials": float(self.num_partials),
        }


class TrajectoryBuffer:
    """In-memory buffer of completed + partial trajectories.

    Construction:
        TrajectoryBuffer(config=RolloutConfig())

    Typical use (trainer):
        buf.set_current_version("policy-step-5")
        buf.push(trajectory)
        batch = buf.sample(n=64)

    Partial rollouts (APRIL-style continuation):
        buf.push_partial(partial_state)     — stash an interrupted rollout
        state = buf.pop_partial()           — retrieve oldest partial to resume
        buf.has_partials()                  — for the scheduler to decide
                                              between resuming and starting fresh

    Partial trajectories are stored separately and never returned by
    `sample()` — they are only valid training data after they have been
    resumed to completion. The scheduler drains `pop_partial()` before
    launching new episodes so older partials don't accumulate.

    Thread-safety: **not** thread-safe by itself. In sync mode the trainer
    owns the buffer and everything happens on one event loop. In async mode
    (rollout/scheduler.py), the scheduler wraps access with an internal
    asyncio.Lock so push/sample/pop_partial interleave safely with a single
    training consumer.
    """

    def __init__(self, config: RolloutConfig):
        self._config = config
        self._trajectories: list[Trajectory] = []
        # Partial rollouts awaiting resumption. Separate storage keeps sample()
        # simple — it never needs to filter partials out.
        # deque + parallel set so pop_partial is O(1) and
        # has_partial_trajectory is O(1) instead of O(N). Keeps the buffer
        # responsive when many rollouts pause concurrently (e.g. during a
        # weight swap stampede in async mode).
        from collections import deque
        self._partial_states: deque[PartialRolloutState] = deque()
        self._partial_state_ids: set[str] = set()
        # Ordered list of weight versions we've seen, in order of appearance.
        # Index in this list = "version idx" used for staleness math.
        self._version_order: list[str] = []
        self._version_idx: dict[str, int] = {}
        self._current_version: str | None = None
        self._rng = random.Random(self._config.__hash__())

        # Reject-rate bookkeeping since last metrics() call.
        self._n_push_attempts = 0
        self._n_push_rejects = 0

    # ---- version bookkeeping ------------------------------------------------

    def set_current_version(self, version: str) -> None:
        """Declare the weights we're currently training from.

        Every trajectory pushed after this call will be compared against
        this version for staleness. Call this after every weight update.
        """
        if not version:
            raise StaleWeightError(
                "set_current_version(version='') — version must be a non-empty string."
            )
        self._current_version = version
        if version not in self._version_idx:
            self._version_idx[version] = len(self._version_order)
            self._version_order.append(version)

    def _record_version(self, version: str) -> int:
        """Return the idx for a step's version, registering it if new.

        Only callers that legitimately want to mutate version state (push
        and set_current_version) should invoke this. Read-only callers
        (sample, metrics) use `_staleness_of` which is a pure query.
        """
        if version not in self._version_idx:
            self._version_idx[version] = len(self._version_order)
            self._version_order.append(version)
        return self._version_idx[version]

    def _staleness_of(self, step: Step) -> int:
        """How many versions old is this step's weights relative to current?

        Read-only — does NOT register step.model_version. If we have never
        seen this step's version, we cannot compute a distance, so we
        return 0 (treat as current). In practice this only happens for
        trajectories pushed without prior `set_current_version` or for
        versions introduced by push(): push registers versions before the
        staleness check, so steps that reach sample()/metrics() always
        have their version known here.
        """
        if self._current_version is None:
            return 0
        cur = self._version_idx[self._current_version]
        s = self._version_idx.get(step.model_version)
        if s is None:
            return 0
        return cur - s

    # ---- push / sample ------------------------------------------------------

    def push(self, trajectory: Trajectory) -> bool:
        """Add a trajectory. Returns True if accepted, False if rejected.

        Rejects if any Step is older than max_staleness_steps relative to
        current_version. A rejected trajectory does not enter the buffer and
        increments the reject-rate counter.

        Versions from rejected trajectories DO get registered in the
        version index — observing a version (even in a rejected push) is
        still useful information for staleness accounting. We do NOT roll
        back registration on reject; the step's version was a real thing
        we saw, and we want later pushes to compute staleness relative to
        it correctly.
        """
        self._n_push_attempts += 1
        # Defensive deep copy + re-validate. Pydantic ``frozen=True`` is
        # SHALLOW — ``Step.response_ids`` and ``Trajectory.steps`` are
        # plain Python lists whose contents can still be mutated by the
        # producer after ``push``. Without re-serialising here, an
        # external mutation (e.g. an env that re-uses the same list) can
        # silently change samples already accepted into the buffer,
        # corrupting training. ``model_validate(model_dump())`` rebuilds
        # the trajectory from a fresh structural copy AND re-runs every
        # validator, so this also catches any invariants that were
        # bypassed via ``model_copy(update=...)``.
        trajectory = Trajectory.model_validate(trajectory.model_dump())
        # Register versions up front so _staleness_of can compute distance
        # for fresh versions the buffer hasn't seen yet. If the trajectory
        # is rejected below we DO NOT roll back — the version was observed,
        # and rejecting on staleness doesn't invalidate that observation.
        for step in trajectory.steps:
            validate_step(step)  # defense in depth
            self._record_version(step.model_version)
        for step in trajectory.steps:
            if self._staleness_of(step) > self._config.max_staleness_steps:
                self._n_push_rejects += 1
                return False
        self._trajectories.append(trajectory)
        return True

    def sample(self, n: int) -> StepBatch:
        """Sample a StepBatch of size n for training.

        Steps older than max_staleness_steps are filtered out here as well
        (invariant B3). If fewer than n fresh steps are available, returns
        whatever we have — the caller may decide to accumulate.
        """
        if n <= 0:
            raise ValueError(f"sample(n={n}): n must be positive.")

        all_steps: list[Step] = []
        for traj in self._trajectories:
            for step in traj.steps:
                if self._staleness_of(step) <= self._config.max_staleness_steps:
                    all_steps.append(step)

        if not all_steps:
            return StepBatch(
                prompt_ids=[], response_ids=[], old_logprobs=[], rewards=[], model_versions=[],
            )

        sample_n = min(n, len(all_steps))
        chosen = self._rng.sample(all_steps, sample_n)
        # Pass through the buffer's authoritative version → chronological-
        # index map. Restricted to versions present in the chosen samples
        # (plus current_version if known) to keep the dict small without
        # losing the information OPSM needs. The full _version_idx may
        # contain entries for versions long since aged out.
        idx_keys = {s.model_version for s in chosen}
        if self._current_version is not None:
            idx_keys.add(self._current_version)
        version_index = {
            v: self._version_idx[v]
            for v in idx_keys
            if v in self._version_idx
        }
        return StepBatch(
            prompt_ids=[s.prompt_ids for s in chosen],
            response_ids=[s.response_ids for s in chosen],
            old_logprobs=[s.logprobs for s in chosen],
            rewards=[s.reward for s in chosen],
            token_rewards=(
                [s.token_rewards for s in chosen]
                if all(s.token_rewards is not None for s in chosen) else None
            ),
            model_versions=[s.model_version for s in chosen],
            group_ids=None,  # GRPO grouping set by the sampler that calls us, Phase 1
            version_index=version_index if version_index else None,
        )

    # ---- metrics / introspection -------------------------------------------

    def metrics(self) -> BufferMetrics:
        all_steps: list[Step] = [s for t in self._trajectories for s in t.steps]
        size = len(all_steps)

        if size == 0:
            reject_rate = 0.0 if self._n_push_attempts == 0 else (
                self._n_push_rejects / self._n_push_attempts
            )
            # Reset reject counters each metrics() call so rate is per-window.
            self._n_push_attempts = 0
            self._n_push_rejects = 0
            return BufferMetrics(
                reject_rate=reject_rate,
                num_partials=len(self._partial_states),
            )

        stalenesses = sorted(self._staleness_of(s) for s in all_steps)
        mean_s = sum(stalenesses) / size
        max_s = stalenesses[-1]
        p95_s = stalenesses[min(int(0.95 * size), size - 1)]
        rewards = [s.reward for s in all_steps]
        reject_rate = 0.0 if self._n_push_attempts == 0 else (
            self._n_push_rejects / self._n_push_attempts
        )
        self._n_push_attempts = 0
        self._n_push_rejects = 0

        return BufferMetrics(
            size=size,
            num_trajectories=len(self._trajectories),
            current_version_idx=(
                self._version_idx[self._current_version]
                if self._current_version is not None else 0
            ),
            mean_staleness=mean_s,
            p95_staleness=float(p95_s),
            max_staleness=float(max_s),
            reject_rate=reject_rate,
            mean_reward=sum(rewards) / size,
            max_reward=max(rewards),
            num_partials=len(self._partial_states),
        )

    def clear(self) -> None:
        """Drop all trajectories. Use sparingly — you lose data."""
        self._trajectories.clear()
        self._partial_states.clear()
        self._partial_state_ids.clear()

    def __len__(self) -> int:
        return sum(len(t.steps) for t in self._trajectories)

    def fresh_count(self) -> int:
        """Number of steps within the staleness budget — what
        ``sample()`` is willing to return.

        ``len(buffer)`` includes stale steps that ``sample()`` will
        filter out, so a streaming trainer that polls ``len(buffer)``
        for "do I have enough to train?" can busy-wait forever even
        when the buffer is full of expired steps. Use this method to
        gate the wait instead.
        """
        return sum(
            1 for traj in self._trajectories for step in traj.steps
            if self._staleness_of(step) <= self._config.max_staleness_steps
        )

    # ---- partial rollout support -------------------------------------

    def push_partial(self, state: PartialRolloutState) -> None:
        """Stash an interrupted rollout for later resumption.

        Does not affect staleness tracking or reject counters — partials
        are not training data, they're continuation handles. The scheduler
        drains this list FIFO before launching new episodes.

        The PartialRolloutState type is defined in
        `viberl.rollout.continuation` to keep this module dependency-free
        of rollout-specific code. We accept it here as a forward reference.

        Idempotent on trajectory_id: callers may legitimately push the
        same partial twice if abort + finalize race, but the deque
        and the parallel ``_partial_state_ids`` set must stay
        consistent. Without this guard, a duplicate insert leaves the
        deque holding two entries while the set holds one — after the
        first ``pop_partial`` the set forgets the id while the duplicate
        sits in the deque, and ``has_partial_trajectory`` returns False
        even though a copy exists.
        """
        if state.trajectory_id in self._partial_state_ids:
            return
        self._partial_states.append(state)
        self._partial_state_ids.add(state.trajectory_id)

    def pop_partial(self) -> PartialRolloutState | None:
        """Return the oldest partial (FIFO) or None if none queued.

        FIFO ordering prevents starvation — a partial that's been waiting
        longest gets resumed first, so the buffer doesn't grow unboundedly
        under heavy weight-swap pressure.
        """
        if not self._partial_states:
            return None
        # deque.popleft is O(1); list.pop(0) was O(N).
        state = self._partial_states.popleft()
        self._partial_state_ids.discard(state.trajectory_id)
        return state

    def has_partials(self) -> bool:
        return bool(self._partial_states)

    def num_partials(self) -> int:
        return len(self._partial_states)

    def has_partial_trajectory(self, trajectory_id: str) -> bool:
        """Whether a partial with the given trajectory_id is already queued.

        Used by ContinuationManager.stash to dedupe on multiple abort
        signals for the same rollout. Public so the manager doesn't need
        to reach into `_partial_states`. O(1) via the parallel set
        (was O(N) when scanning the underlying list).
        """
        return trajectory_id in self._partial_state_ids
