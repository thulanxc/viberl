"""
viberl.rollout.continuation — partial rollout state + continuation manager.

When a weight update arrives while a rollout is mid-generation, we have
two bad options and one good option:

    Bad A (abort + restart): throw away the tokens generated so far,
        restart the whole prompt under new weights. Wastes compute.

    Bad B (soft drain): pause new requests, wait for in-flight to complete,
        apply the update. Idles the training side while the slowest
        rollout finishes. (slime's `enable_partial_rollout=False` path.)

    Good (APRIL-style continuation): save the partial generation + KV
        cache handle, apply the update, then resume generation from
        where we left off under the new weights. Gets rid of the "wasted
        tokens" problem; a small slice of the trajectory is off-policy,
        which we correct via importance sampling (TIS / TOPR / CISPO).

This module implements the "good" path. The data type `PartialRolloutState`
captures everything needed to resume; `ContinuationManager` wraps the
buffer.push_partial / pop_partial semantics with a small FSM that tracks
in-flight partials so we don't double-resume or leak.

The actual *interruption* of vLLM / SGLang generation is engine-specific
and lives in the inference-server's `abort_request()` method. This module
is transport-agnostic.

Used by: rollout.scheduler; inference.vllm_server (produces
PartialRolloutState on abort).
Uses: core.buffer, core.types, stdlib.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from viberl.core.buffer import TrajectoryBuffer
from viberl.core.types import ToolDef


class PartialRolloutState(BaseModel):
    """**Scheduler-level** snapshot of an interrupted rollout, suitable for resumption.

    Wraps the engine-level ``viberl.inference.base.PartialRollout`` (which
    carries engine-specific bits like request_id and kv_cache_handle) with
    the trajectory/env context the scheduler needs to rebuild a full
    Trajectory on completion: trajectory_id, env_name, agent_name, tools,
    remaining_max_tokens, and arbitrary metadata.

    The scheduler stashes this (not the raw engine PartialRollout) into
    the buffer via ``ContinuationManager.stash`` so that on resume it can
    rebuild the user-facing Trajectory object without help from the engine.

    Required:
        trajectory_id: unique id; matches the Trajectory that will
                       eventually enter the buffer on completion.
        env_name, agent_name: re-used when building the final Trajectory.
        prompt_ids: the original prompt tokens.
        generated_so_far: tokens emitted before the interrupt.
        logprobs_so_far: per-token logprobs for generated_so_far (same length).
        old_model_version: the version that produced generated_so_far.
        remaining_max_tokens: how many more tokens the resume is allowed.

    Optional engine state:
        engine_request_id: the engine's handle for resume (vLLM abort cookie).
        kv_cache_handle: opaque engine-specific KV cache pointer. Servers
            that don't support resume-with-KV leave this None; the
            continuation then reruns prefill from generated_so_far (slower
            but correct).
        tools: if the agent was in a tool loop, the tools list so the
            resumed request has the same tool context.
        metadata: free-form extras the scheduler may have attached.

    Invariants:
        len(generated_so_far) == len(logprobs_so_far)
        remaining_max_tokens >= 0

    `model_config = ConfigDict(arbitrary_types_allowed=True)` because
    kv_cache_handle may be an engine-specific object (torch.Tensor,
    vLLM cache ref, etc).
    """
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    trajectory_id: str
    env_name: str
    agent_name: str = "default"
    prompt_ids: list[int]
    generated_so_far: list[int]
    logprobs_so_far: list[float]
    old_model_version: str
    remaining_max_tokens: int

    engine_request_id: str | None = None
    kv_cache_handle: Any = None
    tools: list[ToolDef] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ContinuationManager:
    """Tracks partial rollouts through stash → resume → complete.

    The Trainer owns one ContinuationManager bound to its TrajectoryBuffer.
    The scheduler calls `stash()` when it interrupts a rollout and
    `next_resume_target()` when it's ready to launch a new episode (at
    which point it prefers resuming a partial over starting fresh).

    We track pending partials separately from the buffer's internal list
    to make cancellation + metrics straightforward. The buffer's partial
    list is the source-of-truth storage; this manager is a thin wrapper
    with slightly more context (e.g., how long each partial has been
    waiting, for observability).
    """

    def __init__(self, buffer: TrajectoryBuffer) -> None:
        self._buffer = buffer
        # trajectory_id → number of times resume has been attempted; helps
        # cap retries for a partial that keeps hitting weight-swap interrupts.
        self._resume_attempts: dict[str, int] = {}

    def stash(self, state: PartialRolloutState) -> None:
        """Put a partial into the buffer for later resumption.

        Idempotent against the same trajectory_id: if already present, we
        don't push again (this can happen if the scheduler saw two abort
        signals in quick succession).
        """
        if self._buffer.has_partial_trajectory(state.trajectory_id):
            return
        self._buffer.push_partial(state)

    def next_resume_target(self) -> PartialRolloutState | None:
        """Return the next partial to resume, or None if the buffer is empty."""
        state = self._buffer.pop_partial()
        if state is None:
            return None
        self._resume_attempts[state.trajectory_id] = (
            self._resume_attempts.get(state.trajectory_id, 0) + 1
        )
        return state

    def resume_attempt_count(self, trajectory_id: str) -> int:
        return self._resume_attempts.get(trajectory_id, 0)

    def max_resume_attempts_exceeded(
        self, trajectory_id: str, max_attempts: int = 3,
    ) -> bool:
        """Whether this trajectory has been resumed too many times.

        `next_resume_target` increments the counter BEFORE the scheduler
        checks this, so "count > max_attempts" means "we just started the
        (max_attempts + 1)-th pop — drop it". Example: with max_attempts=3
        the scheduler runs 3 resume attempts (counter 1, 2, 3) before
        dropping on the 4th pop (counter 4 > 3).
        """
        return self.resume_attempt_count(trajectory_id) > max_attempts

    def forget(self, trajectory_id: str) -> None:
        """Drop bookkeeping for a trajectory that has completed (or been
        dropped beyond max_resume_attempts).

        The scheduler calls this after finalizing a resumed trajectory so
        the ``_resume_attempts`` dict doesn't grow unboundedly over a long
        run. Safe to call for an unknown id — it's a no-op.
        """
        self._resume_attempts.pop(trajectory_id, None)
