"""
tests/test_continuation.py — PartialRolloutState + ContinuationManager.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from viberl.core.buffer import TrajectoryBuffer
from viberl.core.config import RolloutConfig
from viberl.rollout.continuation import ContinuationManager, PartialRolloutState


def _mk(tid: str = "t") -> PartialRolloutState:
    return PartialRolloutState(
        trajectory_id=tid,
        env_name="test",
        prompt_ids=[1, 2],
        generated_so_far=[3, 4],
        logprobs_so_far=[-0.1, -0.2],
        old_model_version="v0",
        remaining_max_tokens=16,
    )


def test_partial_state_forbid_unknown_field() -> None:
    with pytest.raises(ValidationError):
        PartialRolloutState(
            trajectory_id="t",
            env_name="e",
            prompt_ids=[],
            generated_so_far=[],
            logprobs_so_far=[],
            old_model_version="v",
            remaining_max_tokens=0,
            mystery_field="oops",  # type: ignore[call-arg]
        )


def test_partial_state_frozen() -> None:
    p = _mk()
    with pytest.raises(ValidationError):
        p.remaining_max_tokens = 100  # type: ignore[misc]


def test_continuation_manager_stash_and_pop() -> None:
    buf = TrajectoryBuffer(RolloutConfig())
    mgr = ContinuationManager(buf)
    mgr.stash(_mk("a"))
    mgr.stash(_mk("b"))
    assert mgr.next_resume_target().trajectory_id == "a"
    assert mgr.next_resume_target().trajectory_id == "b"
    assert mgr.next_resume_target() is None


def test_continuation_manager_stash_idempotent_on_same_id() -> None:
    buf = TrajectoryBuffer(RolloutConfig())
    mgr = ContinuationManager(buf)
    mgr.stash(_mk("a"))
    mgr.stash(_mk("a"))  # duplicate
    # Only one should be queued.
    assert buf.num_partials() == 1


def test_continuation_manager_resume_attempt_counter() -> None:
    """max_resume_attempts=3 means 3 real attempts, drop on the 4th pop.

    next_resume_target increments the counter BEFORE the scheduler
    checks, so attempts==N+1 is the signal to drop (the pop that would
    have been attempt N+1 is discarded).
    """
    buf = TrajectoryBuffer(RolloutConfig())
    mgr = ContinuationManager(buf)
    mgr.stash(_mk("a"))
    mgr.next_resume_target()
    assert mgr.resume_attempt_count("a") == 1
    assert not mgr.max_resume_attempts_exceeded("a", max_attempts=3)
    # Two more resume attempts → counter 3, still within budget.
    mgr.stash(_mk("a"))
    mgr.next_resume_target()
    mgr.stash(_mk("a"))
    mgr.next_resume_target()
    assert mgr.resume_attempt_count("a") == 3
    assert not mgr.max_resume_attempts_exceeded("a", max_attempts=3)
    # A 4th pop crosses the threshold — now exceeded.
    mgr.stash(_mk("a"))
    mgr.next_resume_target()
    assert mgr.resume_attempt_count("a") == 4
    assert mgr.max_resume_attempts_exceeded("a", max_attempts=3)
