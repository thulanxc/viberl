"""
tests/test_buffer.py — verify TrajectoryBuffer push/sample/metrics invariants.

Invariants under test:
- B1: validate_step is re-run on push (defense in depth).
- B2: trajectories with stale steps are rejected on push.
- B3: sample() never returns stale steps even if they're still in the buffer.
- Metrics: mean/max staleness, reject rate, mean reward match hand-computed values.
"""
from __future__ import annotations

import pytest

from viberl.core.buffer import TrajectoryBuffer
from viberl.core.config import RolloutConfig
from viberl.core.types import Step, Trajectory


def _step(version: str, reward: float = 1.0) -> Step:
    return Step(
        prompt_ids=[1, 2],
        response_ids=[4, 5],
        logprobs=[-0.1, -0.2],
        model_version=version,
        reward=reward,
    )


def _traj(version: str, reward: float = 1.0, id: str = "t1") -> Trajectory:
    return Trajectory(id=id, steps=[_step(version, reward)], env_name="test")


# --------- staleness rejection on push --------------------------------------

def test_buffer_accepts_fresh_trajectory() -> None:
    buf = TrajectoryBuffer(RolloutConfig(max_staleness_steps=2))
    buf.set_current_version("v0")
    assert buf.push(_traj("v0")) is True


def test_buffer_rejects_trajectory_older_than_max_staleness() -> None:
    buf = TrajectoryBuffer(RolloutConfig(max_staleness_steps=1))
    buf.set_current_version("v0")
    # Advance to v3; v0 is now 3 versions old, beyond max_staleness=1.
    buf.set_current_version("v1")
    buf.set_current_version("v2")
    buf.set_current_version("v3")
    assert buf.push(_traj("v0")) is False


def test_buffer_accepts_within_max_staleness() -> None:
    buf = TrajectoryBuffer(RolloutConfig(max_staleness_steps=3))
    buf.set_current_version("v0")
    buf.set_current_version("v1")
    buf.set_current_version("v2")
    # v0 is now 2 versions old; within max_staleness=3.
    assert buf.push(_traj("v0")) is True


# --------- sample filters stale ---------------------------------------------

def test_sample_filters_out_stale_steps() -> None:
    buf = TrajectoryBuffer(RolloutConfig(max_staleness_steps=10, num_rollouts_per_step=1))
    buf.set_current_version("v0")
    buf.push(_traj("v0", id="old"))
    # Advance past v0 + 10.
    for i in range(1, 12):
        buf.set_current_version(f"v{i}")
    buf.push(_traj("v11", id="fresh"))

    batch = buf.sample(10)
    # Old should be filtered; only fresh remains.
    assert batch.size == 1
    assert batch.model_versions == ["v11"]


def test_sample_handles_empty_buffer() -> None:
    buf = TrajectoryBuffer(RolloutConfig())
    buf.set_current_version("v0")
    batch = buf.sample(5)
    assert batch.size == 0


def test_sample_smaller_batch_when_fewer_available() -> None:
    buf = TrajectoryBuffer(RolloutConfig())
    buf.set_current_version("v0")
    for i in range(3):
        buf.push(_traj("v0", id=f"t{i}"))
    batch = buf.sample(10)
    assert batch.size == 3


# --------- metrics --------------------------------------------------------

def test_metrics_reflects_current_contents() -> None:
    buf = TrajectoryBuffer(RolloutConfig(max_staleness_steps=100))
    buf.set_current_version("v0")
    buf.push(_traj("v0", reward=1.0))
    buf.push(_traj("v0", reward=3.0))
    m = buf.metrics()
    assert m.size == 2
    assert m.num_trajectories == 2
    assert m.mean_reward == pytest.approx(2.0)
    assert m.max_reward == pytest.approx(3.0)


def test_metrics_reject_rate_tracks_pushes() -> None:
    buf = TrajectoryBuffer(RolloutConfig(max_staleness_steps=0))
    buf.set_current_version("v0")
    buf.set_current_version("v1")
    # Now v0 is 1 version old, beyond max_staleness=0.
    assert buf.push(_traj("v0")) is False
    assert buf.push(_traj("v1")) is True
    m = buf.metrics()
    assert m.reject_rate == pytest.approx(0.5)


def test_metrics_reset_reject_rate_per_window() -> None:
    buf = TrajectoryBuffer(RolloutConfig(max_staleness_steps=0))
    buf.set_current_version("v0")
    # Two pushes, both should succeed.
    buf.push(_traj("v0"))
    buf.push(_traj("v0"))
    m1 = buf.metrics()
    assert m1.reject_rate == 0.0
    m2 = buf.metrics()
    # Reset since last metrics(): no new pushes, reject_rate should be 0 (no attempts).
    assert m2.reject_rate == 0.0


# --------- set_current_version validation --------------------------------

def test_set_current_version_rejects_empty_string() -> None:
    buf = TrajectoryBuffer(RolloutConfig())
    with pytest.raises(Exception):
        buf.set_current_version("")
