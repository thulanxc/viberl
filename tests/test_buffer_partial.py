"""
tests/test_buffer_partial.py — verify TrajectoryBuffer partial-rollout methods.

Invariants:
- push_partial adds to the partial list, not the main trajectories list.
- pop_partial is FIFO.
- sample() never returns partials.
- metrics() reports num_partials.
"""
from __future__ import annotations

from viberl.core.buffer import TrajectoryBuffer
from viberl.core.config import RolloutConfig
from viberl.rollout.continuation import PartialRolloutState


def _make_partial(tid: str) -> PartialRolloutState:
    return PartialRolloutState(
        trajectory_id=tid,
        env_name="test",
        prompt_ids=[1, 2],
        generated_so_far=[3, 4],
        logprobs_so_far=[-0.1, -0.2],
        old_model_version="v0",
        remaining_max_tokens=16,
    )


def test_push_partial_does_not_affect_main_buffer() -> None:
    buf = TrajectoryBuffer(RolloutConfig(max_staleness_steps=100))
    buf.set_current_version("v0")
    buf.push_partial(_make_partial("t1"))
    assert buf.num_partials() == 1
    assert len(buf) == 0  # main buffer empty


def test_pop_partial_is_fifo() -> None:
    buf = TrajectoryBuffer(RolloutConfig())
    buf.set_current_version("v0")
    buf.push_partial(_make_partial("first"))
    buf.push_partial(_make_partial("second"))
    buf.push_partial(_make_partial("third"))
    assert buf.pop_partial().trajectory_id == "first"
    assert buf.pop_partial().trajectory_id == "second"
    assert buf.pop_partial().trajectory_id == "third"
    assert buf.pop_partial() is None


def test_sample_ignores_partials() -> None:
    buf = TrajectoryBuffer(RolloutConfig())
    buf.set_current_version("v0")
    buf.push_partial(_make_partial("t1"))
    batch = buf.sample(10)
    assert batch.size == 0


def test_has_partials_reflects_state() -> None:
    buf = TrajectoryBuffer(RolloutConfig())
    buf.set_current_version("v0")
    assert buf.has_partials() is False
    buf.push_partial(_make_partial("t1"))
    assert buf.has_partials() is True
    buf.pop_partial()
    assert buf.has_partials() is False


def test_metrics_includes_partial_count() -> None:
    buf = TrajectoryBuffer(RolloutConfig())
    buf.set_current_version("v0")
    buf.push_partial(_make_partial("t1"))
    buf.push_partial(_make_partial("t2"))
    m = buf.metrics()
    assert m.num_partials == 2
    assert m.as_dict()["buffer/partials"] == 2.0


def test_clear_drops_partials_too() -> None:
    buf = TrajectoryBuffer(RolloutConfig())
    buf.set_current_version("v0")
    buf.push_partial(_make_partial("t1"))
    buf.clear()
    assert buf.num_partials() == 0
