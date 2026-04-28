"""
tests/test_types.py — verify the Step/Trajectory/Episode invariants.

These are the most important tests in the repo: they lock down the shape
contracts that every other module depends on. Breaking one of these tests
means a downstream module will either silently misbehave or crash far
from the root cause.
"""
from __future__ import annotations

import pytest

from viberl.core.errors import SchemaError
from viberl.core.types import (
    Episode,
    EnvReturn,
    SamplingMask,
    Step,
    ToolCall,
    ToolDef,
    Trajectory,
    validate_step,
)


def _ok_step(**overrides) -> Step:
    """Construct a minimally-valid Step; `overrides` replace fields."""
    kwargs = dict(
        prompt_ids=[1, 2, 3],
        response_ids=[4, 5, 6],
        logprobs=[-0.1, -0.2, -0.3],
        model_version="v0",
        reward=1.0,
    )
    kwargs.update(overrides)
    return Step(**kwargs)


# ---------- S1: logprobs length matches response_ids -----------------------

def test_step_invariant_S1_logprobs_length_matches_response_ids() -> None:
    # Minimally valid: same length.
    s = _ok_step(response_ids=[1, 2], logprobs=[-0.1, -0.2])
    assert len(s.logprobs) == len(s.response_ids)


def test_step_invariant_S1_logprobs_too_short_raises() -> None:
    with pytest.raises(SchemaError) as exc:
        _ok_step(response_ids=[1, 2, 3], logprobs=[-0.1])
    assert "invariant S1" in str(exc.value)


def test_step_invariant_S1_logprobs_too_long_raises() -> None:
    with pytest.raises(SchemaError) as exc:
        _ok_step(response_ids=[1], logprobs=[-0.1, -0.2])
    assert "invariant S1" in str(exc.value)


# ---------- S2: token_rewards length matches response_ids ------------------

def test_step_invariant_S2_token_rewards_optional() -> None:
    s = _ok_step(token_rewards=None)
    assert s.token_rewards is None


def test_step_invariant_S2_token_rewards_length_mismatch_raises() -> None:
    with pytest.raises(SchemaError) as exc:
        _ok_step(token_rewards=[0.1, 0.2])  # response_ids has length 3
    assert "invariant S2" in str(exc.value)


# ---------- S3: routing_decisions outer length ----------------------------

def test_step_invariant_S3_routing_decisions_optional() -> None:
    s = _ok_step(routing_decisions=None)
    assert s.routing_decisions is None


def test_step_invariant_S3_routing_decisions_length_mismatch_raises() -> None:
    with pytest.raises(SchemaError) as exc:
        _ok_step(routing_decisions=[[0], [1]])  # response_ids has length 3
    assert "invariant S3" in str(exc.value)


# ---------- S4: model_version non-empty -----------------------------------

def test_step_invariant_S4_empty_model_version_raises() -> None:
    # Pydantic's min_length=1 on the field produces a pydantic ValidationError,
    # which is an Exception subclass. We assert it's the framework's
    # validation error — not a SchemaError (Pydantic runs first).
    with pytest.raises(Exception) as exc:
        _ok_step(model_version="")
    assert "at least 1" in str(exc.value).lower() or "string_too_short" in str(exc.value)


# ---------- S5: reward is finite ------------------------------------------

def test_step_invariant_S5_nan_reward_raises() -> None:
    with pytest.raises(SchemaError) as exc:
        _ok_step(reward=float("nan"))
    assert "invariant S5" in str(exc.value)


def test_step_invariant_S5_inf_reward_raises() -> None:
    with pytest.raises(SchemaError) as exc:
        _ok_step(reward=float("inf"))
    assert "invariant S5" in str(exc.value)


# ---------- validate_step re-validation -----------------------------------

def test_validate_step_accepts_valid_step() -> None:
    s = _ok_step()
    validate_step(s)  # should not raise


# ---------- Trajectory summary properties ----------------------------------

def test_trajectory_total_reward_sums_steps() -> None:
    steps = [_ok_step(reward=1.0), _ok_step(reward=2.0), _ok_step(reward=-0.5)]
    t = Trajectory(id="t1", steps=steps, env_name="test")
    assert t.total_reward == pytest.approx(2.5)
    assert t.num_turns == 3


def test_trajectory_empty_steps_allowed() -> None:
    t = Trajectory(id="t1", steps=[], env_name="test")
    assert t.num_turns == 0
    assert t.total_reward == 0.0


# ---------- Episode requires at least one trajectory ----------------------

def test_episode_requires_at_least_one_trajectory() -> None:
    with pytest.raises(SchemaError):
        Episode(id="e1", trajectories=[])


def test_episode_with_empty_trajectory_is_allowed() -> None:
    e = Episode(id="e1", trajectories=[Trajectory(id="t1", steps=[], env_name="test")])
    assert len(e.trajectories) == 1


# ---------- ToolCall / ToolDef / EnvReturn construction -------------------

def test_tool_call_mutable_result() -> None:
    tc = ToolCall(name="calc", arguments={"expr": "1+1"})
    assert tc.result is None
    tc.result = "2"  # allowed: ToolCall is not frozen (results are set post-gen)
    assert tc.result == "2"


def test_tool_def_frozen() -> None:
    td = ToolDef(name="calc", description="d", parameters={})
    with pytest.raises(Exception):
        td.name = "other"  # type: ignore[misc]  # frozen


def test_env_return_rejects_nan_reward() -> None:
    with pytest.raises(SchemaError):
        EnvReturn(observation="x", reward=float("nan"), done=False)


# ---------- SamplingMask minimal construction -----------------------------

def test_sampling_mask_optional_kept_hashes() -> None:
    sm = SamplingMask(method="top_p", params={"p": 0.9})
    assert sm.per_token_kept_hashes is None
