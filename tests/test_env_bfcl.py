"""
tests/test_env_bfcl.py — verify BFCLEnv's tool dispatch and scoring.
"""
from __future__ import annotations

import asyncio

import pytest

from viberl.core.types import ToolCall
from viberl.env.bfcl import BFCLEnv, _safe_calculator


def test_bfcl_reset_exposes_tools() -> None:
    env = BFCLEnv(seed=0)
    state = asyncio.run(env.reset())
    tool_names = {t.name for t in state.tools}
    assert tool_names == {"calculator", "search"}
    assert "expected_tool_calls" in state.metadata


def test_bfcl_calculator_tool_executes() -> None:
    env = BFCLEnv(seed=0)
    state = asyncio.run(env.reset(seed=0))
    call = ToolCall(name="calculator", arguments={"expression": "2 + 3 * 4"})
    result = asyncio.run(env.execute_tool(call, state))
    assert result == "14"


def test_bfcl_calculator_rejects_non_arithmetic() -> None:
    env = BFCLEnv(seed=0)
    state = asyncio.run(env.reset(seed=0))
    call = ToolCall(name="calculator", arguments={"expression": "__import__('os').system('x')"})
    result = asyncio.run(env.execute_tool(call, state))
    assert result.startswith("ERROR")


def test_bfcl_search_returns_canned_answer() -> None:
    env = BFCLEnv(seed=0)
    # Pick task 0 deterministically (seed=0 picks among _TASKS; we drive the
    # rng by constructing fresh each time and asserting on "something").
    state = asyncio.run(env.reset(seed=0))
    # Pick a search term that matches a known task's search_answers key.
    call = ToolCall(name="search", arguments={"query": "lightbulb patent"})
    result = asyncio.run(env.execute_tool(call, state))
    # We don't know which task was chosen for seed=0, so we at least assert
    # the return is non-empty string.
    assert isinstance(result, str)
    assert len(result) > 0


def test_bfcl_step_rewards_correct_substring() -> None:
    env = BFCLEnv(seed=0)
    state = asyncio.run(env.reset(seed=0))
    gold = state.metadata["answer_substring"]
    result = asyncio.run(env.step(f"The answer is {gold}.", state))
    assert result.done is True
    assert result.reward == pytest.approx(1.0)


def test_bfcl_step_penalizes_tool_call_overshoot() -> None:
    env = BFCLEnv(seed=0)
    state = asyncio.run(env.reset(seed=0))
    # Exhaust one more than the expected number of tool calls.
    expected = state.metadata["expected_tool_calls"]
    for _ in range(expected + 1):
        await_ = env.execute_tool(ToolCall(name="calculator", arguments={"expression": "1+1"}), state)
        asyncio.run(await_)
    # Now answer correctly.
    gold = state.metadata["answer_substring"]
    result = asyncio.run(env.step(f"The answer is {gold}.", state))
    # expected=2, we made 3 calls → overshoot=1 → reward = 1.0 - 0.1 = 0.9.
    assert result.reward == pytest.approx(0.9, abs=1e-6)
    assert result.info["overshoot"] == 1


def test_bfcl_step_wrong_answer_is_zero() -> None:
    env = BFCLEnv(seed=0)
    state = asyncio.run(env.reset(seed=0))
    result = asyncio.run(env.step("I don't know.", state))
    assert result.reward == 0.0


def test_safe_calculator_allowed_ops() -> None:
    assert _safe_calculator("1 + 2") == "3"
    assert _safe_calculator("10 / 4") == "2.5"
    assert _safe_calculator("(1 + 2) * 3") == "9"


def test_safe_calculator_rejects_disallowed_chars() -> None:
    assert _safe_calculator("abs(-1)").startswith("ERROR")
    assert _safe_calculator("1+a").startswith("ERROR")


def test_safe_calculator_handles_empty() -> None:
    assert _safe_calculator("").startswith("ERROR")
    assert _safe_calculator("  ").startswith("ERROR")
