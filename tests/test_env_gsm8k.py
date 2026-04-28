"""
tests/test_env_gsm8k.py — verify GSM8KEnv behavior using the built-in fixture.

Uses `use_fixture=True` so the test runs offline and deterministically.
"""
from __future__ import annotations

import asyncio

import pytest

from viberl.env.gsm8k import GSM8KEnv, _extract_answer


def test_gsm8k_reset_returns_prompt_with_gold_in_metadata() -> None:
    env = GSM8KEnv(use_fixture=True, seed=0)
    state = asyncio.run(env.reset())
    assert "Solve this math problem" in state.observation
    assert "gold" in state.metadata
    assert isinstance(state.metadata["gold"], str)


def test_gsm8k_reset_seed_reproducibility() -> None:
    env1 = GSM8KEnv(use_fixture=True)
    env2 = GSM8KEnv(use_fixture=True)
    s1 = asyncio.run(env1.reset(seed=123))
    s2 = asyncio.run(env2.reset(seed=123))
    assert s1.metadata["question"] == s2.metadata["question"]


def test_gsm8k_score_full_boxed_match() -> None:
    env = GSM8KEnv(use_fixture=True, seed=0)
    state = asyncio.run(env.reset())
    gold = state.metadata["gold"]
    response = f"Some reasoning here.\n#### {gold}"
    reward = asyncio.run(env.score(response, state))
    assert reward == 1.0


def test_gsm8k_score_no_commitment_returns_zero() -> None:
    """M7: without a delimited commitment (#### or \\boxed{}), reward is 0.

    This was previously the "last number match" behavior — a response
    ending "answer is 42." scored 1.0 by extracting 42 as the last
    number. That heuristic was reward-hackable: a response ending with
    "(Confidence: 0.95)" extracted 0.95, scoring 0; a model that
    learned to append a confidence token "won" by accident.
    """
    env = GSM8KEnv(use_fixture=True, seed=0)
    state = asyncio.run(env.reset())
    gold = state.metadata["gold"]
    response = f"Let me compute. The answer is {gold}."
    # No #### or \boxed{} → reward 0 even though the gold appears in the text.
    reward = asyncio.run(env.score(response, state))
    assert reward == 0.0


def test_gsm8k_score_boxed_form_works() -> None:
    """M7: \\boxed{...} is a valid commitment form."""
    env = GSM8KEnv(use_fixture=True, seed=0)
    state = asyncio.run(env.reset())
    gold = state.metadata["gold"]
    response = f"Let me compute. The answer is \\boxed{{{gold}}}."
    reward = asyncio.run(env.score(response, state))
    assert reward == 1.0


def test_gsm8k_score_numeric_equality_handles_decimals() -> None:
    """M7: numeric equality treats '7.0' and '7' as the same answer."""
    env = GSM8KEnv(use_fixture=True, seed=0)
    state = asyncio.run(env.reset())
    gold = state.metadata["gold"]  # in the fixture all golds are integer strings
    response = f"#### {gold}.0"  # decimal form
    reward = asyncio.run(env.score(response, state))
    assert reward == 1.0


def test_gsm8k_score_wrong_answer_zero() -> None:
    env = GSM8KEnv(use_fixture=True, seed=0)
    state = asyncio.run(env.reset())
    response = "The answer is 99999999."
    reward = asyncio.run(env.score(response, state))
    assert reward == 0.0


def test_gsm8k_score_no_number_zero() -> None:
    env = GSM8KEnv(use_fixture=True, seed=0)
    state = asyncio.run(env.reset())
    response = "I don't know."
    reward = asyncio.run(env.score(response, state))
    assert reward == 0.0


def test_extract_answer_boxed_form() -> None:
    assert _extract_answer("#### 42") == "42"
    assert _extract_answer("text #### 1,234") == "1234"


def test_extract_answer_no_commitment_returns_none() -> None:
    """M7: text without #### or \\boxed{} is NOT given a last-number fallback."""
    assert _extract_answer("Some text 5 and then 42.") is None


def test_extract_answer_boxed_latex_form() -> None:
    """M7: \\boxed{x} is a valid commitment form alongside ####."""
    assert _extract_answer("Some thinking. \\boxed{42}") == "42"
    assert _extract_answer("\\boxed{1,234}") == "1234"


def test_extract_answer_empty_text() -> None:
    assert _extract_answer("") is None


def test_extract_answer_no_number() -> None:
    assert _extract_answer("no numbers here") is None
