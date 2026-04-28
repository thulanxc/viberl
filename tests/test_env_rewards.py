"""tests/test_env_rewards.py — verify the reward + parser primitives."""
from __future__ import annotations

from viberl.env.parsers import BoxedParser, MaybeThinkParser, ThinkParser, XMLParser
from viberl.env.rewards import (
    boxed_format_reward,
    length_penalty,
    refusal_monitor,
    repetition_penalty,
    soft_overlong_penalty,
    think_format_reward,
    xml_tag_reward,
)


# ---- parsers -------------------------------------------------------------


def test_boxed_parser_extracts_last_boxed() -> None:
    parser = BoxedParser()
    assert parser.parse("Try \\boxed{1}, no, \\boxed{42}.") == "42"
    assert parser.parse("no box") is None
    assert parser.parse("") is None


def test_think_parser_returns_post_think_tail() -> None:
    parser = ThinkParser()
    assert parser.parse("<think>scratch</think>FINAL") == "FINAL"
    assert parser.parse_reasoning("<think>scratch</think>x") == "scratch"
    assert parser.parse("<think>only</think>") is None  # empty tail
    assert parser.parse("no tag") is None


def test_xml_parser_extracts_first_tag() -> None:
    parser = XMLParser(tag="answer")
    assert parser.parse("text <answer>42</answer> more") == "42"
    assert parser.parse("no tag") is None
    # Custom tag.
    parser2 = XMLParser(tag="result")
    assert parser2.parse("<result>x</result>") == "x"


def test_maybe_think_parser_strips_leading_think() -> None:
    inner = BoxedParser()
    parser = MaybeThinkParser(inner=inner)
    # With think → strip and parse tail.
    assert parser.parse("<think>scratch</think>\\boxed{7}") == "7"
    # Without think → parse whole text.
    assert parser.parse("\\boxed{8}") == "8"


# ---- rewards -------------------------------------------------------------


def test_boxed_format_reward_binary() -> None:
    assert boxed_format_reward("answer is \\boxed{x}") == 1.0
    assert boxed_format_reward("no box") == 0.0
    assert boxed_format_reward("\\boxed{}") == 0.0  # empty inner


def test_think_format_reward_binary() -> None:
    assert think_format_reward("<think>r</think>x") == 1.0
    assert think_format_reward("plain text") == 0.0


def test_xml_tag_reward_partial_score() -> None:
    # All four conditions met.
    assert xml_tag_reward("<answer>x</answer>", tag="answer") == 1.0
    # Open + close present, single each, ordered, but empty inner → 0.8.
    assert xml_tag_reward("<answer></answer>", tag="answer") == 0.8
    # Out-of-order: open + close present and single each, but
    # close-before-open and no inner content → base 0.4 + dedupe 0.2.
    out = xml_tag_reward("</answer><answer>", tag="answer")
    assert abs(out - 0.6) < 1e-9


def test_length_penalty_zero_under_target() -> None:
    assert length_penalty("short", target_chars=100) == 0.0
    # Overshoot 50 chars at default 1e-4 = -0.005.
    assert length_penalty("a" * 150, target_chars=100) == -0.005


def test_soft_overlong_penalty_ramps() -> None:
    # Within budget.
    assert soft_overlong_penalty("", max_tokens=10, soft_zone=2, tokens=5) == 0.0
    # Mid-zone.
    assert soft_overlong_penalty("", max_tokens=10, soft_zone=2, tokens=9) == -0.5
    # At/past limit.
    assert soft_overlong_penalty("", max_tokens=10, soft_zone=2, tokens=10) == -1.0
    assert soft_overlong_penalty("", max_tokens=10, soft_zone=2, tokens=20) == -1.0


def test_refusal_monitor_detects_common_refusals() -> None:
    assert refusal_monitor("I cannot help with that.") == 1.0
    assert refusal_monitor("As an AI language model...") == 1.0
    assert refusal_monitor("Sure, here's the answer.") == 0.0


def test_repetition_penalty_zero_for_diverse_text() -> None:
    text = "the quick brown fox jumps over a lazy dog quickly"
    assert repetition_penalty(text) == 0.0


def test_repetition_penalty_negative_for_loops() -> None:
    # Same bigram dominates; lower threshold to ensure the test
    # demonstrates the negative-penalty branch on a small example.
    text = "loop loop loop loop loop loop loop loop"
    out = repetition_penalty(text, ngram=2, threshold=0.5)
    assert out < 0.0
