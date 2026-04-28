"""
tests/test_mock_server.py — verify MockInferenceServer produces Protocol-valid output.
"""
from __future__ import annotations

import asyncio

import pytest

from viberl.core.errors import InferenceServerError
from viberl.inference.base import InferenceServer, SamplingParams, WeightBundle
from viberl.inference.mock_server import MockInferenceServer


def test_mock_server_satisfies_protocol_type_check() -> None:
    s: InferenceServer = MockInferenceServer()
    assert s is not None


def test_mock_server_generates_returns_length_matches_logprobs() -> None:
    server = MockInferenceServer(vocab_size=128, seed=0)
    results = asyncio.run(
        server.generate_with_metadata([[1, 2, 3]], SamplingParams(max_tokens=8))
    )
    assert len(results) == 1
    assert len(results[0].response_ids) == len(results[0].logprobs)
    assert len(results[0].response_ids) > 0


def test_mock_server_logprobs_are_negative() -> None:
    server = MockInferenceServer(vocab_size=128, seed=0)
    results = asyncio.run(
        server.generate_with_metadata(
            [[1], [2], [3]], SamplingParams(max_tokens=4),
        )
    )
    for r in results:
        for lp in r.logprobs:
            assert lp < 0.0


def test_mock_server_determinism_same_seed() -> None:
    s1 = MockInferenceServer(vocab_size=1000, seed=42)
    s2 = MockInferenceServer(vocab_size=1000, seed=42)
    r1 = asyncio.run(s1.generate_with_metadata([[1, 2, 3]], SamplingParams(max_tokens=8)))
    r2 = asyncio.run(s2.generate_with_metadata([[1, 2, 3]], SamplingParams(max_tokens=8)))
    assert r1[0].response_ids == r2[0].response_ids


def test_mock_server_empty_prompt_list_returns_empty() -> None:
    server = MockInferenceServer(seed=0)
    results = asyncio.run(server.generate_with_metadata([], SamplingParams(max_tokens=4)))
    assert results == []


def test_mock_server_max_tokens_zero_raises() -> None:
    server = MockInferenceServer(seed=0)
    with pytest.raises(InferenceServerError):
        asyncio.run(
            server.generate_with_metadata([[1]], SamplingParams(max_tokens=0))
        )


def test_mock_server_swap_weights_updates_version() -> None:
    server = MockInferenceServer(seed=0, initial_version="mock-v0")
    assert server.current_version == "mock-v0"
    asyncio.run(server.swap_weights(WeightBundle(mode="mock", version="mock-v5")))
    assert server.current_version == "mock-v5"


def test_mock_server_swap_weights_rejects_non_mock_bundle() -> None:
    server = MockInferenceServer(seed=0)
    # Construct a valid cuda_ipc bundle (payload matches declared mode),
    # and verify the mock server rejects it because its only supported
    # WeightSyncMode is "mock".
    bundle = WeightBundle(
        mode="cuda_ipc", version="v1", cuda_ipc_handles={"stub": "ignored"}
    )
    with pytest.raises(InferenceServerError):
        asyncio.run(server.swap_weights(bundle))


def test_mock_server_shutdown_is_idempotent() -> None:
    server = MockInferenceServer(seed=0)
    asyncio.run(server.shutdown())
    asyncio.run(server.shutdown())  # no error


def test_mock_server_vocab_size_zero_raises() -> None:
    with pytest.raises(InferenceServerError):
        MockInferenceServer(vocab_size=0)
