"""
tests/test_weight_sync_strategies.py — WeightSync factory + strategy dispatch.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from viberl.core.errors import InferenceServerError
from viberl.inference.base import WeightBundle
from viberl.inference.mock_server import MockInferenceServer
from viberl.inference.weight_sync import make_weight_sync


def test_make_weight_sync_dispatch() -> None:
    """Factory returns an object with the right .mode for each supported mode."""
    for mode in (
        "mock",
        "colocated_state_dict",
        "lora_adapter_only",
        "cuda_ipc",
        "bucketed_nccl",
    ):
        sync = make_weight_sync(mode)  # type: ignore[arg-type]
        assert sync.mode == mode


def test_make_weight_sync_unknown_mode() -> None:
    with pytest.raises(InferenceServerError):
        make_weight_sync("definitely_not_a_mode")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_mock_sync_updates_version_on_server() -> None:
    server = MockInferenceServer(initial_version="v0")
    sync = make_weight_sync("mock")
    await sync.apply(server, WeightBundle(mode="mock", version="v5"))
    assert server.current_version == "v5"


@pytest.mark.asyncio
async def test_sync_rejects_mismatched_bundle_mode() -> None:
    """A sync configured for mode X must reject a bundle declared for mode Y."""
    server = MockInferenceServer()
    sync = make_weight_sync("mock")
    bundle = WeightBundle(
        mode="cuda_ipc", version="v1", cuda_ipc_handles={"stub": "ignored"}
    )
    with pytest.raises(InferenceServerError):
        await sync.apply(server, bundle)


def test_lora_bundle_requires_state_dict_at_construction() -> None:
    """Constructing a lora_adapter_only bundle without state_dict is rejected
    by the WeightBundle validator — no need to reach the strategy layer."""
    with pytest.raises(ValidationError):
        WeightBundle(mode="lora_adapter_only", version="v1", state_dict=None)


@pytest.mark.asyncio
async def test_lora_sync_dispatches_to_apply_lora_adapter() -> None:
    server = MockInferenceServer(initial_version="v0")
    sync = make_weight_sync("lora_adapter_only")
    await sync.apply(
        server,
        WeightBundle(
            mode="lora_adapter_only", version="lora-step-1",
            state_dict={"q_proj.lora_A": 0.0},  # payload doesn't matter for mock
        ),
    )
    # MockInferenceServer appends "+lora@..." to its version on adapter load.
    assert "lora-step-1" in server.current_version


@pytest.mark.asyncio
async def test_colocated_sync_rejects_non_colocated_bundle() -> None:
    server = MockInferenceServer()
    sync = make_weight_sync("colocated_state_dict")
    with pytest.raises(InferenceServerError):
        await sync.apply(server, WeightBundle(mode="mock", version="v1"))


def test_cuda_ipc_bundle_requires_handles_at_construction() -> None:
    """Declaring cuda_ipc without handles is caught at bundle construction."""
    with pytest.raises(ValidationError):
        WeightBundle(mode="cuda_ipc", version="v1")


def test_bucketed_nccl_bundle_requires_endpoint_at_construction() -> None:
    """Declaring bucketed_nccl without an nccl_endpoint is caught at bundle construction."""
    with pytest.raises(ValidationError):
        WeightBundle(mode="bucketed_nccl", version="v1")
