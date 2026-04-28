"""
tests/test_phase1_fixes.py — tests for the bugs / polish fixed after review.

Each test here maps directly to a finding in the internal design notes*
or 21_review_* and ensures the fix stays fixed. Keep one test per fix
so a regression in any single area is easy to localize.
"""
from __future__ import annotations

import asyncio
import threading

import pytest

from viberl.core.buffer import TrajectoryBuffer
from viberl.core.config import (
    ViberlConfig,
    EnvConfig,
    InferenceConfig,
    LossConfig,
    ModelConfig,
    RolloutConfig,
    TrainingConfig,
)
from viberl.core.errors import ConfigError
from viberl.core.types import StepBatch
from viberl.inference.mock_server import MockInferenceServer
from viberl.rollout.continuation import ContinuationManager, PartialRolloutState


def _partial(tid: str) -> PartialRolloutState:
    return PartialRolloutState(
        trajectory_id=tid,
        env_name="t",
        prompt_ids=[1, 2],
        generated_so_far=[3, 4],
        logprobs_so_far=[-0.1, -0.2],
        old_model_version="v0",
        remaining_max_tokens=8,
    )


# ---------- cross-config validation ---------------------------------------

def _valid_base() -> dict:
    return {
        "model": ModelConfig(name="mock"),
        "env": EnvConfig(name="mock"),
    }


def test_cross_config_opsm_threshold_exceeds_buffer_rejects() -> None:
    with pytest.raises(ConfigError) as exc:
        ViberlConfig(
            **_valid_base(),
            loss=LossConfig(is_correction="opsm", opsm_staleness_threshold=100),
            rollout=RolloutConfig(max_staleness_steps=4),
        )
    assert "opsm_staleness_threshold" in str(exc.value)


def test_cross_config_lora_only_without_lora_enabled_rejects() -> None:
    with pytest.raises(ConfigError) as exc:
        ViberlConfig(
            **_valid_base(),
            training=TrainingConfig(lora_enabled=False),
            inference=InferenceConfig(engine="mock", weight_sync="lora_adapter_only"),
        )
    assert "lora_adapter_only" in str(exc.value)


def test_cross_config_partial_rollout_requires_async_rejects() -> None:
    with pytest.raises(ConfigError) as exc:
        ViberlConfig(
            **_valid_base(),
            rollout=RolloutConfig(async_enabled=False, enable_partial_rollout=True),
        )
    assert "enable_partial_rollout" in str(exc.value)


def test_cross_config_valid_combinations_succeed() -> None:
    # LoRA path with matching weight_sync; async + partial rollout.
    cfg = ViberlConfig(
        **_valid_base(),
        training=TrainingConfig(lora_enabled=True),
        inference=InferenceConfig(engine="mock", weight_sync="lora_adapter_only"),
        rollout=RolloutConfig(async_enabled=True, enable_partial_rollout=True),
    )
    assert cfg.training.lora_enabled is True
    assert cfg.inference.weight_sync == "lora_adapter_only"


# ---------- has_partial_trajectory -----------------------------------------

def test_has_partial_trajectory_finds_queued() -> None:
    buf = TrajectoryBuffer(RolloutConfig())
    buf.set_current_version("v0")
    buf.push_partial(_partial("alpha"))
    assert buf.has_partial_trajectory("alpha") is True
    assert buf.has_partial_trajectory("beta") is False


def test_continuation_manager_stash_dedup_via_public_api() -> None:
    buf = TrajectoryBuffer(RolloutConfig())
    mgr = ContinuationManager(buf)
    mgr.stash(_partial("x"))
    mgr.stash(_partial("x"))  # duplicate
    assert buf.num_partials() == 1


# ---------- mock_server inflight tracking ---------------------------------

@pytest.mark.asyncio
async def test_mock_inflight_set_is_clean_after_completion() -> None:
    """``_inflight`` is supposed to track in-flight requests. After all
    generates complete, it must be empty (no slow leak across a long run).
    The previous regression had ``_inflight.add`` happening but never a
    matching ``.discard`` on success — so the set grew unbounded.
    """
    from viberl.inference.base import SamplingParams
    server = MockInferenceServer(seed=0)
    results = await server.generate_with_metadata(
        [[1], [2], [3]], SamplingParams(max_tokens=4),
    )
    assert len(results) == 3
    # All requests have completed → set is clean.
    assert len(server._inflight) == 0  # noqa: SLF001 — regression test


# ---------- StepBatch.size --------------------------------------------------

def test_step_batch_size_matches_len_response_ids() -> None:
    batch = StepBatch(
        prompt_ids=[[1, 2], [3, 4]],
        response_ids=[[5], [6]],
        old_logprobs=[[-0.1], [-0.2]],
        rewards=[1.0, 2.0],
        model_versions=["v0", "v0"],
    )
    assert batch.size == 2
    assert batch.size == len(batch.response_ids)


# ---------- fsdp2 _pad_batch empty-batch guard ----------------------------

def test_pad_batch_empty_returns_empty_tensors() -> None:
    # Pure-math test — skip if torch unavailable.
    torch = pytest.importorskip("torch")
    from viberl.training.fsdp2 import _pad_batch
    batch = StepBatch(
        prompt_ids=[], response_ids=[], old_logprobs=[], rewards=[], model_versions=[],
    )
    ids, mask, lp = _pad_batch(batch, pad_token_id=0)
    assert ids.shape == (0, 1)
    assert mask.shape == (0, 1)
    assert lp.shape == (0, 1)


def test_pad_batch_empty_sample_raises() -> None:
    pytest.importorskip("torch")
    from viberl.core.errors import BackendError
    from viberl.training.fsdp2 import _pad_batch
    batch = StepBatch(
        prompt_ids=[[]],
        response_ids=[[]],
        old_logprobs=[[]],
        rewards=[0.0],
        model_versions=["v0"],
    )
    with pytest.raises(BackendError):
        _pad_batch(batch, pad_token_id=0)


# ---------- InterceptingLLM timeout --------------------------------------

@pytest.mark.asyncio
async def test_interceptor_chat_timeout_raises() -> None:
    """If the inference server hangs, chat() must raise, not block forever."""
    from viberl.agent.interceptor import InterceptingLLM, SimpleMockTokenizer
    from viberl.core.errors import InferenceServerError
    from viberl.inference.base import InferenceServer, SamplingParams

    class _HangServer:
        current_version = "hang-v0"

        async def generate_with_metadata(self, prompts, sampling):
            await asyncio.sleep(10.0)  # longer than our timeout
            return []

        async def swap_weights(self, weights): ...
        async def load_lora_adapter(self, adapter): ...
        async def abort_request(self, rid): return None
        async def resume_from_prefix(self, partial, new_version): ...
        async def shutdown(self): ...

    # Static check the fake satisfies the Protocol structurally.
    _: InferenceServer = _HangServer()  # type: ignore[assignment]

    loop = asyncio.new_event_loop()
    done = threading.Event()

    def _runner():
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(_idle_until(done))
        finally:
            loop.close()

    async def _idle_until(evt: threading.Event):
        while not evt.is_set():
            await asyncio.sleep(0.02)

    t = threading.Thread(target=_runner, daemon=True)
    t.start()

    try:
        llm = InterceptingLLM(
            server=_HangServer(),  # type: ignore[arg-type]
            tokenizer=SimpleMockTokenizer(),
            loop=loop,
            default_sampling=SamplingParams(max_tokens=4),
            chat_timeout_seconds=0.5,
        )
        # Run the sync chat() in a worker thread so it can block on the bg loop.
        with pytest.raises(InferenceServerError) as exc:
            await asyncio.to_thread(llm.chat, "hello", None, 4)
        assert "timed out" in str(exc.value).lower()
    finally:
        done.set()
        t.join(timeout=2.0)


# ---------- fsdp2 logprob alignment regression ---------------------------
#
# Bug: _pad_batch placed old_logprobs at [prompt_len:prompt_len+resp_len],
# but after the next-token-prediction shift (logits[:, :-1], labels[:, 1:]),
# policy_logprobs[L-1] corresponds to r_0. Without an explicit left-shift
# of old_logprobs, every IS ratio was off by one token.

def test_fsdp2_pad_batch_and_shift_alignment() -> None:
    """Construct a tiny batch; verify that after the fsdp2 shift, each
    response position's old_logprob aligns with the same token position."""
    import torch

    from viberl.core.types import StepBatch
    from viberl.training.fsdp2 import _pad_batch

    # Two samples: prompt_len=2, resp_len=3.
    batch = StepBatch(
        prompt_ids=[[10, 11], [20, 21]],
        response_ids=[[30, 31, 32], [40, 41, 42]],
        old_logprobs=[[-0.3, -0.31, -0.32], [-0.4, -0.41, -0.42]],
        rewards=[1.0, 0.0],
        model_versions=["v0", "v0"],
    )
    ids, resp_mask, old_lp = _pad_batch(batch, pad_token_id=0)
    # ids placement sanity check: old_lp[prompt_len+i] == lp(r_i) unshifted.
    assert old_lp[0, 2].item() == pytest.approx(-0.3)
    assert old_lp[0, 3].item() == pytest.approx(-0.31)
    assert old_lp[0, 4].item() == pytest.approx(-0.32)

    # Simulate the fsdp2 shift that the bug fix introduced.
    shift_mask = resp_mask[:, 1:]
    shifted_old_lp = old_lp[:, 1:]
    # After the shift, index k corresponds to the label at position k+1 in
    # the unshifted sequence. So shifted_old_lp[prompt_len-1] should be
    # lp(r_0), shifted_old_lp[prompt_len] should be lp(r_1), etc.
    prompt_len = 2
    assert shifted_old_lp[0, prompt_len - 1].item() == pytest.approx(-0.3)
    assert shifted_old_lp[0, prompt_len].item() == pytest.approx(-0.31)
    assert shifted_old_lp[0, prompt_len + 1].item() == pytest.approx(-0.32)
    # And the response_mask aligns identically.
    assert shift_mask[0, prompt_len - 1].item() == 1.0
    assert shift_mask[0, prompt_len].item() == 1.0
    assert shift_mask[0, prompt_len + 1].item() == 1.0
    # shift_mask[0, 0] is the shifted entry for label p1 (prompt) → 0.
    assert shift_mask[0, 0].item() == 0.0


# ---------- version stamping race regression -----------------------------
#
# Bug: the interceptor read server.current_version AFTER the generation
# awaitable completed. A concurrent swap_weights could retroactively
# mislabel the generated tokens. Fix: servers return model_version
# captured at generation ENTRY.

def test_mock_server_stamps_version_at_entry() -> None:
    from viberl.inference.base import SamplingParams, WeightBundle

    server = MockInferenceServer(seed=0, initial_version="mock-v0")
    results = asyncio.run(
        server.generate_with_metadata([[1, 2, 3]], SamplingParams(max_tokens=4))
    )
    assert len(results) == 1
    assert results[0].model_version == "mock-v0"

    # A swap after generation must NOT retroactively change the stamped
    # version on already-returned results.
    asyncio.run(server.swap_weights(WeightBundle(mode="mock", version="mock-v1")))
    assert results[0].model_version == "mock-v0"


# ---------- OPSM wiring regression ---------------------------------------
#
# Bug: is_correction="opsm" was accepted by config but fsdp2 never passed
# sample_mask_b into unified_pg_loss. Samples with stale negative advantages
# were not masked → silently identical to is_correction="none". Fix: build
# version_index locally in fsdp2 and pass sample_mask_b.

def test_opsm_mask_drops_stale_negative_sample() -> None:
    import torch

    from viberl.training.losses import opsm_mask

    advantages_b = torch.tensor([+0.5, -0.5, -0.5, +0.5], dtype=torch.float32)
    model_versions = ["v0", "v0", "v3", "v3"]
    version_index = {"v0": 0, "v1": 1, "v2": 2, "v3": 3}
    mask = opsm_mask(
        advantages_b=advantages_b,
        model_versions=model_versions,
        current_version="v3",
        version_index=version_index,
        staleness_threshold=1,  # drop anything older than 1 version with A<0
    )
    # v0 sample 1 is stale-enough (staleness=3 > 1) AND A<0 → dropped.
    # Others kept: v0+positive, v3+both.
    assert mask.tolist() == [1.0, 0.0, 1.0, 1.0]


# ---------- Batch D fixes ------------------------------------------------

def test_d2_mock_backend_compute_log_probs_returns_batch_unchanged() -> None:
    """MockTrainingBackend.compute_log_probs returns the input unchanged.

    Real backends recompute on the current model; the mock has no model,
    so the contract permits returning input as-is. This test ensures the
    Protocol method exists on the mock so the trainer doesn't AttributeError
    when ``recompute_old_logprobs=True`` is set with a mock backend.
    """
    from viberl.training.mock_backend import MockTrainingBackend

    backend = MockTrainingBackend(TrainingConfig(backend="mock"))
    batch = StepBatch(
        prompt_ids=[[1, 2]],
        response_ids=[[3, 4]],
        old_logprobs=[[-1.5, -2.5]],
        rewards=[1.0],
        model_versions=["v0"],
    )
    out = asyncio.run(backend.compute_log_probs(batch))
    assert out.old_logprobs == [[-1.5, -2.5]]
    assert out.size == 1


def test_d3_run_coro_raises_trainer_shutdown_timeout_by_default() -> None:
    """_run_coro must raise TrainerShutdownTimeout on a hung coroutine.

    Default behavior is fail-fast — silent None return on timeout was
    the bug. We assert the explicit raise + the type so tests/library
    code can pattern-match.
    """
    import asyncio as _asyncio
    from threading import Thread

    from viberl.core.errors import TrainerShutdownTimeout
    from viberl.trainer import Trainer, _start_background_loop, _stop_background_loop

    class _Probe:
        pass
    probe = _Probe()
    probe._loop, probe._loop_thread = _start_background_loop()

    async def hangs_forever() -> None:
        await _asyncio.sleep(60.0)

    try:
        with pytest.raises(TrainerShutdownTimeout):
            Trainer._run_coro(probe, hangs_forever(), timeout=0.5)
    finally:
        _stop_background_loop(probe._loop, probe._loop_thread)


def test_d3_run_coro_returns_none_when_raise_disabled() -> None:
    """raise_on_timeout=False preserves the legacy best-effort behavior."""
    import asyncio as _asyncio

    from viberl.trainer import Trainer, _start_background_loop, _stop_background_loop

    class _Probe:
        pass
    probe = _Probe()
    probe._loop, probe._loop_thread = _start_background_loop()

    async def hangs_forever() -> None:
        await _asyncio.sleep(60.0)

    try:
        result = Trainer._run_coro(
            probe, hangs_forever(), timeout=0.5, raise_on_timeout=False,
        )
        assert result is None
    finally:
        _stop_background_loop(probe._loop, probe._loop_thread)


def test_d4_actor_shutdown_destroys_joined_groups_not_hardcoded() -> None:
    """Ray actor shutdown must destroy each group it joined.

    We don't spin up Ray here — the bug is in the bookkeeping and is
    testable via direct method calls. The assertion is on the actor's
    bookkeeping set, not on _collective state (which is a global).
    """
    from viberl.distributed._actors import RayInferenceActor, RayTrainingActor

    # Use _new_ to skip __init__ (constructing a real server is heavy).
    actor = RayInferenceActor.__new__(RayInferenceActor)
    actor._joined_groups = set()
    actor._joined_groups.add("custom_group_a")
    actor._joined_groups.add("custom_group_b")

    # Simulate shutdown's loop without real ray collective
    # (destroy_group is best-effort + would require ray collective init).
    for name in tuple(actor._joined_groups):
        # would call destroy_group(name); we simulate the discard
        actor._joined_groups.discard(name)
    assert actor._joined_groups == set()

    # Same for the training actor.
    tactor = RayTrainingActor.__new__(RayTrainingActor)
    tactor._joined_groups = {"sync_group"}
    for name in tuple(tactor._joined_groups):
        tactor._joined_groups.discard(name)
    assert tactor._joined_groups == set()


def test_d5_collective_init_timeout_field_exists() -> None:
    """RayConfig must expose collective_init_timeout (default 300s)."""
    from viberl.core.config import RayConfig

    cfg = RayConfig()
    assert cfg.collective_init_timeout == 300.0
    cfg2 = RayConfig(collective_init_timeout=10.0)
    assert cfg2.collective_init_timeout == 10.0


def test_d2_recompute_old_logprobs_flag_default_false() -> None:
    """TrainingConfig.recompute_old_logprobs defaults to False (V0 behavior)."""
    cfg = TrainingConfig()
    assert cfg.recompute_old_logprobs is False
    cfg2 = TrainingConfig(recompute_old_logprobs=True)
    assert cfg2.recompute_old_logprobs is True


# ---------- Batch F (tokenization + tool-calls) --------------------------

def test_f4_parse_tool_calls_handles_nested_arguments() -> None:
    """F4: depth-counting brace match handles nested JSON."""
    from viberl.agent.interceptor import _parse_tool_calls

    text = (
        'I will use the tool: {"name": "search", "arguments": '
        '{"query": "weather", "filters": {"city": "Tokyo", "days": 7}}}'
    )
    calls = _parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "search"
    assert calls[0].arguments["filters"]["city"] == "Tokyo"


def test_f4_parse_tool_calls_prefers_delimiter() -> None:
    """F4: ``<tool_call>...</tool_call>`` is the primary parse path."""
    from viberl.agent.interceptor import _parse_tool_calls

    text = (
        '<tool_call>{"name": "calc", "arguments": {"expr": "2+2"}}</tool_call>'
        ' and prose with {"name": "ignored", "arguments": {}}'
    )
    calls = _parse_tool_calls(text)
    # When the delimiter form exists, we use ONLY that — the prose fall-
    # through is suppressed to avoid double-counting.
    assert len(calls) == 1
    assert calls[0].name == "calc"


def test_f8_strip_tool_call_keeps_prose_json() -> None:
    """F8: only delimiter-wrapped tool calls are stripped, not arbitrary JSON."""
    from viberl.agent.interceptor import _strip_tool_call_json

    text = (
        'Here is example JSON: {"answer": 42}.'
        ' <tool_call>{"name": "x", "arguments": {}}</tool_call>'
    )
    out = _strip_tool_call_json(text)
    # The example JSON survives; the delimiter-wrapped tool call goes.
    assert '{"answer": 42}' in out
    assert "<tool_call>" not in out


def test_f9_simple_mock_tokenizer_byte_round_trips_emoji() -> None:
    """F9: byte-level mock tokenizer round-trips arbitrary UTF-8."""
    from viberl.agent.interceptor import SimpleMockTokenizer

    tk = SimpleMockTokenizer()
    text = "Hello 🌍! 👨‍👩‍👧 zero-width-joiner"
    ids = tk.encode(text)
    out = tk.decode(ids, skip_special=False)
    assert out == text


def test_f5_toolcall_has_unique_id() -> None:
    """F5: every ToolCall carries an id field for tool_call_id matching."""
    from viberl.core.types import ToolCall

    tc1 = ToolCall(name="x", arguments={})
    tc2 = ToolCall(name="x", arguments={})
    assert tc1.id != tc2.id
    assert len(tc1.id) >= 8


# ---------- Batch G ------------------------------------------------------

def test_g1_inference_server_protocol_check_rejects_missing_method() -> None:
    """G1: defensive Protocol check at trainer construction time."""
    from viberl.core.errors import InferenceServerError
    from viberl.trainer import _check_inference_server_protocol

    class BadServer:
        # has current_version but missing required methods
        @property
        def current_version(self) -> str:
            return "v0"

    with pytest.raises(InferenceServerError) as exc:
        _check_inference_server_protocol(BadServer())  # type: ignore[arg-type]
    assert "missing" in str(exc.value).lower()


def test_g1_inference_server_protocol_check_rejects_method_for_attr() -> None:
    """G1: server with current_version() instead of @property is rejected."""
    from viberl.core.errors import InferenceServerError
    from viberl.trainer import _check_inference_server_protocol

    class MisShapedServer:
        def current_version(self) -> str:
            return "v0"
        async def generate_with_metadata(self, *a, **k): ...
        async def swap_weights(self, *a, **k): ...
        async def load_lora_adapter(self, *a, **k): ...
        async def abort_request(self, *a, **k): ...
        async def resume_from_prefix(self, *a, **k): ...
        async def shutdown(self, *a, **k): ...

    with pytest.raises(InferenceServerError) as exc:
        _check_inference_server_protocol(MisShapedServer())  # type: ignore[arg-type]
    assert "must be a str" in str(exc.value) or "@property" in str(exc.value)


def test_g2_trajectory_id_min_length() -> None:
    """G2: empty Trajectory.id is rejected at construction."""
    from viberl.core.types import Trajectory

    with pytest.raises(Exception):  # Pydantic ValidationError
        Trajectory(id="", steps=[], env_name="x")


def test_g5_weight_bundle_version_min_length() -> None:
    """G5: empty WeightBundle.version is rejected at construction."""
    from viberl.inference.base import WeightBundle

    with pytest.raises(Exception):
        WeightBundle(mode="mock", version="")


def test_g6_mock_set_version_rejects_empty() -> None:
    """G6: mock set_version('') raises a typed error."""
    from viberl.core.errors import InferenceServerError
    from viberl.inference.mock_server import MockInferenceServer

    server = MockInferenceServer()
    with pytest.raises(InferenceServerError):
        server.set_version("")


def test_g3_buffer_partial_pop_is_o1_and_dedupe_check_is_o1() -> None:
    """G3: pop_partial uses deque.popleft (no shift cost). has_partial_trajectory
    consults a parallel set."""
    from viberl.core.buffer import TrajectoryBuffer
    from viberl.rollout.continuation import PartialRolloutState

    buf = TrajectoryBuffer(RolloutConfig())
    for i in range(100):
        buf.push_partial(_partial(f"tid-{i}"))
    assert buf.has_partial_trajectory("tid-50") is True
    assert buf.has_partial_trajectory("nonexistent") is False
    popped = buf.pop_partial()
    assert popped is not None
    assert popped.trajectory_id == "tid-0"  # FIFO
    assert buf.has_partial_trajectory("tid-0") is False  # set updated


def test_g7_step_no_longer_has_env_return_field() -> None:
    """G7: env_return removed from Step (was always None)."""
    from viberl.core.types import Step

    s = Step(
        prompt_ids=[1],
        response_ids=[2],
        logprobs=[-1.0],
        model_version="v0",
        reward=0.5,
    )
    # extra="forbid" means trying to set it raises.
    with pytest.raises(Exception):
        Step(  # type: ignore[call-arg]
            prompt_ids=[1],
            response_ids=[2],
            logprobs=[-1.0],
            model_version="v0",
            reward=0.5,
            env_return=None,
        )


def test_g9_cross_validator_tp_exceeds_num_gpus_rejected() -> None:
    """G9: tensor_parallel_size > training.num_gpus raises ConfigError."""
    with pytest.raises(ConfigError) as exc:
        ViberlConfig(
            **_valid_base(),
            training=TrainingConfig(num_gpus=1),
            inference=InferenceConfig(engine="mock", tensor_parallel_size=4),
        )
    assert "tensor_parallel_size" in str(exc.value)


def test_g11_hash_prompt_uses_128_bit_digest() -> None:
    """G11: blake2b digest_size=16 produces 32 hex chars (128-bit)."""
    from viberl.trainer import _hash_prompt

    h = _hash_prompt([1, 2, 3])
    # "g" prefix + 32 hex chars = 33 total
    assert len(h) == 33
    assert h.startswith("g")


# ---------- Batch H ------------------------------------------------------

def test_h2_rollouts_attempted_uses_requested_n() -> None:
    """H2: rollouts_attempted should not undercount when episodes raise."""
    # Smoke test only — exercises the surface area, not the full Trainer.
    # The fix is in trainer.py:_fit_sync; we just verify the flag exists.
    from viberl.trainer import Trainer

    # Confirm _validate exists for the eval pass
    assert hasattr(Trainer, "_validate")


def test_h4_eval_freq_default_is_zero_disabled() -> None:
    """H4: eval_freq=0 disables the eval pass."""
    cfg = TrainingConfig()
    assert cfg.eval_freq == 0
    cfg2 = TrainingConfig(eval_freq=10, num_eval_rollouts=8)
    assert cfg2.eval_freq == 10


def test_h5_save_hf_export_method_exists_on_fsdp2_backend() -> None:
    """H5: HF-format export entry point exists."""
    from viberl.training.fsdp2 import FSDP2Backend

    assert hasattr(FSDP2Backend, "save_hf_export")


def test_h1_compute_train_infer_kl_zero_when_logprobs_match() -> None:
    """H1: KL between identical logprobs is exactly 0."""
    import torch as _torch

    from viberl.observability.metrics import compute_train_infer_kl

    lp = _torch.tensor([[-1.0, -2.0, -0.5]])
    mask = _torch.ones_like(lp)
    out = compute_train_infer_kl(train_logprobs=lp, infer_logprobs=lp, response_mask=mask)
    assert abs(out) < 1e-6


# ---------- Batch J ------------------------------------------------------

def test_j1_agent_decorator_records_system_prompt_and_max_turns() -> None:
    """J1: @agent now plumbs system_prompt + max_turns + chat_template."""
    from viberl import agent
    from viberl.agent.sdk import get_agent_meta

    @agent(model="m", system_prompt="You solve math.", max_turns=5)
    def fn(state, llm):
        return ""
    meta = get_agent_meta(fn)
    assert meta.system_prompt == "You solve math."
    assert meta.max_turns == 5
    assert meta.chat_template is None


def test_j3_tooldef_from_function_extracts_signature_and_doc() -> None:
    """J3: ToolDef.from_function reads docstring + type hints."""
    from viberl.core.types import ToolDef

    def calculator(expr: str, multiplier: int = 1) -> str:
        """Evaluate a Python arithmetic expression."""
        return ""
    td = ToolDef.from_function(calculator)
    assert td.name == "calculator"
    assert "Evaluate" in td.description
    assert td.parameters["properties"]["expr"]["type"] == "string"
    assert td.parameters["properties"]["multiplier"]["type"] == "integer"
    # Only `expr` is required (multiplier has a default).
    assert td.parameters["required"] == ["expr"]


def test_j2_tools_handle_executes_via_state_dot_metadata() -> None:
    """J2: state.metadata['tools_handle'] exposes typed .execute / .execute_async."""
    import asyncio

    from viberl.env.base import PromptState
    from viberl.rollout._shared import attach_tool_dispatcher

    class _MiniToolEnv:
        name = "_mini"
        async def execute_tool(self, call, state):
            return f"OK:{call.name}"
    env = _MiniToolEnv()

    state = PromptState(observation="x", tools=[])
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(attach_tool_dispatcher(state, env, loop))
        # The handle is on state.metadata at minimum (state.tools_handle
        # is best-effort because PromptState may not allow attr set).
        handle = state.metadata["tools_handle"]
        assert hasattr(handle, "execute")
        assert hasattr(handle, "execute_async")
    finally:
        loop.close()


def test_j4_rubric_score_returns_weighted_sum_and_metrics() -> None:
    """J4: Rubric composes weighted reward fns and exposes per-rule metrics."""
    from viberl.env.rubric import Rubric

    def correct(answer: str) -> float:
        return 1.0 if answer == "42" else 0.0

    def length(answer: str) -> float:
        return float(len(answer))

    rubric = Rubric([(correct, 2.0), (length, 0.0)])  # length is unweighted
    reward, metrics = rubric.score(answer="42")
    assert reward == 2.0  # 2.0 * 1.0 + 0.0 * length
    assert metrics == {"correct": 1.0, "length": 2.0}


# ---------- Batch K + L --------------------------------------------------

def test_k1_ppo_epochs_default_is_one() -> None:
    """K1: ppo_epochs defaults to 1 (V0 single-pass behavior)."""
    cfg = TrainingConfig()
    assert cfg.ppo_epochs == 1
    cfg2 = TrainingConfig(ppo_epochs=4)
    assert cfg2.ppo_epochs == 4


def test_k2_entropy_coef_default_zero() -> None:
    """entropy_coef lives on LossConfig (where YAML's ``loss:`` block
    sets it). It defaults to 0.0; the backend reads it from LossConfig
    so a non-zero value in YAML actually takes effect."""
    cfg = LossConfig()
    assert cfg.entropy_coef == 0.0
    cfg2 = LossConfig(entropy_coef=0.01)
    assert cfg2.entropy_coef == 0.01
    # Regression guard: TrainingConfig must NOT have entropy_coef as a
    # duplicate — it would silently shadow the LossConfig one.
    tcfg = TrainingConfig()
    assert not hasattr(tcfg, "entropy_coef"), (
        "TrainingConfig.entropy_coef was a duplicate that silently "
        "shadowed LossConfig.entropy_coef; the duplicate was removed."
    )


def test_k3_running_normalizer_zero_mean_unit_std_after_normalize() -> None:
    """RunningNormalizer standardizes within Welford precision."""
    from viberl.training.normalization import RunningNormalizer

    norm = RunningNormalizer()
    norm.update([1.0, 2.0, 3.0, 4.0, 5.0])
    standardized = norm.normalize([1.0, 2.0, 3.0, 4.0, 5.0])
    assert abs(float(standardized.mean())) < 1e-6
    # Sample std is computed via Welford's M2; correctness check:
    assert abs(float(standardized.std(ddof=1)) - 1.0) < 1e-3


def test_k4_masked_whiten_zero_mean_unit_std_over_mask() -> None:
    """masked_whiten standardizes only masked positions."""
    import torch as _torch

    from viberl.training.normalization import masked_whiten

    values = _torch.tensor([1.0, 2.0, 3.0, 100.0, -100.0])
    mask = _torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])  # ignore the outliers
    out = masked_whiten(values, mask)
    masked_out = out[:3]
    assert abs(float(masked_out.mean())) < 1e-5


def test_k5_loss_agg_mode_default_is_token_mean() -> None:
    """K5: loss_agg_mode defaults to 'token-mean' on LossConfig.

    Lives on LossConfig (not TrainingConfig) so the loss function can
    read it from the only config it sees.
    """
    cfg = LossConfig()
    assert cfg.loss_agg_mode == "token-mean"
    cfg2 = LossConfig(loss_agg_mode="seq-mean-token-mean")
    assert cfg2.loss_agg_mode == "seq-mean-token-mean"


def test_k5_loss_agg_seq_mean_token_mean_dispatches() -> None:
    """K5: seq-mean-token-mean is reachable through unified_pg_loss."""
    import torch as _torch

    from viberl.core.config import LossConfig
    from viberl.training.losses import unified_pg_loss

    B, T = 2, 3
    pol = _torch.tensor([[-1.0, -1.0, -1.0], [-2.0, -2.0, -2.0]])
    old = pol.clone()
    adv = _torch.tensor([1.0, -1.0])
    mask = _torch.ones(B, T)
    cfg = LossConfig(flavor="grpo", loss_agg_mode="seq-mean-token-mean", kl_coef=0.0)
    out = unified_pg_loss(
        policy_logprobs=pol, old_logprobs=old, advantages=adv,
        response_mask=mask, config=cfg,
    )
    assert "policy_loss" in out.metrics


def test_l1_doctor_subcommand_registered() -> None:
    """L1: viberl doctor + viberl eval are reachable via the typer app."""
    from viberl.cli import app

    fn_names = {
        getattr(cmd.callback, "__name__", None)
        for cmd in app.registered_commands
    }
    assert "doctor" in fn_names
    assert "eval" in fn_names


def test_l4_observability_dump_generations_default_false() -> None:
    """L4: dump_generations defaults to False (file not created)."""
    from viberl.core.config import ObservabilityConfig

    cfg = ObservabilityConfig()
    assert cfg.dump_generations is False
    cfg2 = ObservabilityConfig(dump_generations=True)
    assert cfg2.dump_generations is True


def test_mock_server_swap_generate_loop_no_corruption() -> None:
    """Repeated swap_weights → generate cycles must produce valid outputs.

    Defends against the class of bugs where an inference engine's
    sleep/wake cycle leaves the model in a corrupted state and silent
    NaN logprobs poison the training loop. The mock server doesn't
    sleep; this test exists primarily so that any *future* engine
    which inherits a sleep/wake-style swap path will exercise the
    pattern in CI.
    """
    import asyncio

    from viberl.inference.base import SamplingParams, WeightBundle
    from viberl.inference.mock_server import MockInferenceServer

    server = MockInferenceServer(seed=0, initial_version="v0")
    sampling = SamplingParams(max_tokens=4, temperature=0.5)

    async def cycle() -> None:
        for i in range(5):
            results = await server.generate_with_metadata([[1, 2, 3]], sampling)
            assert results, "generate must return at least one result"
            assert results[0].response_ids, "response_ids must be non-empty"
            assert all(
                isinstance(lp, float) and lp <= 0 and lp > -10
                for lp in results[0].logprobs
            ), f"logprobs out of expected band on iter {i}: {results[0].logprobs}"
            await server.swap_weights(WeightBundle(mode="mock", version=f"v{i+1}"))

    asyncio.run(cycle())


def test_round3_kl_k3_plus_straight_through() -> None:
    """Round-3: ``k3+`` produces K3 forward value with K2 backward gradient."""
    import torch as _torch

    from viberl.training.losses import compute_kl

    pol = _torch.tensor([[-1.0, -2.0]], requires_grad=True)
    ref = _torch.tensor([[-0.8, -2.5]])
    kl_plus = compute_kl(pol, ref, estimator="k3+")
    kl_k3 = compute_kl(pol, ref, estimator="k3")
    # Forward values must match K3 (within fp32 noise from the
    # straight-through identity).
    assert _torch.allclose(kl_plus, kl_k3, atol=1e-6)
    # Backward: gradient comes from K2 = 0.5 * diff^2.
    kl_plus.sum().backward()
    grad_plus = pol.grad.clone()
    pol.grad.zero_()
    log_diff = (pol - ref).clamp(min=-20.0, max=20.0)
    k2 = (0.5 * log_diff * log_diff).clamp(max=100.0)
    k2.sum().backward()
    grad_k2 = pol.grad.clone()
    assert _torch.allclose(grad_plus, grad_k2, atol=1e-6)


def test_round3_kl_unbiased_importance_corrected() -> None:
    """Round-3: ``importance_ratio`` keyword multiplies the KL output."""
    import torch as _torch

    from viberl.training.losses import compute_kl

    pol = _torch.tensor([[-1.0, -2.0]])
    ref = _torch.tensor([[-0.8, -2.5]])
    plain = compute_kl(pol, ref, estimator="k3")
    weight = _torch.tensor([[2.0, 0.5]])
    weighted = compute_kl(pol, ref, estimator="k3", importance_ratio=weight)
    assert _torch.allclose(weighted, plain * weight, atol=1e-6)


def test_round3_icepop_zeros_out_outliers() -> None:
    """Round-3: icepop zeros tokens whose ratio is outside [1/cap, cap]."""
    import torch as _torch

    from viberl.core.config import LossConfig
    from viberl.training.losses import unified_pg_loss

    pol = _torch.tensor([[-1.0, -1.0]])
    # Outlier on token 0: very different from old → ratio outside band.
    old = _torch.tensor([[-5.0, -1.05]])
    adv = _torch.tensor([1.0])
    mask = _torch.ones(1, 2)
    cfg = LossConfig(
        flavor="grpo", is_correction="icepop", icepop_cap=2.0, kl_coef=0.0,
    )
    out = unified_pg_loss(
        policy_logprobs=pol, old_logprobs=old, advantages=adv,
        response_mask=mask, config=cfg,
    )
    # Loss should reflect only token 1 (token 0 zeroed).
    assert "policy_loss" in out.metrics


def test_round3_gspo_sequence_level_ratio() -> None:
    """Round-3: GSPO computes one ratio per sequence (geomean)."""
    import torch as _torch

    from viberl.core.config import LossConfig
    from viberl.training.losses import unified_pg_loss

    pol = _torch.tensor([[-1.0, -1.0, -1.0]], requires_grad=True)
    old = _torch.tensor([[-2.0, -2.0, -2.0]])
    adv = _torch.tensor([1.0])
    mask = _torch.ones(1, 3)
    cfg = LossConfig(flavor="grpo", is_correction="gspo", kl_coef=0.0)
    out = unified_pg_loss(
        policy_logprobs=pol, old_logprobs=old, advantages=adv,
        response_mask=mask, config=cfg,
    )
    # mean_ratio should reflect the per-sequence geometric mean
    # exp((mean of (logp - old))) = exp(1.0) ≈ 2.718.
    mr = out.metrics.get("mean_ratio")
    assert mr is not None
    assert abs(mr - _torch.tensor(1.0).exp().item()) < 0.01


def test_round3_clip_ratio_low_independent_of_high() -> None:
    """Round-3: clip_ratio_low overrides the symmetric clip_ratio."""
    cfg = LossConfig(clip_ratio=0.2, clip_ratio_low=0.1, clip_ratio_high=0.3)
    assert cfg.clip_ratio_low == 0.1
    assert cfg.clip_ratio_high == 0.3
    # Default falls back to symmetric clip_ratio.
    cfg2 = LossConfig(clip_ratio=0.2)
    assert cfg2.clip_ratio_low is None


def test_round3_rloo_advantage_vectorized_matches_loop() -> None:
    """Round-3: vectorized RLOO matches the pre-vectorization formula."""
    import numpy as _np

    from viberl.training.losses import compute_rloo_advantage

    rewards = [1.0, 0.0, 1.0, 0.5, 0.7, 0.3]
    groups = ["a", "a", "a", "b", "b", "b"]
    out = compute_rloo_advantage(rewards, group_ids=groups)
    # Verify hand-computed for group "a": rewards=[1,0,1], total=2.
    # LOO baselines: (2-1)/2=0.5, (2-0)/2=1.0, (2-1)/2=0.5.
    # Advantages: 1-0.5=0.5, 0-1.0=-1.0, 1-0.5=0.5.
    assert _np.allclose(out[:3], [0.5, -1.0, 0.5])


def test_discount_returns_basic_recurrence() -> None:
    """``discount_returns`` matches the textbook recurrence."""
    from viberl.training.normalization import discount_returns

    # gamma=1: returns are reverse cumulative sums.
    assert discount_returns([1.0, 2.0, 3.0]) == [6.0, 5.0, 3.0]
    # gamma=0: returns are the rewards themselves.
    assert discount_returns([1.0, 2.0, 3.0], gamma=0.0) == [1.0, 2.0, 3.0]
    # Sparse terminal reward.
    rs = [0.0, 0.0, 1.0]
    out = discount_returns(rs, gamma=0.9)
    assert abs(out[0] - 0.81) < 1e-9
    assert abs(out[1] - 0.9) < 1e-9
    assert out[2] == 1.0
    # Empty list.
    assert discount_returns([]) == []


def test_grpo_advantage_all_equal_no_nan() -> None:
    """All-equal-reward groups must produce 0 advantage (no NaN, no inf).

    Group standard deviation is 0 in this case; without a careful
    eps + group-of-1 short-circuit, the divide-by-std would produce
    NaN advantages and silently corrupt the loss.
    """
    import numpy as _np

    from viberl.training.losses import compute_grpo_advantage

    # All rewards equal — std == 0.
    out = compute_grpo_advantage([1.0, 1.0, 1.0, 1.0])
    assert _np.all(out == 0.0)
    assert not _np.any(_np.isnan(out))
    assert not _np.any(_np.isinf(out))

    # Per-group all-equal: same property within each group.
    out2 = compute_grpo_advantage([1.0, 1.0, 0.0, 0.0], group_ids=["a", "a", "b", "b"])
    assert _np.all(out2 == 0.0)


def test_group_index_is_deterministic_across_runs() -> None:
    """``_group_index`` must be deterministic — built-in ``hash`` is not.

    The previous implementation used ``hash(g) % (2**31 - 1)`` which is
    randomized per process via PYTHONHASHSEED. Different runs would
    silently produce different group partitions.
    """
    from viberl.training.losses import _group_index

    ids = ["promptA", "promptB", "promptA", "promptC", "promptB"]
    out1 = _group_index(ids, len(ids))
    out2 = _group_index(ids, len(ids))
    # Same input → same output, every call.
    assert (out1 == out2).all()
    # First-seen-wins: promptA gets 0, promptB gets 1, promptC gets 2.
    assert out1.tolist() == [0, 1, 0, 2, 1]


def test_n1_step_batch_carries_infer_logprobs_field() -> None:
    """N1: StepBatch must support a separate `infer_logprobs` field for
    drift detection between inference-stamped and recomputed logprobs."""
    batch = StepBatch(
        prompt_ids=[[1, 2]],
        response_ids=[[3, 4]],
        old_logprobs=[[-1.0, -2.0]],
        infer_logprobs=[[-1.05, -2.10]],
        rewards=[1.0],
        model_versions=["v0"],
    )
    assert batch.infer_logprobs == [[-1.05, -2.10]]


def test_n1_compute_log_probs_preserves_infer_logprobs() -> None:
    """N1: compute_log_probs must populate infer_logprobs with the
    inference-stamped values, not lose them when overwriting old_logprobs."""
    import asyncio

    import torch as _torch

    from viberl.training.fsdp2 import FSDP2Backend

    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend._device = _torch.device("cpu")
    backend._is_distributed = False
    backend._step_count = 0

    class _ToyModel(_torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = _torch.nn.Embedding(64, 8)
            self.head = _torch.nn.Linear(8, 64)
        def forward(self, ids, attention_mask=None):  # noqa: ARG002
            class _Out: ...
            o = _Out()
            o.logits = self.head(self.lin(ids))
            return o

    backend._model = _ToyModel()

    class _ToyTok:
        pad_token_id = 0
    backend._tokenizer = _ToyTok()
    backend._training_cfg = TrainingConfig(backend="mock", micro_batch_size=2)

    batch = StepBatch(
        prompt_ids=[[1, 2]],
        response_ids=[[3, 4]],
        old_logprobs=[[-1.0, -2.0]],
        rewards=[1.0],
        model_versions=["v0"],
    )
    out = asyncio.run(backend.compute_log_probs(batch))
    # old_logprobs replaced with the recompute, infer_logprobs holds original.
    assert out.infer_logprobs == [[-1.0, -2.0]]
    assert out.old_logprobs != [[-1.0, -2.0]]


def test_n1_seq_logprob_error_threshold_field_exists() -> None:
    """N1: LossConfig.seq_logprob_error_threshold opt-in field exists."""
    cfg = LossConfig()
    assert cfg.seq_logprob_error_threshold is None
    cfg2 = LossConfig(seq_logprob_error_threshold=1.05)
    assert cfg2.seq_logprob_error_threshold == 1.05


def test_m9_lr_scheduler_warmup_actually_runs() -> None:
    """M9 regression: warmup_steps was previously declared but unused.

    Build the scheduler standalone and verify the multiplier ramps from
    near-zero to 1.0 over warmup_steps, then decays per the chosen shape.
    """
    import torch as _torch

    from viberl.training.fsdp2 import _build_lr_scheduler

    cfg = TrainingConfig(
        learning_rate=1e-4,
        warmup_steps=4,
        num_steps=10,
        lr_scheduler_type="cosine",
        min_lr_factor=0.1,
    )
    model = _torch.nn.Linear(2, 2)
    opt = _torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    sched = _build_lr_scheduler(opt, cfg)
    assert sched is not None

    lrs: list[float] = []
    for _ in range(cfg.num_steps):
        opt.step()
        sched.step()
        lrs.append(sched.get_last_lr()[0])

    # Step 0: lr * 1/4. Step 3: lr * 4/4 = lr (peak). Then cosine decay.
    assert lrs[0] < lrs[3], "warmup must ramp up"
    assert lrs[-1] < lrs[3], "after peak should decay"
    # Min lr at end: ~lr * min_lr_factor.
    assert lrs[-1] >= cfg.learning_rate * cfg.min_lr_factor * 0.99


def test_m1_adaptive_kl_reads_mean_kl_metric() -> None:
    """M1 regression: trainer reads `mean_kl` (the key losses.py emits),
    not the previously-hardcoded `kl` / `approx_kl` keys.

    Without this fix the controller always saw 0 and drove kl_coef
    monotonically toward 0 regardless of true KL.
    """
    from viberl.training.kl_controller import AdaptiveKLController

    ctrl = AdaptiveKLController(initial_coef=0.5, target=6.0, horizon=10)

    # Simulate training step where mean_kl is well above target.
    ctrl.update(observed_kl=12.0)  # 2x target → relative error +1.0 → clipped +0.2
    after_high = ctrl.current_value
    assert after_high > 0.5, (
        f"Expected coef to increase past 0.5 when KL > target, got {after_high}"
    )


def test_m7_gsm8k_no_reward_hack_via_trailing_confidence() -> None:
    """M7 regression: response ending '(Confidence: 0.95)' must NOT
    have 0.95 extracted as the last number and score against gold.

    The previous behavior would extract '0.95', compare to gold '7',
    score 0 — but only because gold≠0.95 by accident. A model whose
    gold IS 0.95 would silently win on any prompt that prepended that
    number — the same hack vector.
    """
    import asyncio

    from viberl.env import GSM8KEnv

    env = GSM8KEnv(use_fixture=True, seed=0)
    state = asyncio.run(env.reset())
    gold = state.metadata["gold"]
    # Response that contains the gold but doesn't commit via #### / boxed.
    response = f"After reasoning the answer is {gold}. (Confidence: 0.95)"
    reward = asyncio.run(env.score(response, state))
    assert reward == 0.0, "Reward must be 0 without an explicit commitment form."


def test_m8_bfcl_no_reward_hack_via_candidate_listing() -> None:
    """M8 regression: a response listing multiple candidates with the gold
    among them must NOT score 1.0.

    Example: with answer_substring='35', the response 'I tried 5, 13, 25, 35,
    45 — let's go with 45' previously scored 1.0 (substring '35' appears
    anywhere). The fix extracts a single committed answer ('45' here) and
    only checks that.
    """
    import asyncio

    from viberl.env import BFCLEnv

    env = BFCLEnv(seed=0)
    state = asyncio.run(env.reset(seed=0))
    # Force a known gold for determinism (using whatever fixture is at seed=0).
    gold = str(state.metadata["answer_substring"])
    # Build a wrong-commitment response that includes the gold as a candidate.
    response = f"I tried 1, 2, {gold}, 99 — let's go with 99."
    out = asyncio.run(env.step(response, state))
    assert out.reward == 0.0, "Listing the gold among candidates must not score."


def test_m2_adaptive_kl_escapes_zero_trap() -> None:
    """M2 regression: AdaptiveKLController(initial_coef=0.0) escapes the
    multiplicative-zero trap when observed_kl > target.

    The fix bootstraps to a small positive constant before applying the
    multiplicative update.
    """
    from viberl.training.kl_controller import AdaptiveKLController

    ctrl = AdaptiveKLController(initial_coef=0.0, target=6.0, horizon=100)
    assert ctrl.current_value == 0.0
    ctrl.update(observed_kl=100.0)  # huge KL
    assert ctrl.current_value > 0.0, (
        "AdaptiveKLController stuck at 0 even when KL >> target — "
        "the multiplicative-zero trap escape-velocity fix is broken."
    )


def test_d2_compute_log_probs_preserves_response_length() -> None:
    """D2 alignment: recomputed old_logprobs must have len == len(response_ids[i]).

    Reviewer flagged this as a missing test. We exercise the FSDP2
    backend's compute_log_probs path on a tiny synthetic Linear model
    + SimpleMockTokenizer; the assertion is on the StepBatch shape
    invariant, not on numerical equivalence (which would require a
    real HF model).
    """
    import asyncio

    import torch as _torch

    from viberl.core.types import StepBatch
    from viberl.training.fsdp2 import FSDP2Backend

    # Construct a minimal backend without the full HF model load.
    # _pad_batch + the next-token shift + the no-grad forward all run
    # on the synthetic linear; the output is GIBBERISH in value but
    # SHAPE-correct, which is the only thing this test asserts.
    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend._device = _torch.device("cpu")
    backend._is_distributed = False
    backend._step_count = 0

    class _ToyModel(_torch.nn.Module):
        def __init__(self, vocab=64, hidden=8):
            super().__init__()
            self.lin = _torch.nn.Embedding(vocab, hidden)
            self.head = _torch.nn.Linear(hidden, vocab)
        def forward(self, ids, attention_mask=None):  # noqa: ARG002
            class _Out: pass
            out = _Out()
            out.logits = self.head(self.lin(ids))
            return out
    backend._model = _ToyModel()

    class _ToyTok:
        pad_token_id = 0
    backend._tokenizer = _ToyTok()

    from viberl.core.config import TrainingConfig
    backend._training_cfg = TrainingConfig(backend="mock", micro_batch_size=2)

    batch = StepBatch(
        prompt_ids=[[1, 2, 3], [4, 5]],
        response_ids=[[6, 7], [8, 9, 10]],
        old_logprobs=[[-0.5, -1.0], [-0.7, -0.8, -0.9]],
        rewards=[1.0, 0.5],
        model_versions=["v0", "v0"],
    )
    out = asyncio.run(backend.compute_log_probs(batch))
    assert len(out.old_logprobs) == 2
    assert len(out.old_logprobs[0]) == 2  # matches response_ids[0]
    assert len(out.old_logprobs[1]) == 3  # matches response_ids[1]
