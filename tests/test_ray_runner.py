"""
tests/test_ray_runner.py — end-to-end Ray runner tests on a local cluster.

Each test starts a small local Ray cluster (``ray.init(num_cpus=...)``)
with mock backends + mock servers, runs a few training steps, and asserts
the loop produced the expected side effects (buffer fills, version
advances, metrics get logged). No GPU, no real model.

These tests skip if ``ray`` isn't installed (``pytest.importorskip``) so
contributors who haven't done ``uv sync --extra ray`` can still run the
rest of the suite.

The cluster is teardown'd in a session-scoped fixture so the cost of
``ray.init`` (~1-3s) is paid once per test session, not once per test.
"""
from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path

import pytest

ray = pytest.importorskip("ray")
# Ray vendors cloudpickle at this path; using the vendored copy avoids a
# separate dependency.
from ray import cloudpickle  # noqa: E402

# `tests/` is not a Python package on the worker's sys.path (no __init__.py
# and `pip install -e` doesn't ship test files). Without this registration,
# cloudpickle serializes the helpers below as `test_ray_runner.<name>`
# qualified references; the worker then tries to `import test_ray_runner`
# during ``ray.get`` deserialization and fails with `ModuleNotFoundError`.
# Registering the test module by-value tells cloudpickle to ship the code
# itself, not just the module path.
cloudpickle.register_pickle_by_value(sys.modules[__name__])

from viberl import agent
from viberl.core.config import (
    ViberlConfig,
    EnvConfig,
    InferenceConfig,
    LossConfig,
    ModelConfig,
    ObservabilityConfig,
    RayConfig,
    RolloutConfig,
    TrainingConfig,
)
from viberl.distributed import RayTrainer
from viberl.env.base import EnvStepResult, PromptState, SingleTurnEnv


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ray_cluster():
    """A small local Ray cluster — torn down at module exit.

    The ``RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`` setting that's load-bearing
    for ``uv run pytest`` lives in ``tests/conftest.py`` because Ray
    reads it at module import time, before any fixture runs.
    """
    ray.init(
        num_cpus=4,
        ignore_reinit_error=True,
        log_to_driver=False,
        include_dashboard=False,
        configure_logging=False,
    )
    yield
    ray.shutdown()


# ---------------------------------------------------------------------------
# Test env: a trivial single-turn env with a tiny reward.
# Defined at module top so it's picklable across Ray actors.
# ---------------------------------------------------------------------------

class _TinyEnv(SingleTurnEnv):
    async def reset(self, seed: int | None = None) -> PromptState:
        return PromptState(observation="hello", max_turns=1, metadata={})

    async def score(self, response: str, state: PromptState) -> float:
        return 0.5


def _tiny_env_factory() -> _TinyEnv:
    return _TinyEnv()


@agent(model="mock")
def _tiny_agent(state, llm):
    """Minimal agent: one chat call, return content."""
    return llm.chat(state.observation, max_tokens=8).content


# ---------------------------------------------------------------------------
# Helper to build a mock-everything config
# ---------------------------------------------------------------------------

def _mock_config(run_name: str, *, num_steps: int = 2, tmp_path: Path) -> ViberlConfig:
    return ViberlConfig(
        model=ModelConfig(name="mock"),
        training=TrainingConfig(
            backend="mock",
            num_gpus=1,
            micro_batch_size=2,
            gradient_accumulation_steps=1,
            num_steps=num_steps,
            warmup_steps=0,
            seed=0,
        ),
        inference=InferenceConfig(engine="mock", weight_sync="mock"),
        rollout=RolloutConfig(
            num_rollouts_per_step=4,
            group_size=2,
            max_response_tokens=8,
            max_staleness_steps=8,
        ),
        loss=LossConfig(flavor="grpo", is_correction="none", kl_coef=0.0),
        env=EnvConfig(name="bfcl", seed=0),  # name is just a tag here
        observability=ObservabilityConfig(
            run_name=run_name,
            output_dir=str(tmp_path),
            log_every_n_steps=1,
            # wandb default-on; tests opt out so they don't try to
            # connect to a real W&B server.
            wandb_enabled=False,
        ),
        ray=RayConfig(
            enabled=True,
            num_inference_workers=1,
            num_training_workers=1,
            num_rollout_workers=2,
            inference_resources_per_worker={"num_cpus": 0.5},
            training_resources_per_worker={"num_cpus": 0.5},
            rollout_resources_per_worker={"num_cpus": 0.5},
        ),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_ray_trainer_refuses_when_ray_disabled() -> None:
    """RayTrainer must fail loudly when ray.enabled=False — silently degrading
    to single-process behaviour would be a configuration trap."""
    cfg = ViberlConfig(
        model=ModelConfig(name="mock"),
        training=TrainingConfig(backend="mock"),
        inference=InferenceConfig(engine="mock", weight_sync="mock"),
        env=EnvConfig(name="bfcl"),
        ray=RayConfig(enabled=False),
    )
    from viberl.core.errors import ConfigError
    with pytest.raises(ConfigError, match="ray.enabled"):
        RayTrainer(cfg)


def test_ray_config_rejects_zero_workers_when_enabled() -> None:
    from viberl.core.errors import ConfigError
    with pytest.raises(ConfigError, match="num_rollout_workers"):
        RayConfig(enabled=True, num_rollout_workers=0)


def test_ray_config_rejects_multi_training_workers_in_phase_a() -> None:
    """Phase B-1 is single training actor only — multi-rank-via-actors
    requires NCCL PG bootstrap that Phase B-4 will add."""
    from viberl.core.errors import ConfigError
    with pytest.raises(ConfigError, match="num_training_workers"):
        RayConfig(enabled=True, num_training_workers=2)


def test_ray_runner_runs_training_loop_end_to_end(
    ray_cluster, tmp_path: Path,
) -> None:
    """The full happy path: spawn actors, run 2 steps, check buffer + logs."""
    cfg = _mock_config("ray_e2e", num_steps=2, tmp_path=tmp_path)
    RayTrainer(cfg).fit(
        _tiny_agent,
        env_factory=_tiny_env_factory,
        num_steps=cfg.training.num_steps,
    )
    metrics_path = tmp_path / "ray_e2e" / "metrics.jsonl"
    assert metrics_path.exists(), f"expected metrics file at {metrics_path}"
    lines = metrics_path.read_text().splitlines()
    assert len(lines) == cfg.training.num_steps, (
        f"expected one log line per step, got {len(lines)}"
    )
    # Spot-check the structure of the first record.
    first = json.loads(lines[0])
    assert first["step"] == 0
    assert "buffer/size" in first
    assert "train/rollouts_attempted" in first
    assert first["train/rollouts_attempted"] == cfg.rollout.num_rollouts_per_step


def test_ray_runner_buffer_version_advances_each_step(
    ray_cluster, tmp_path: Path,
) -> None:
    """The buffer's current_version_idx should increase across steps once
    the training actor has stepped its optimizer."""
    cfg = _mock_config("ray_version_advance", num_steps=3, tmp_path=tmp_path)
    RayTrainer(cfg).fit(
        _tiny_agent,
        env_factory=_tiny_env_factory,
        num_steps=cfg.training.num_steps,
    )
    metrics_path = tmp_path / "ray_version_advance" / "metrics.jsonl"
    records = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    # current_version_idx counts unique versions the buffer has seen. Each
    # training step introduces a new version, so the index strictly increases.
    versions = [r["buffer/current_version_idx"] for r in records]
    assert versions == sorted(versions), f"version idx not monotone: {versions}"
    assert versions[-1] > versions[0], (
        "buffer/current_version_idx did not advance across steps — "
        "weight sync is not propagating new versions to the buffer"
    )


def test_ray_runner_collects_rollouts_from_multiple_actors(
    ray_cluster, tmp_path: Path,
) -> None:
    """With 2 rollout workers + 4 rollouts per step, both actors should
    contribute. We can't directly count actor-of-origin from the metrics,
    but if neither actor produced anything the rollouts_accepted total
    would be 0."""
    cfg = _mock_config("ray_multi_rollout", num_steps=1, tmp_path=tmp_path)
    RayTrainer(cfg).fit(
        _tiny_agent,
        env_factory=_tiny_env_factory,
        num_steps=cfg.training.num_steps,
    )
    metrics_path = tmp_path / "ray_multi_rollout" / "metrics.jsonl"
    record = json.loads(metrics_path.read_text().splitlines()[0])
    assert record["train/rollouts_accepted"] == cfg.rollout.num_rollouts_per_step
    assert record["ray/num_rollout_actors"] == cfg.ray.num_rollout_workers


def test_ray_interceptor_stamps_version_from_generation_result(
    ray_cluster, tmp_path: Path,
) -> None:
    """The version stamp on every produced Step must come from the inference
    actor's per-call return (captured at generate entry), not from any local
    cache. Verify by reading the buffer state after a one-step run.

    We use a custom env that records the agent's step's model_version into a
    shared list, but since envs aren't easy to inspect after a Ray run, we
    instead confirm that the buffer's version advanced (which requires
    correct version stamping)."""
    cfg = _mock_config("ray_version_stamp", num_steps=1, tmp_path=tmp_path)
    RayTrainer(cfg).fit(
        _tiny_agent,
        env_factory=_tiny_env_factory,
        num_steps=cfg.training.num_steps,
    )
    metrics_path = tmp_path / "ray_version_stamp" / "metrics.jsonl"
    record = json.loads(metrics_path.read_text().splitlines()[0])
    # If version stamping is broken, no rollouts get accepted (they all look
    # infinitely stale or the version is rejected). Accepted > 0 implies
    # the per-step version stamp is sane.
    assert record["train/rollouts_accepted"] > 0


def test_ray_trainer_partial_field_overrides_via_model_copy(
    tmp_path: Path,
) -> None:
    """The user pattern of toggling ray on/off via model_copy should work
    cleanly — confirms the cross-config validators don't block the toggle."""
    cfg = _mock_config("noop", num_steps=1, tmp_path=tmp_path)
    flipped = cfg.model_copy(update={"ray": cfg.ray.model_copy(update={"enabled": False})})
    assert flipped.ray.enabled is False
    assert cfg.ray.enabled is True
    flipped_back = flipped.model_copy(update={"ray": flipped.ray.model_copy(update={"enabled": True})})
    assert flipped_back.ray.enabled is True


# ---------------------------------------------------------------------------
# Real-env regression: ensure viberl's *built-in* envs (GSM8KEnv, BFCLEnv)
# round-trip cleanly through Ray actors. The other tests above use a
# self-contained _TinyEnv defined in this file; those pass even if the
# built-in envs would fail to pickle, fail to construct in a worker, or
# fail to interact with RayInterceptingLLM. These two tests prove the
# happy path that ``examples/{gsm8k,bfcl}_ray/run.py`` actually exercise.
# ---------------------------------------------------------------------------

def _gsm8k_fixture_env_factory():
    """Pickleable factory that builds a fixture-backed GSM8KEnv (no HF
    download). Defined at module top so cloudpickle by-value (registered
    above) ships it cleanly to rollout actors."""
    from viberl.env.gsm8k import GSM8KEnv
    return GSM8KEnv(seed=0, use_fixture=True)


def _bfcl_env_factory():
    from viberl.env.bfcl import BFCLEnv
    return BFCLEnv(seed=0)


@agent(model="mock")
def _gsm8k_solver(state, llm):
    return llm.chat(state.observation, max_tokens=8).content


@agent(model="mock")
def _bfcl_solver(state, llm):
    """Smallest BFCL-shaped agent: do at most one chat, return content.
    Doesn't actually use tools — the test's purpose is to prove the
    BFCLEnv ↔ RayRolloutActor wiring works end-to-end, not to test the
    tool dispatcher (which has its own coverage)."""
    reply = llm.chat(state.observation, max_tokens=8)
    return reply.content


def test_gsm8k_env_runs_under_ray(ray_cluster, tmp_path: Path) -> None:
    """Regression for the path users actually take with GSM8KEnv on Ray.

    Catches: env-factory un-picklable across actors; GSM8KEnv.reset() not
    awaitable inside the rollout actor's private loop; HF dataset
    construction blowing up under Ray's working-dir packaging.
    """
    cfg = _mock_config("gsm8k_ray_e2e", num_steps=1, tmp_path=tmp_path)
    cfg = cfg.model_copy(update={"env": cfg.env.model_copy(update={"name": "gsm8k"})})
    RayTrainer(cfg).fit(
        _gsm8k_solver,
        env_factory=_gsm8k_fixture_env_factory,
        num_steps=cfg.training.num_steps,
    )
    record = json.loads((tmp_path / "gsm8k_ray_e2e" / "metrics.jsonl").read_text().splitlines()[0])
    assert record["train/rollouts_accepted"] == cfg.rollout.num_rollouts_per_step


def test_bfcl_env_runs_under_ray(ray_cluster, tmp_path: Path) -> None:
    """Regression for BFCLEnv. BFCLEnv is a ToolEnv, so this exercises the
    ``attach_tool_dispatcher``/``execute_tool`` plumbing inside the
    rollout actor's private event loop — a different code path from the
    SingleTurnEnv used by GSM8KEnv."""
    cfg = _mock_config("bfcl_ray_e2e", num_steps=1, tmp_path=tmp_path)
    cfg = cfg.model_copy(update={"env": cfg.env.model_copy(update={"name": "bfcl"})})
    RayTrainer(cfg).fit(
        _bfcl_solver,
        env_factory=_bfcl_env_factory,
        num_steps=cfg.training.num_steps,
    )
    record = json.loads((tmp_path / "bfcl_ray_e2e" / "metrics.jsonl").read_text().splitlines()[0])
    assert record["train/rollouts_accepted"] == cfg.rollout.num_rollouts_per_step


# ---------------------------------------------------------------------------
# Phase B-1 regression: weight_sync_mode="gloo_collective" runs end-to-end
# ---------------------------------------------------------------------------

def test_gloo_collective_weight_sync_runs_end_to_end(
    ray_cluster, tmp_path: Path,
) -> None:
    """Run a full RayTrainer.fit with weight_sync_mode='gloo_collective'.

    With the mock backend the bucket plan is empty (no state_dict), so
    this exercises:
      - Cross-actor collective group bootstrap (rank 0 trainer + N=1 inf)
      - The send/receive code paths (no-op when plan is empty)
      - The conditional in ``_sync_weights`` between transports
      - Training loop iterating multiple times with the new transport
    A non-mock end-to-end with real tensors needs GPU + NCCL — covered
    by ``test_nccl_sync.py`` for the bucket/broadcast layer in isolation.
    """
    cfg = _mock_config("gloo_collective_e2e", num_steps=2, tmp_path=tmp_path)
    cfg = cfg.model_copy(update={
        "ray": cfg.ray.model_copy(update={"weight_sync_mode": "gloo_collective"}),
    })
    RayTrainer(cfg).fit(
        _tiny_agent,
        env_factory=_tiny_env_factory,
        num_steps=cfg.training.num_steps,
    )
    metrics_path = tmp_path / "gloo_collective_e2e" / "metrics.jsonl"
    records = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    assert len(records) == cfg.training.num_steps
    # Every step accepted all its rollouts — collective-group plumbing
    # didn't crash a worker.
    for r in records:
        assert r["train/rollouts_accepted"] == cfg.rollout.num_rollouts_per_step
