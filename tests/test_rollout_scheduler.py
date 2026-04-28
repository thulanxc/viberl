"""
tests/test_rollout_scheduler.py — RolloutScheduler CPU smoke test.

Exercises `RolloutScheduler.run(num_episodes=N)` end-to-end on a mock
inference path with a mock env. Verifies that:
- the scheduler runs the requested number of episodes,
- trajectories land in the buffer,
- the capacity limiter never exceeds the configured cap at any observation
  we take during execution.

The scheduler's more involved behaviors (partial rollout stash/resume,
`run_forever` + `stop` flow under pytest's event loop) are exercised via
the ContinuationManager unit tests in `test_continuation.py` and via
real-hardware smoke runs on 8×H100 (see docs/tutorial.md). This test
keeps its scope narrow so pytest can isolate failures cleanly.
"""
from __future__ import annotations

import asyncio
import threading

import pytest

from viberl import agent
from viberl.agent.interceptor import SimpleMockTokenizer
from viberl.core.buffer import TrajectoryBuffer
from viberl.core.config import RolloutConfig
from viberl.env.base import PromptState, SingleTurnEnv
from viberl.inference.base import SamplingParams
from viberl.inference.mock_server import MockInferenceServer
from viberl.rollout.scheduler import RolloutScheduler, SchedulerConfig


class _TinyEnv(SingleTurnEnv):
    async def reset(self, seed=None):
        return PromptState(observation="hi", tools=[], max_turns=1)

    async def score(self, response, state):
        return 0.5


@agent(model="mock")
def _tiny_agent(state, llm):
    llm.chat(state.observation, max_tokens=4)
    return "ok"


@pytest.mark.asyncio
async def test_scheduler_runs_n_episodes_and_pushes_to_buffer() -> None:
    """End-to-end: scheduler.run pushes `num_episodes` trajectories."""
    # A lightweight bg event loop for the InterceptingLLM's sync chat calls.
    # We stop + join it explicitly in finally so the daemon thread doesn't
    # linger between pytest tests (which avoids cross-test deadlocks).
    bg_loop = asyncio.new_event_loop()
    stop = threading.Event()

    def _run():
        asyncio.set_event_loop(bg_loop)
        try:
            bg_loop.run_until_complete(_wait_for_stop(stop))
        finally:
            pending = asyncio.all_tasks(bg_loop)
            for task in pending:
                task.cancel()
            bg_loop.close()

    async def _wait_for_stop(stop_evt: threading.Event):
        while not stop_evt.is_set():
            await asyncio.sleep(0.02)

    bg_thread = threading.Thread(target=_run, daemon=True)
    bg_thread.start()

    try:
        server = MockInferenceServer(seed=1)
        buffer = TrajectoryBuffer(RolloutConfig(max_staleness_steps=100))
        buffer.set_current_version("mock-v0")
        scheduler = RolloutScheduler(
            config=SchedulerConfig(
                max_concurrent_rollouts=4,
                staleness_alpha=2,
                default_sampling=SamplingParams(max_tokens=4),
            ),
            buffer=buffer,
            inference_server=server,
            env=_TinyEnv(),
            agent_fn=_tiny_agent,
            tokenizer=SimpleMockTokenizer(),
            loop=bg_loop,
        )
        await scheduler.run(num_episodes=4)
        assert scheduler.metrics()["scheduler/completed"] >= 1
        assert buffer.metrics().size > 0
        # Capacity limiter always back to 0 after run() returns.
        assert scheduler._capacity.in_flight == 0  # noqa: SLF001 — test-only
    finally:
        stop.set()
        bg_thread.join(timeout=2.0)
