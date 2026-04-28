"""
tests/test_env_pool.py — EnvPool acquire / release / shutdown semantics.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import pytest

from viberl.core.errors import EnvError
from viberl.env.base import PromptState, SingleTurnEnv
from viberl.env.pool import EnvPool


@dataclass
class _Tracker:
    created: int = 0
    closed: int = 0
    live_ids: set[int] = field(default_factory=set)


class _CountingEnv(SingleTurnEnv):
    _next_id: int = 0

    def __init__(self, tracker: _Tracker) -> None:
        self._tracker = tracker
        self._id = _CountingEnv._next_id
        _CountingEnv._next_id += 1
        tracker.created += 1
        tracker.live_ids.add(self._id)

    async def reset(self, seed=None):
        return PromptState(observation="x", tools=[], max_turns=1)

    async def score(self, response, state):
        return 0.0

    async def close(self) -> None:
        self._tracker.closed += 1
        self._tracker.live_ids.discard(self._id)


@pytest.mark.asyncio
async def test_ephemeral_pool_warmup_creates_n_envs() -> None:
    tracker = _Tracker()
    pool = EnvPool(factory=lambda: _CountingEnv(tracker), size=4, mode="ephemeral")
    await pool.warmup()
    assert tracker.created == 4
    await pool.shutdown()
    assert tracker.closed == 4


@pytest.mark.asyncio
async def test_ephemeral_pool_reuses_envs_across_leases() -> None:
    tracker = _Tracker()
    pool = EnvPool(factory=lambda: _CountingEnv(tracker), size=2, mode="ephemeral")
    await pool.warmup()

    async with pool.lease() as env1:
        async with pool.lease() as env2:
            # Both slots in use; total created == 2.
            assert tracker.created == 2
        # env2 returned; slot available.

    async with pool.lease():
        # Reuses an existing env, not creating a third.
        assert tracker.created == 2

    await pool.shutdown()


@pytest.mark.asyncio
async def test_spawn_pool_destroys_on_release() -> None:
    tracker = _Tracker()
    pool = EnvPool(factory=lambda: _CountingEnv(tracker), size=2, mode="spawn")
    async with pool.lease():
        assert tracker.created == 1
    # On release, the env is closed immediately.
    assert tracker.closed == 1

    # Next lease creates a fresh one.
    async with pool.lease():
        assert tracker.created == 2
    assert tracker.closed == 2

    await pool.shutdown()


@pytest.mark.asyncio
async def test_pool_blocks_when_capacity_reached() -> None:
    tracker = _Tracker()
    pool = EnvPool(factory=lambda: _CountingEnv(tracker), size=1, mode="ephemeral")
    await pool.warmup()

    acquired_second = asyncio.Event()

    async with pool.lease() as _env1:
        async def _second():
            async with pool.lease() as _env2:
                acquired_second.set()

        task = asyncio.create_task(_second())
        # Wait a tick; second lease should still be blocked.
        await asyncio.sleep(0.05)
        assert not acquired_second.is_set()

    await asyncio.wait_for(task, timeout=1.0)
    assert acquired_second.is_set()

    await pool.shutdown()


@pytest.mark.asyncio
async def test_pool_shutdown_rejects_lease() -> None:
    pool = EnvPool(factory=lambda: _CountingEnv(_Tracker()), size=1)
    await pool.shutdown()
    with pytest.raises(EnvError):
        async with pool.lease():
            pass


def test_pool_invalid_size_raises() -> None:
    with pytest.raises(EnvError):
        EnvPool(factory=lambda: _CountingEnv(_Tracker()), size=0)
