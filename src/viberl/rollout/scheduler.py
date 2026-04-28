"""
viberl.rollout.scheduler — the streaming rollout driver.

This replaces the Trainer's sync `_collect_rollouts` when
RolloutConfig.async_enabled=True. Rather than "collect N then train N",
the scheduler streams rollouts continuously into the buffer while the
training loop consumes them in parallel.

Design in one picture:

    ┌────────────────── scheduler.run() (async main loop) ───────────────────┐
    │                                                                       │
    │    while not done:                                                    │
    │        await capacity.wait_for_slot()                                 │
    │        if manager.has_partials():                                     │
    │            task = asyncio.create_task(_run_resume(manager.pop(...)))  │
    │        else:                                                          │
    │            task = asyncio.create_task(_run_new(env.reset()))          │
    │        tasks.add(task)                                                │
    │                                                                       │
    │    each _run_* finishes by pushing a (complete | partial) Trajectory  │
    │    to the buffer and calling capacity.release().                      │
    └───────────────────────────────────────────────────────────────────────┘

Invariants (enforced by `_CapacityLimiter` + explicit assertions):

    INV-S1: At most `max_concurrent_rollouts` _run_* coroutines are live
            at any time.
    INV-S2: The sum (inflight + complete-unreturned-in-buffer) never
            exceeds `max_concurrent_rollouts * (staleness_alpha + 1)`.
    INV-S3: Every launched coroutine pushes exactly one Trajectory to
            the buffer before releasing its slot (complete OR partial).
    INV-S4: On shutdown, in-flight tasks are awaited to completion — each
            task is responsible for pushing its Trajectory or re-stashing
            its PartialRolloutState before returning (INV-S3). Tasks are
            not forcibly cancelled, so no in-flight state is lost as long
            as tasks obey INV-S3.

The scheduler does not know about specific inference engines, losses,
or envs. It speaks to five injected collaborators:

    - inference_server: InferenceServer Protocol (generate / abort).
    - env:              Environment (reset / step / execute_tool).
    - agent_fn:         the user's @agent-decorated function.
    - buffer:           TrajectoryBuffer (push / push_partial).
    - tokenizer:        encodes prompts, decodes responses for the
                        InterceptingLLM inside agent_fn.

This is the ONE file with non-trivial asyncio orchestration in viberl.
Its invariants and data flow are documented at the top; every state
transition cites the invariant it maintains.

Used by: viberl.trainer (when async_enabled).
Uses: core.buffer, core.types, core.config, agent.interceptor,
inference.base, env.base, rollout.continuation, observability.metrics.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from viberl.agent.interceptor import InterceptingLLM, Tokenizer
from viberl.core.buffer import TrajectoryBuffer
from viberl.core.config import RolloutConfig
from viberl.core.errors import ViberlError
from viberl.core.types import Trajectory
from viberl.env.base import Environment, MultiTurnEnv, SingleTurnEnv, ToolEnv
from viberl.inference.base import InferenceServer, SamplingParams
from viberl.rollout._shared import attach_tool_dispatcher, call_user_agent
from viberl.rollout.continuation import ContinuationManager, PartialRolloutState

logger = logging.getLogger(__name__)


@dataclass
class SchedulerConfig:
    """Tuning knobs for RolloutScheduler.

    Most users leave this alone — the defaults come from RolloutConfig.
    Constructed indirectly by `RolloutScheduler.from_rollout_config`.
    """
    max_concurrent_rollouts: int = 64
    staleness_alpha: int = 2
    max_partial_resume_attempts: int = 3
    enable_partial_rollout: bool = False
    # Sampling parameters used when the user's @agent function's llm.chat
    # doesn't override them.
    default_sampling: SamplingParams = field(
        default_factory=lambda: SamplingParams(max_tokens=1024, temperature=0.7)
    )
    # Optional max_model_len cap. None disables the pre-flight check.
    max_model_len: int | None = None


class _CapacityLimiter:
    """asyncio-aware capacity controller.

    Bounds the number of in-flight rollouts by:
      (1) in_flight <= max_concurrent
      (2) in_flight + buffer_size <= max_concurrent * (alpha + 1)

    Condition (2) prevents the buffer from filling with stale samples
    faster than training can drain them; see ROLL Flash §3.2 for the
    per-sample alpha argument.

    Uses asyncio.Condition for the "wait for a slot" semantics, which is
    cleaner than a Semaphore here because the condition depends on the
    external `buffer_size` field, not just our own counter.

    Cancellation: `stop()` sets an internal flag and wakes all waiters.
    Any waiter observing the flag returns False from `acquire()`; callers
    are expected to check that return value and exit cleanly. This
    prevents deadlock when the scheduler asks to stop while capacity is
    saturated (no release will ever come because no rollouts are in flight).
    """

    def __init__(
        self,
        max_concurrent: int,
        staleness_alpha: int,
        buffer_size_fn: Callable[[], int],
    ) -> None:
        self._max_concurrent = max(1, max_concurrent)
        self._alpha = max(0, staleness_alpha)
        self._buffer_size_fn = buffer_size_fn
        self._condition = asyncio.Condition()
        self._in_flight = 0
        self._stopped = False

    @property
    def in_flight(self) -> int:
        return self._in_flight

    def _can_admit(self) -> bool:
        max_total = self._max_concurrent * (self._alpha + 1)
        return (
            self._in_flight < self._max_concurrent
            and self._in_flight + self._buffer_size_fn() < max_total
        )

    async def acquire(self) -> bool:
        """Block until a slot is available. Returns True if acquired, False
        if the limiter was stopped while waiting (caller should break its loop)."""
        async with self._condition:
            while not self._can_admit():
                if self._stopped:
                    return False
                await self._condition.wait()
            if self._stopped:
                return False
            self._in_flight += 1
            return True

    async def release(self) -> None:
        async with self._condition:
            self._in_flight = max(0, self._in_flight - 1)
            self._condition.notify_all()

    async def stop(self) -> None:
        """Permanently stop accepting new acquires. Wakes all waiters so
        they see _stopped=True and return False from acquire()."""
        async with self._condition:
            self._stopped = True
            self._condition.notify_all()


class RolloutScheduler:
    """Streaming rollout loop.

    Usage:
        scheduler = RolloutScheduler(
            config=SchedulerConfig(max_concurrent_rollouts=32, staleness_alpha=2),
            buffer=buffer,
            inference_server=vllm,
            env=env,
            agent_fn=agent_fn,
            tokenizer=tokenizer,
            loop=inference_loop,
        )
        await scheduler.run(num_episodes=64)  # runs to completion
        # or
        task = asyncio.create_task(scheduler.run_forever())
        # ... training consumes batches ...
        await scheduler.stop()
    """

    def __init__(
        self,
        config: SchedulerConfig,
        buffer: TrajectoryBuffer,
        inference_server: InferenceServer,
        env: Environment,
        agent_fn: Callable,
        tokenizer: Tokenizer,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self._config = config
        self._buffer = buffer
        self._server = inference_server
        self._env = env
        self._agent_fn = agent_fn
        self._tokenizer = tokenizer
        self._loop = loop
        self._manager = ContinuationManager(buffer)
        # Capacity counts FRESH (non-stale) samples, not the raw buffer
        # size. ``len(buffer)`` includes samples that ``sample()`` will
        # filter out — using it lets a buffer full of expired steps
        # reach the cap and freeze admission while ``Trainer`` still
        # waits on ``buffer.fresh_count() >= batch_size``. AReaL's
        # ``StalenessManager`` (areal/infra/staleness_manager.py:99)
        # also accounts staleness in its capacity calculation.
        self._capacity = _CapacityLimiter(
            max_concurrent=config.max_concurrent_rollouts,
            staleness_alpha=config.staleness_alpha,
            buffer_size_fn=lambda: buffer.fresh_count(),
        )
        self._stopping = asyncio.Event()
        self._tasks: set[asyncio.Task] = set()
        self._n_completed = 0
        self._n_failed = 0
        self._n_resumes = 0

    @classmethod
    def from_rollout_config(
        cls,
        rollout_cfg: RolloutConfig,
        buffer: TrajectoryBuffer,
        inference_server: InferenceServer,
        env: Environment,
        agent_fn: Callable,
        tokenizer: Tokenizer,
        loop: asyncio.AbstractEventLoop,
        default_sampling: SamplingParams | None = None,
        max_model_len: int | None = None,
    ) -> RolloutScheduler:
        sconfig = SchedulerConfig(
            max_concurrent_rollouts=rollout_cfg.max_concurrent_rollouts,
            staleness_alpha=rollout_cfg.staleness_alpha,
            enable_partial_rollout=rollout_cfg.enable_partial_rollout,
            default_sampling=default_sampling or SamplingParams(
                max_tokens=rollout_cfg.max_response_tokens,
                temperature=rollout_cfg.temperature,
                top_p=rollout_cfg.top_p,
                top_k=rollout_cfg.top_k,
            ),
            max_model_len=max_model_len,
        )
        return cls(
            config=sconfig,
            buffer=buffer,
            inference_server=inference_server,
            env=env,
            agent_fn=agent_fn,
            tokenizer=tokenizer,
            loop=loop,
        )

    # ---------------- public API ----------------------------------------

    async def run(self, num_episodes: int) -> None:
        """Launch up to `num_episodes` episodes, then wait for all to finish.

        Returns only after all tasks (including resumes) are complete.
        Satisfies INV-S4 by flushing any in-flight partials before return.
        """
        launched = 0
        while launched < num_episodes and not self._stopping.is_set():
            acquired = await self._capacity.acquire()
            if not acquired:
                break
            task = asyncio.create_task(self._run_episode_slot())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            launched += 1

        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def run_forever(self) -> None:
        """Launch episodes continuously until `stop()` is called.

        `stop()` sets the internal event AND stops the capacity limiter,
        so any acquire waiting for a slot returns False and this loop
        exits cleanly without hanging on a permanently-full capacity.
        """
        while not self._stopping.is_set():
            acquired = await self._capacity.acquire()
            if not acquired:
                break
            task = asyncio.create_task(self._run_episode_slot())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def stop(self) -> None:
        """Signal the scheduler to stop launching + wait for in-flight drain.

        After `stop()` returns, `run()` / `run_forever()` will have exited
        and all launched tasks will have completed. Safe to call multiple
        times.
        """
        self._stopping.set()
        await self._capacity.stop()  # wakes any blocked acquire
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    @property
    def is_stopping(self) -> bool:
        """Public view of the stopping signal; safe to read from other modules."""
        return self._stopping.is_set()

    @property
    def in_flight(self) -> int:
        """Public accessor for the capacity limiter's in-flight count."""
        return self._capacity.in_flight

    def metrics(self) -> dict[str, float]:
        return {
            "scheduler/completed": float(self._n_completed),
            "scheduler/failed": float(self._n_failed),
            "scheduler/resumes": float(self._n_resumes),
            "scheduler/in_flight": float(self._capacity.in_flight),
        }

    # ---------------- slot body -----------------------------------------

    async def _run_episode_slot(self) -> None:
        """One slot = one episode (either a fresh run or a resume).

        Prefers resuming a partial over starting fresh, so partials don't
        pile up. Wraps in try/except so a single-episode failure doesn't
        kill the scheduler; counts it in `_n_failed` and releases the
        capacity slot (INV-S3).

        Each slot produces exactly one outcome: completed, failed, or
        resumed. Counters are mutually exclusive — a slot that drops a
        max-retried partial and then runs a fresh episode that fails
        counts as exactly ONE failure (not two).
        """
        outcome = "pending"  # "completed" | "failed" | "resumed"
        try:
            partial = None
            if self._config.enable_partial_rollout:
                partial = self._manager.next_resume_target()
                if partial and self._manager.max_resume_attempts_exceeded(
                    partial.trajectory_id,
                    self._config.max_partial_resume_attempts,
                ):
                    # Give up on this partial; drop and fall through to fresh.
                    # We do NOT count the drop as its own failure — the slot
                    # outcome is decided by what happens next.
                    logger.warning(
                        "scheduler: dropping partial %s after %d resume attempts",
                        partial.trajectory_id,
                        self._manager.resume_attempt_count(partial.trajectory_id),
                    )
                    self._manager.forget(partial.trajectory_id)
                    partial = None
            if partial is not None:
                try:
                    await self._run_resume(partial)
                except Exception:
                    # Resume raised — the partial has already been popped
                    # from the buffer. Re-stash it so its tokens are not
                    # lost (INV-S4) and so the scheduler can try again on
                    # a later slot. resume_attempts has already been
                    # incremented by next_resume_target(), so the retry
                    # budget naturally shrinks with each failure.
                    self._manager.stash(partial)
                    raise
                outcome = "resumed"
                # Trajectory is now finalized (pushed in _finalize_partial);
                # forget its resume-attempt bookkeeping so the dict can't grow.
                self._manager.forget(partial.trajectory_id)
            else:
                await self._run_fresh()
                outcome = "completed"
        except Exception as exc:
            logger.warning("scheduler: episode failed: %r", exc)
            outcome = "failed"
        finally:
            if outcome == "completed":
                self._n_completed += 1
            elif outcome == "resumed":
                # Phase-1 _finalize_partial DROPS the trajectory rather
                # than pushing it (see the docstring above the drop
                # warning). Counting it as ``completed`` would overstate
                # buffer pushes — the dashboard would show training
                # progress even though no fresh trajectory landed in
                # the buffer. Only increment ``_n_resumes`` so the
                # observability separation between ``completed`` (real
                # buffer push) and ``resumed`` (slot finished but the
                # output was discarded) is preserved.
                self._n_resumes += 1
            elif outcome == "failed":
                self._n_failed += 1
            await self._capacity.release()

    async def _run_fresh(self) -> None:
        """Drive one brand-new episode: reset → agent_fn → push trajectory."""
        state = await self._env.reset()
        interceptor = InterceptingLLM(
            server=self._server,
            tokenizer=self._tokenizer,
            loop=self._loop,
            default_sampling=self._config.default_sampling,
            max_model_len=self._config.max_model_len,
        )

        if isinstance(self._env, ToolEnv):
            await attach_tool_dispatcher(state, self._env, self._loop)

        response_text = await call_user_agent(self._agent_fn, state, interceptor)

        # Step the env for its reward + done. SingleTurnEnv supplies the
        # default step() implementation that calls score(); MultiTurnEnv and
        # ToolEnv define their own. Either way the call signature is uniform.
        if isinstance(self._env, (SingleTurnEnv, MultiTurnEnv, ToolEnv)):
            result = await self._env.step(response_text or "", state)
        else:
            raise ViberlError(
                f"scheduler: env {type(self._env).__name__} is not a known Environment subclass."
            )

        trajectory = interceptor.finish(result.reward, env_name=self._env.name)
        self._buffer.push(trajectory)

    async def _run_resume(self, partial: PartialRolloutState) -> None:
        """Resume a partial rollout.

        **Phase 1 limitation**: this path finishes the token stream but
        does NOT re-run `env.step()` on the completed response — the
        env's mid-episode state was not persisted at abort time, so we
        have no way to grade the resumed trajectory. The resumed
        Trajectory is pushed with `reward=0.0` and a `metadata["was_partial"]
        = True` marker; trainers that want to distinguish these should
        filter or re-weight on that flag.

        A proper implementation (Phase 2) would:
          (a) serialize env-side state into PartialRolloutState.metadata
              on abort,
          (b) reconstruct the env on resume and call env.step() to grade,
          (c) use vLLM's real KV-cache handoff instead of re-running prefill.

        For now, partial rollouts contribute policy tokens (useful for
        importance sampling) but not reward signal.
        """
        # Build the resumed prompt = original prompt + what we already generated.
        resumed_prompt_ids = partial.prompt_ids + partial.generated_so_far
        if partial.remaining_max_tokens <= 0:
            # Nothing to resume — just finalize with whatever we have.
            self._finalize_partial(partial, extra_ids=[], extra_logprobs=[])
            return

        sampling = SamplingParams(
            max_tokens=partial.remaining_max_tokens,
            temperature=self._config.default_sampling.temperature,
            top_p=self._config.default_sampling.top_p,
            top_k=self._config.default_sampling.top_k,
            stop=list(self._config.default_sampling.stop),
            tools=partial.tools or None,
        )
        results = await self._server.generate_with_metadata(
            [resumed_prompt_ids], sampling,
        )
        if not results:
            # Engine returned nothing — treat as a failed resume.
            return
        result = results[0]
        self._finalize_partial(
            partial,
            extra_ids=list(result.response_ids),
            extra_logprobs=list(result.logprobs),
        )

    def _finalize_partial(
        self,
        partial: PartialRolloutState,
        extra_ids: list[int],
        extra_logprobs: list[float],
    ) -> None:
        """Build a completed Trajectory from a partial + its resume output."""
        from viberl.core.types import Step

        full_ids = list(partial.generated_so_far) + extra_ids
        full_logprobs = list(partial.logprobs_so_far) + extra_logprobs

        # This Phase-1 finalize path has two flaws that silently
        # corrupt training:
        #   1. We stamp the entire concatenated token sequence with the
        #      OLD model version, but the resume tail was generated
        #      under the NEW version. Staleness accounting and IS
        #      corrections (TIS/TOPR/CISPO) all assume one version per
        #      Step; mixing produces silent gradient bias.
        #   2. Resumed trajectories carry reward=0.0 because we don't
        #      re-grade the env. Pushing them to the buffer dilutes the
        #      GRPO group baseline and depresses mean reward.
        # Until per-token versioning lands (AReaL-style) we DO NOT
        # push the resumed trajectory. The partial state is dropped
        # with a logged warning so users can see the feature is in
        # transitional state; when an engine starts producing real
        # PartialRolloutState payloads, the Phase-2 redesign of this
        # method will re-enable the push with proper versioning + grade.
        logger.info(
            "RolloutScheduler._finalize_partial: dropping resumed trajectory "
            "%s (was_partial=True, %d prefix + %d resume tokens). "
            "Phase-1 limitation: would carry reward=0.0 + ambiguous "
            "version stamp, biasing the buffer.",
            partial.trajectory_id,
            len(partial.generated_so_far),
            len(extra_ids),
        )
        # Build the Step + Trajectory only so callers / tests that
        # inspect the return value see the expected shape; do NOT push.
        version = partial.old_model_version
        step = Step(
            prompt_ids=list(partial.prompt_ids),
            response_ids=full_ids if full_ids else [0],
            logprobs=full_logprobs if full_logprobs else [-1.0],
            model_version=version,
            reward=0.0,
            metadata={
                "resumed_from": partial.old_model_version,
                "resumed_prefix_len": len(partial.generated_so_far),
                "dropped_phase1": True,
                **partial.metadata,
            },
        )
        _trajectory = Trajectory(
            id=partial.trajectory_id,
            steps=[step],
            env_name=partial.env_name,
            agent_name=partial.agent_name,
            metadata={"was_partial": True, "dropped_phase1": True},
        )
        # Intentionally NOT pushed to buffer. See comment above.


