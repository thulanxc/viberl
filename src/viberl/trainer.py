"""
viberl.trainer — the top-level Trainer that wires everything together.

Responsibilities:

1. Construct the chosen inference server (Mock or vLLM) based on config.
2. Construct the chosen training backend (Mock or FSDP2).
3. Construct the TrajectoryBuffer.
4. Construct the JsonlLogger.
5. Drive the main training loop:
    for step in range(num_steps):
        trajectories = collect_rollouts(agent_fn, env, n)
        buffer.push(...)
        batch = buffer.sample(batch_size)
        loss_output = backend.forward_backward(batch)
        backend.step_optimizer()
        weights = backend.get_current_weights()
        inference_server.swap_weights(weights)
        buffer.set_current_version(backend.current_version)
        logger.log(step, {**loss_output.metrics, **buffer.metrics().as_dict()})

The Trainer holds one asyncio event loop that the inference server runs on.
User @agent functions run in worker threads via `asyncio.to_thread`, and
their `llm.chat` calls dispatch back to the event loop via
`asyncio.run_coroutine_threadsafe`.

This design lets user code stay synchronous (nice DX) while the inference
server stays async (good for concurrent rollouts and pipelining).

Used by: cli.py, examples/*/run.py.
Uses: everything in viberl.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

from viberl.agent.interceptor import HFTokenizer, InterceptingLLM, SimpleMockTokenizer, Tokenizer
from viberl.agent.sdk import AgentFn, get_agent_meta
from viberl.core.buffer import TrajectoryBuffer
from viberl.core.config import ViberlConfig
from viberl.core.errors import (
    ViberlError,
    ConfigError,
    InferenceServerError,
    TrainerShutdownTimeout,
)
from viberl.core.types import Trajectory
from viberl.env.base import Environment, MultiTurnEnv, SingleTurnEnv, ToolEnv
from viberl.inference.base import InferenceServer, SamplingParams
from viberl.inference.mock_server import MockInferenceServer
from viberl.observability.logger import JsonlLogger
from viberl.rollout._shared import attach_tool_dispatcher, call_user_agent
from viberl.training.backend import TrainingBackend
from viberl.training.mock_backend import MockTrainingBackend

logger = logging.getLogger(__name__)


class Trainer:
    """The top-level orchestrator.

    Args:
        config: ViberlConfig with all subsystems specified.
        inference_server: optional pre-built server. If None, one is
            constructed from config. Useful in tests to pass a mock.
        training_backend: optional pre-built backend. Same rationale.

    Example (mock path — works on any laptop, no GPU):
        from viberl import Trainer, ViberlConfig
        from viberl.core.config import ModelConfig, TrainingConfig, InferenceConfig, EnvConfig
        cfg = ViberlConfig(
            model=ModelConfig(name="mock"),
            training=TrainingConfig(backend="mock", num_steps=3),
            inference=InferenceConfig(engine="mock", weight_sync="mock"),
            env=EnvConfig(name="gsm8k"),
        )
        trainer = Trainer(cfg)
        @agent(model="mock")
        def solver(state, llm):
            return llm.chat(state.observation).content
        trainer.fit(solver, env=GSM8KEnv(use_fixture=True))
    """

    def __init__(
        self,
        config: ViberlConfig,
        inference_server: InferenceServer | None = None,
        training_backend: TrainingBackend | None = None,
    ) -> None:
        self._config = config
        self._inference_server = inference_server or _make_inference_server(config)
        self._training_backend = training_backend or _make_training_backend(config)
        self._buffer = TrajectoryBuffer(config.rollout)
        self._logger = JsonlLogger(config.observability)
        self._tokenizer: Tokenizer | None = None

        # The event loop the inference server runs on. Created in fit().
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None

        # KL controller wired through the trainer. ``fixed`` returns
        # the constant kl_coef forever; ``adaptive`` updates after each
        # step using the observed kl from loss metrics. The backend
        # consumes the controller's current_value via ``set_kl_coef``.
        from viberl.training.kl_controller import make_kl_controller
        self._kl_controller = make_kl_controller(
            kl_ctl_type=config.loss.kl_ctl_type,
            kl_coef=config.loss.kl_coef,
            kl_target=config.loss.kl_target,
            kl_horizon=config.loss.kl_horizon,
        )

        # Running reward normalizer. Lazy — only allocated when
        # ``training.reward_running_norm=True``; otherwise it's None and
        # the rollout reward path is unchanged.
        self._reward_normalizer = None
        if config.training.reward_running_norm:
            from viberl.training.normalization import RunningNormalizer
            self._reward_normalizer = RunningNormalizer()

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    async def save_checkpoint(self, path: str) -> None:
        """Persist backend state + the ViberlConfig that produced it.

        Writes ``<path>`` (the torch.save dict) AND
        ``<path>.config.yaml`` (the full ViberlConfig). The yaml lives
        next to the checkpoint so a future ``Trainer(ViberlConfig
        .from_yaml(...))`` followed by ``backend.load_checkpoint(...)``
        can recover the exact configuration.

        Order: yaml is written FIRST (atomic via tmp+rename), then the
        torch.save checkpoint. A SIGINT between the two leaves either
        the previous .pt with the new .config.yaml (resumable — config
        and state agree on the previous step) or no .pt at all
        (resumable from prior checkpoint). The opposite order would
        produce a fresh .pt with the previous yaml — silently mismatched
        config and state.

        Idempotent: overwrites any prior file at the same path.
        """
        try:
            cfg_path = f"{path}.config.yaml"
            tmp_cfg_path = f"{cfg_path}.tmp"
            self._config.to_yaml(tmp_cfg_path)
            import os
            os.replace(tmp_cfg_path, cfg_path)
            logger.info("Trainer.save_checkpoint: wrote %s", cfg_path)
        except Exception as exc:  # noqa: BLE001 — config dump is best-effort
            logger.warning(
                "Trainer.save_checkpoint: failed to write config snapshot "
                "alongside checkpoint at %s: %r",
                path, exc,
            )
        await self._training_backend.save_checkpoint(path)

    def fit(
        self,
        agent_fn: AgentFn,
        env: Environment,
        num_steps: int | None = None,
    ) -> None:
        """Run the training loop.

        Blocking. Starts and stops the internal event loop, logger, and any
        cleanup of the inference server / backend. Safe to call once per
        Trainer instance.
        """
        meta = get_agent_meta(agent_fn)
        steps = num_steps if num_steps is not None else self._config.training.num_steps

        self._tokenizer = _make_tokenizer(meta.model, self._config.inference.engine)
        self._loop, self._loop_thread = _start_background_loop()
        # Pass the full ViberlConfig to the logger so every parameter
        # shows up in the W&B UI. Secret-looking fields (api keys,
        # tokens) are redacted before send by the logger itself.
        self._logger.start(run_config=self._config.model_dump())

        # Initialize buffer version. Must match backend's current_version at t=0.
        self._buffer.set_current_version(self._training_backend.current_version)

        try:
            asyncio.run(self._fit_async(agent_fn, env, steps))
        finally:
            self._logger.close()
            # Shutdown async resources via the background loop. These are
            # best-effort — a hung shutdown shouldn't crash the user's
            # process at the very end. _run_coro logs the timeout; we
            # don't need to re-raise here because we're already tearing
            # down. If you want strict shutdown semantics, drive the
            # coroutines directly with asyncio.wait_for and assert on
            # TrainerShutdownTimeout (see tests/test_trainer_shutdown.py).
            self._run_coro(self._inference_server.shutdown(), raise_on_timeout=False)
            self._run_coro(self._training_backend.shutdown(), raise_on_timeout=False)
            self._run_coro(env.close(), raise_on_timeout=False)
            _stop_background_loop(self._loop, self._loop_thread)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _fit_async(self, agent_fn: AgentFn, env: Environment, num_steps: int) -> None:
        rollout_cfg = self._config.rollout
        # Two execution paths: sync (default) and async streaming (opt-in).
        # Sync is the simpler code path; async uses RolloutScheduler for
        # up to 2-3× throughput on agentic workloads. See
        # the internal design notes for the rationale.
        if rollout_cfg.async_enabled:
            await self._fit_async_streaming(agent_fn, env, num_steps)
        else:
            await self._fit_sync(agent_fn, env, num_steps)

    async def _fit_sync(self, agent_fn: AgentFn, env: Environment, num_steps: int) -> None:
        """Sequential step loop: collect all rollouts → train → sync. Phase 0.5 default."""
        import time
        rollout_cfg = self._config.rollout
        for step in range(num_steps):
            n_attempted = rollout_cfg.num_rollouts_per_step
            timing: dict[str, float] = {}
            t0 = time.perf_counter()
            trajectories = await self._collect_rollouts(
                agent_fn, env, n=n_attempted,
            )
            timing["timing_s/rollout"] = time.perf_counter() - t0

            # Running reward normalization. Apply BEFORE buffer push
            # so the buffer stores standardized rewards. We update the
            # normalizer using raw rewards, then rebuild the trajectory
            # with the standardized last-step reward (Trajectory is
            # frozen, so model_copy + Step.model_copy are required).
            if self._reward_normalizer is not None and trajectories:
                raw_rewards = [t.total_reward for t in trajectories]
                self._reward_normalizer.update(raw_rewards)
                normed = self._reward_normalizer.normalize(raw_rewards)
                rebuilt: list = []
                for t, r in zip(trajectories, normed, strict=True):
                    if not t.steps:
                        rebuilt.append(t)
                        continue
                    last = t.steps[-1]
                    last_normed = last.model_copy(update={"reward": float(r)})
                    rebuilt.append(t.model_copy(
                        update={"steps": [*t.steps[:-1], last_normed]}
                    ))
                trajectories = rebuilt
            # ``trajectories`` has already lost any rollouts that
            # raised inside ``_collect_rollouts`` (we filter exceptions).
            # Counting ``len(trajectories)`` would under-report the true
            # number of attempts, masking failure rates. Track the
            # originally requested ``n`` so the metric matches the Ray
            # path's accounting.
            n_failed = max(0, n_attempted - len(trajectories))

            accepted = 0
            for t in trajectories:
                if self._buffer.push(t):
                    accepted += 1

            batch_size = (
                self._config.training.micro_batch_size
                * self._config.training.gradient_accumulation_steps
            )
            batch = self._buffer.sample(batch_size)

            if batch.size == 0:
                logger.warning(
                    "Trainer step %d: buffer produced an empty batch. "
                    "Either no rollouts succeeded this round or the whole "
                    "buffer is stale.", step,
                )
                continue

            group_ids = [_hash_prompt(p) for p in batch.prompt_ids]
            batch_with_groups = batch.model_copy(update={"group_ids": group_ids})

            # PPO mini-epochs. ppo_epochs=1 (default) is the original
            # single-pass behavior. >1 freezes old_logprobs once at
            # epoch 0 and runs the optimizer K times against the same
            # rollout batch — the canonical PPO recipe. Combined with
            # ``recompute_old_logprobs`` we get a proper π_old anchor
            # (computed under the post-rollout / pre-optimizer policy)
            # that stays fixed across the K passes.
            if self._config.training.recompute_old_logprobs:
                batch_with_groups = await self._training_backend.compute_log_probs(
                    batch_with_groups
                )
            elif self._config.training.recompute_for_metrics_only:
                # Run the recompute forward pass but stash the result in
                # ``infer_logprobs`` (or its mirror) without overwriting
                # ``old_logprobs``. The loss still anchors against the
                # bf16 inference stamp; the drift metrics now have a
                # fp32 reference to compare against.
                with_recompute = await self._training_backend.compute_log_probs(
                    batch_with_groups
                )
                # Swap roles: the recomputed values become the metric
                # reference (infer_logprobs slot), original old stays.
                batch_with_groups = batch_with_groups.model_copy(update={
                    "infer_logprobs": with_recompute.old_logprobs,
                })

            # Feed the current adaptive-KL coef to the backend
            # before the optimizer pass; update the controller after.
            if hasattr(self._training_backend, "set_kl_coef"):
                self._training_backend.set_kl_coef(self._kl_controller.current_value)

            ppo_epochs = max(1, self._config.training.ppo_epochs)
            t1 = time.perf_counter()
            # Average ``mean_kl`` across PPO epochs (see _fit_async_streaming
            # for the bias rationale).
            kl_samples: list[float] = []
            for _epoch in range(ppo_epochs):
                loss_out = await self._training_backend.forward_backward(batch_with_groups)
                effective_lr = await self._training_backend.step_optimizer()
                epoch_kl = loss_out.metrics.get("mean_kl")
                if epoch_kl is not None:
                    kl_samples.append(float(epoch_kl))
            timing["timing_s/forward_backward"] = time.perf_counter() - t1

            # Read mean_kl out of loss metrics. Earlier the
            # code looked up `kl` / `approx_kl` keys which `unified_pg_loss`
            # never writes, so the controller always saw 0 and drove
            # kl_coef monotonically toward 0. The canonical key emitted by
            # the loss is `mean_kl` (`losses.py:830`).
            obs_kl = (
                sum(kl_samples) / len(kl_samples) if kl_samples else 0.0
            )
            # n_steps = number of OPTIMIZER UPDATES this observed KL spans.
            # Each PPO epoch performs one optimizer step (its
            # forward_backward call accumulates over gradient_accumulation
            # _steps microbatches before that single step). Multiplying
            # by gradient_accumulation_steps double-counts microbatches
            # as if each were its own optimizer step, which makes the
            # adaptive controller advance grad_accum times faster than
            # paper recipes intend.
            kl_n_steps = max(1, self._config.training.ppo_epochs)
            self._kl_controller.update(observed_kl=obs_kl, n_steps=kl_n_steps)

            t2 = time.perf_counter()
            weights = await self._training_backend.get_current_weights()
            # Set buffer current_version BEFORE swap_weights. Order matters:
            # the inference server stamps tokens with its ``current_version``
            # captured at generate-entry. While ``swap_weights`` is running,
            # rollouts that arrive at the server BEFORE the swap actually
            # finishes still see the OLD version — fine. Rollouts that
            # arrive AFTER swap completes see the NEW version. By
            # registering the new version with the buffer FIRST, both
            # cases produce non-negative staleness: old-version rollouts
            # = staleness 1, new-version rollouts = staleness 0. The
            # previous order (swap → set_current_version) created a brief
            # window where a freshly-swapped server stamped tokens with
            # the new version while the buffer still treated the old
            # version as "current" → those Steps registered staleness -1
            # and the version-index ordering became permanently off-by-one.
            self._buffer.set_current_version(self._training_backend.current_version)
            await self._inference_server.swap_weights(weights)
            timing["timing_s/weight_sync"] = time.perf_counter() - t2

            buffer_metrics = self._buffer.metrics().as_dict()
            log_dict: dict[str, float] = {
                **loss_out.metrics,
                **buffer_metrics,
                **timing,
                "train/effective_lr": effective_lr,
                "train/rollouts_accepted": float(accepted),
                "train/rollouts_attempted": float(n_attempted),
                "train/rollouts_failed": float(n_failed),
            }

            # Periodic eval. eval_freq=0 disables.
            eval_freq = self._config.training.eval_freq
            if eval_freq > 0 and step > 0 and step % eval_freq == 0:
                eval_metrics = await self._validate(agent_fn, env)
                log_dict.update(eval_metrics)

            self._logger.log(step, log_dict)

    async def _validate(
        self,
        agent_fn: AgentFn,
        env: Environment,
    ) -> dict[str, float]:
        """Run greedy validation rollouts and return summary metrics.

        Reuses ``_collect_rollouts`` with temperature=0 sampling
        (greedy) by temporarily swapping the rollout config's temperature.
        Cheap because the same inference server, env, and agent_fn flow.
        Emits ``eval/mean_reward`` and ``eval/pass_at_1`` (the fraction
        of rollouts whose total reward >= 1.0 — a coarse pass@1 proxy
        for binary-reward envs; on continuous-reward envs it equals
        the fraction at saturation, which is still informative).
        """
        n_eval = self._config.training.num_eval_rollouts
        # We pass through the same agent loop. Greedy is signalled via a
        # temperature override on the InterceptingLLM's default sampling;
        # reaching into _collect_rollouts → InterceptingLLM construction
        # to do this would require a separate code path. Instead we
        # temporarily mutate the InterceptingLLM's default_sampling at
        # build time by overriding the rollout config — which is frozen,
        # so we use model_copy(update=...). This is opt-in via eval_freq;
        # not on the hot training path.
        prev_rollout = self._config.rollout
        self._config = self._config.model_copy(
            update={
                "rollout": prev_rollout.model_copy(update={"temperature": 0.0}),
            }
        )
        try:
            trajectories = await self._collect_rollouts(agent_fn, env, n=n_eval)
        finally:
            self._config = self._config.model_copy(update={"rollout": prev_rollout})

        if not trajectories:
            return {"eval/mean_reward": 0.0, "eval/pass_at_1": 0.0, "eval/n": 0.0}
        rewards = [t.total_reward for t in trajectories]
        mean_r = sum(rewards) / len(rewards)
        pass_at_1 = sum(1 for r in rewards if r >= 1.0) / len(rewards)
        return {
            "eval/mean_reward": float(mean_r),
            "eval/pass_at_1": float(pass_at_1),
            "eval/n": float(len(rewards)),
        }

    async def _fit_async_streaming(
        self,
        agent_fn: AgentFn,
        env: Environment,
        num_steps: int,
    ) -> None:
        """Streaming path: rollouts and training run concurrently.

        Creates a RolloutScheduler running on a background task that keeps
        the buffer populated. The main training loop here samples from the
        buffer every time it has enough fresh samples for a microbatch, and
        triggers a weight swap after each optimizer step.

        INV-T1: on step k, sample() returns only steps stamped with versions
                within [current - staleness_alpha, current].
        INV-T2: scheduler always stops before Trainer exits — no leaked
                rollouts.
        """
        from viberl.rollout.scheduler import RolloutScheduler

        scheduler = RolloutScheduler.from_rollout_config(
            rollout_cfg=self._config.rollout,
            buffer=self._buffer,
            inference_server=self._inference_server,
            env=env,
            agent_fn=agent_fn,
            tokenizer=self._tokenizer,  # type: ignore[arg-type]
            loop=self._loop,  # type: ignore[arg-type]
            default_sampling=SamplingParams(
                max_tokens=self._config.rollout.max_response_tokens,
                temperature=self._config.rollout.temperature,
                top_p=self._config.rollout.top_p,
                top_k=self._config.rollout.top_k,
            ),
            max_model_len=self._config.inference.max_model_len,
        )
        sched_task = asyncio.create_task(scheduler.run_forever())

        try:
            batch_size = (
                self._config.training.micro_batch_size
                * self._config.training.gradient_accumulation_steps
            )
            for step in range(num_steps):
                # Wait until the buffer has at least `batch_size` fresh samples,
                # or until the scheduler signals stop (e.g. due to an error).
                # Poll granularity is small (20 ms) so the first few steps don't
                # lag noticeably; the alternative (buffer emitting a Condition
                # on size change) would add complexity we don't need yet.
                poll_interval = 0.02
                # ``fresh_count`` (NOT ``len``) — sample() filters out
                # stale steps, so polling len() can spin forever when
                # the buffer has steps but they've all expired.
                while self._buffer.fresh_count() < batch_size:
                    if scheduler.is_stopping:
                        break
                    await asyncio.sleep(poll_interval)

                if scheduler.is_stopping and self._buffer.fresh_count() < batch_size:
                    logger.warning(
                        "Trainer async step %d: scheduler stopped before "
                        "buffer reached batch_size=%d (fresh=%d, total=%d). "
                        "Exiting early.",
                        step, batch_size, self._buffer.fresh_count(), len(self._buffer),
                    )
                    break

                batch = self._buffer.sample(batch_size)
                if batch.size == 0:
                    logger.warning("Trainer async step %d: empty sample; skipping.", step)
                    continue

                group_ids = [_hash_prompt(p) for p in batch.prompt_ids]
                batch_with_groups = batch.model_copy(update={"group_ids": group_ids})

                if self._config.training.recompute_old_logprobs:
                    batch_with_groups = await self._training_backend.compute_log_probs(
                        batch_with_groups
                    )

                if hasattr(self._training_backend, "set_kl_coef"):
                    self._training_backend.set_kl_coef(self._kl_controller.current_value)

                ppo_epochs = max(1, self._config.training.ppo_epochs)
                # Average ``mean_kl`` across PPO epochs rather than
                # reading only the LAST epoch's value. The last epoch
                # is the highest-drift snapshot (policy has moved most
                # away from old_logprobs); using it alone biases the
                # adaptive controller upward and produces a higher coef
                # than the recipe intends.
                kl_samples: list[float] = []
                for _epoch in range(ppo_epochs):
                    loss_out = await self._training_backend.forward_backward(batch_with_groups)
                    effective_lr = await self._training_backend.step_optimizer()
                    epoch_kl = loss_out.metrics.get("mean_kl")
                    if epoch_kl is not None:
                        kl_samples.append(float(epoch_kl))

                obs_kl = (
                    sum(kl_samples) / len(kl_samples) if kl_samples else 0.0
                )
                # See _fit_sync for the n_steps=ppo_epochs rationale —
                # gradient_accumulation_steps counts microbatches per
                # optimizer step, NOT additional optimizer steps.
                kl_n_steps = max(1, self._config.training.ppo_epochs)
                self._kl_controller.update(observed_kl=obs_kl, n_steps=kl_n_steps)

                weights = await self._training_backend.get_current_weights()
                # set_current_version BEFORE swap_weights — see _fit_sync
                # for the rationale (eliminates the off-by-one where
                # post-swap rollouts register staleness -1).
                self._buffer.set_current_version(self._training_backend.current_version)
                await self._inference_server.swap_weights(weights)

                buffer_metrics = self._buffer.metrics().as_dict()
                self._logger.log(
                    step,
                    {
                        **loss_out.metrics,
                        **buffer_metrics,
                        **scheduler.metrics(),
                        "train/effective_lr": effective_lr,
                    },
                )
        finally:
            # Stop the scheduler, then await its task to propagate any error.
            # We log (not swallow) exceptions so a silent scheduler crash is
            # visible in the JSONL log the user is watching.
            await scheduler.stop()
            try:
                await sched_task
            except Exception as exc:
                logger.error("RolloutScheduler task raised during shutdown: %r", exc)

    async def _collect_rollouts(
        self,
        agent_fn: AgentFn,
        env: Environment,
        n: int,
    ) -> list[Trajectory]:
        """Run n episodes concurrently via asyncio.gather.

        Each episode gets its own InterceptingLLM and (if ToolEnv) its own
        tool-dispatch closure, so they don't interfere.

        The environment instance is shared across all concurrent episodes,
        so env implementations must not rely on mutable instance state
        across the lifecycle of a single episode. viberl's built-in envs
        (GSM8KEnv, BFCLEnv) already store per-episode state in
        `PromptState.metadata`. Custom envs should follow the same pattern;
        see docs/adding-env.md.

        Failed episodes (exceptions) are logged and skipped rather than
        crashing the whole training step — a single bad rollout should not
        kill a run that is otherwise healthy. `train/rollouts_accepted`
        vs `train/rollouts_attempted` in the metrics JSONL shows the
        success rate over time.
        """
        tasks = [
            self._run_one_episode(agent_fn, env, episode_idx=i)
            for i in range(n)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        trajectories: list[Trajectory] = []
        failures: list[BaseException] = []
        for r in results:
            if isinstance(r, Trajectory):
                trajectories.append(r)
            elif isinstance(r, BaseException):
                failures.append(r)
        if failures:
            logger.warning(
                "Trainer: %d of %d rollouts failed this step. First 3 exceptions: %s",
                len(failures), n,
                [repr(f) for f in failures[:3]],
            )
        return trajectories

    async def _run_one_episode(
        self,
        agent_fn: AgentFn,
        env: Environment,
        episode_idx: int,
    ) -> Trajectory | None:
        """Drive one episode end-to-end.

        - Calls `env.reset` for an initial state.
        - Dispatches to either the single-turn path (one agent call, one
          env.score) or the multi-turn path (loop until env says done).
        - Returns the Trajectory recorded by the InterceptingLLM.
        """
        state = await env.reset()
        interceptor = InterceptingLLM(
            server=self._inference_server,
            tokenizer=self._tokenizer,  # type: ignore[arg-type]
            loop=self._loop,  # type: ignore[arg-type]
            default_sampling=SamplingParams(
                max_tokens=self._config.rollout.max_response_tokens,
                temperature=self._config.rollout.temperature,
                top_p=self._config.rollout.top_p,
                top_k=self._config.rollout.top_k,
            ),
            max_model_len=self._config.inference.max_model_len,
        )

        if isinstance(env, SingleTurnEnv):
            # One call to the user function. Whatever it returns is scored.
            response_text = await call_user_agent(agent_fn, state, interceptor)
            result = await env.step(response_text or "", state)
            return interceptor.finish(result.reward, env_name=env.name)

        if isinstance(env, ToolEnv):
            return await self._run_tool_env_episode(agent_fn, env, state, interceptor)

        if isinstance(env, MultiTurnEnv):
            # Generic multi-turn without explicit tools: user function drives
            # the loop and returns the final string; env.step grades it.
            response_text = await call_user_agent(agent_fn, state, interceptor)
            result = await env.step(response_text or "", state)
            return interceptor.finish(result.reward, env_name=env.name)

        raise ConfigError(
            f"Trainer._run_one_episode: env {type(env).__name__} is not a "
            f"SingleTurnEnv, MultiTurnEnv, or ToolEnv. Subclass one of those "
            f"(see viberl.env.base)."
        )

    async def _run_tool_env_episode(
        self,
        agent_fn: AgentFn,
        env: ToolEnv,
        state: Any,
        interceptor: InterceptingLLM,
    ) -> Trajectory:
        """Tool env episode: the user function internally loops over turns
        calling `llm.chat(..., tools=...)`. For each reply that contains
        tool_calls, viberl executes them via env.execute_tool and the user
        function is expected to append the results and call chat again.

        For tool envs, the user function returns a final string when it has
        nothing more to do. We then call env.step with that string.

        Crucially, `state.execute_tool` is attached before calling the user
        fn — this lets the user write `state.execute_tool(tc)` directly
        instead of having to thread the env around.
        """
        # Attach the shared sync+async tool dispatcher so agent_fn can call
        # tools uniformly regardless of whether it's sync or coroutine.
        # Same helper is used by the async scheduler path; keeping one
        # definition prevents drift.
        await attach_tool_dispatcher(state, env, self._loop)

        response_text = await call_user_agent(agent_fn, state, interceptor)
        result = await env.step(response_text or "", state)
        return interceptor.finish(result.reward, env_name=env.name)

    def _run_coro(self, coro, timeout: float = 60.0, *, raise_on_timeout: bool = True) -> Any:
        """Run a coroutine on the background loop from the main thread.

        `timeout` caps how long we block on the result — this matters at
        shutdown, where a hung inference-server shutdown should not hang
        fit() indefinitely. On timeout we cancel the underlying task
        (threadsafe via _chain_future) and log; the background loop is
        then force-stopped by the caller.

        ``raise_on_timeout`` (default True) controls behavior when the
        coroutine exceeds the deadline:
            - True  → raise ``TrainerShutdownTimeout`` so the caller
              cannot mistake a hang for a clean None return.
            - False → log a warning and return None. Use this only in
              best-effort shutdown paths where we cannot do anything
              useful with the exception (e.g. finally blocks that have
              already torn down logging).

        The previous behavior — silently returning None on timeout —
        masked hung shutdowns from the caller and from tests. Tests can
        now assert ``with pytest.raises(TrainerShutdownTimeout): ...``.
        """
        if self._loop is None or not self._loop.is_running():
            return None
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return fut.result(timeout=timeout)
        except TimeoutError as exc:
            fut.cancel()
            logger.warning(
                "trainer: _run_coro exceeded %.0fs timeout — the coroutine "
                "will be cancelled and its result discarded. This usually "
                "indicates a hung shutdown in the inference or training "
                "backend.",
                timeout,
            )
            if raise_on_timeout:
                raise TrainerShutdownTimeout(
                    f"Trainer._run_coro: coroutine did not return within "
                    f"{timeout:.1f}s. The underlying task was cancelled. "
                    f"Common causes: vLLM engine hang on shutdown, FSDP2 "
                    f"all-gather deadlock during state_dict, or a custom "
                    f"Environment.close() that blocks. Pass "
                    f"raise_on_timeout=False if you want best-effort "
                    f"shutdown instead of raising."
                ) from exc
            return None


# ---------------------------------------------------------------------------
# Factory functions (explicit, not registries)
# ---------------------------------------------------------------------------

def _make_inference_server(config: ViberlConfig) -> InferenceServer:
    engine = config.inference.engine
    if engine == "mock":
        server: InferenceServer = MockInferenceServer(seed=config.training.seed)
    elif engine == "vllm":
        # Lazy import — vllm is an optional dependency.
        from viberl.inference.vllm_server import VLLMServer
        server = VLLMServer(
            model_name=config.model.name,
            config=config.inference,
            model_dtype=config.model.dtype,
        )
    elif engine == "sglang":
        from viberl.inference.sglang_server import SGLangServer
        server = SGLangServer(
            model_name=config.model.name,
            config=config.inference,
            model_dtype=config.model.dtype,
        )
    else:
        raise ConfigError(
            f"Unknown inference engine {engine!r}. Supported: 'mock', 'vllm', "
            f"'sglang'. See viberl.core.config.InferenceEngineName."
        )
    _check_inference_server_protocol(server)
    return server


def _check_inference_server_protocol(server: InferenceServer) -> None:
    """Defensive check that the server actually implements the Protocol.

    ``@runtime_checkable`` only checks attribute *presence*, not types or
    callable-vs-attribute distinctions. A server that exposes
    ``current_version`` as a method instead of a property would still pass
    ``isinstance``, then crash later with a confusing
    ``TypeError: bound method has no attribute ...`` deep in the buffer.

    This check fails fast at construction with a teaching error.
    """
    cv = getattr(server, "current_version", None)
    if cv is None:
        raise InferenceServerError(
            f"{type(server).__name__} is missing the ``current_version`` "
            f"attribute. The InferenceServer Protocol requires a string-valued "
            f"``current_version`` (typically a property); see "
            f"viberl/inference/base.py:200 for the contract."
        )
    if not isinstance(cv, str):
        raise InferenceServerError(
            f"{type(server).__name__}.current_version returned "
            f"{type(cv).__name__} (value={cv!r}); InferenceServer Protocol "
            f"requires a str. If you implemented it as a method, change it "
            f"to a @property."
        )
    # Methods we MUST be able to call. We don't inspect signatures here —
    # that would over-fit to specific async/sync patterns; we only verify
    # they exist as attributes. Call-time errors will pinpoint mismatches.
    required = (
        "generate_with_metadata",
        "swap_weights",
        "load_lora_adapter",
        "abort_request",
        "resume_from_prefix",
        "shutdown",
    )
    missing = [m for m in required if not hasattr(server, m)]
    if missing:
        raise InferenceServerError(
            f"{type(server).__name__} is missing required InferenceServer "
            f"Protocol methods: {missing}. Implement these or subclass an "
            f"existing server (MockInferenceServer is the simplest base)."
        )


def _make_training_backend(config: ViberlConfig) -> TrainingBackend:
    backend = config.training.backend
    if backend == "mock":
        return MockTrainingBackend(config.training)
    if backend == "fsdp2":
        from viberl.training.fsdp2 import FSDP2Backend
        return FSDP2Backend(
            model_config=config.model,
            training_config=config.training,
            loss_config=config.loss,
            inference_config=config.inference,
        )
    if backend == "megatron":
        from viberl.training.megatron import MegatronBackend
        return MegatronBackend(
            model_config=config.model,
            training_config=config.training,
            loss_config=config.loss,
            inference_config=config.inference,
        )
    raise ConfigError(
        f"Unknown training backend {backend!r}. Supported: 'mock', 'fsdp2', "
        f"'megatron'. See viberl.core.config.TrainingBackendName."
    )


def _make_tokenizer(model_name: str, engine: str) -> Tokenizer:
    if engine == "mock":
        return SimpleMockTokenizer()
    # For vLLM and future engines, use the HF tokenizer of the specified model.
    try:
        from transformers import AutoTokenizer  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ViberlError(
            "transformers is not installed, but engine is not 'mock'. Install "
            "transformers (in core deps) or set InferenceConfig.engine='mock'."
        ) from exc
    tk = AutoTokenizer.from_pretrained(model_name)
    return HFTokenizer(tk)


def _hash_prompt(prompt_ids: list[int]) -> str:
    """Stable short id for a prompt, used as the GRPO group key.

    Uses blake2b (128-bit digest) rather than Python's built-in ``hash``.
    Rationale:
      - built-in ``hash`` is randomized per interpreter process
        (PYTHONHASHSEED), so logs/metrics grouped by prompt are not
        reproducible across runs.
      - 64-bit blake2b had a birthday at ~4B prompts (G11). 128-bit
        pushes that to ~2^64, fully out of practical range.
    """
    import hashlib
    import struct
    buf = struct.pack(f"{len(prompt_ids)}i", *prompt_ids) if prompt_ids else b""
    digest = hashlib.blake2b(buf, digest_size=16).digest()
    return "g" + digest.hex()


# ---------------------------------------------------------------------------
# Background event loop plumbing
# ---------------------------------------------------------------------------

def _start_background_loop() -> tuple[asyncio.AbstractEventLoop, threading.Thread]:
    """Start an asyncio event loop in a background thread.

    Why: the Trainer's main thread runs `asyncio.run(self._fit_async(...))`
    which has its own event loop. Worker threads (spawned by
    `asyncio.to_thread`) run user code, which calls back into the
    InterceptingLLM, which needs to dispatch to an inference-server coroutine.
    Dispatching to the main loop from a worker thread would deadlock if the
    main loop is blocked awaiting that worker. So: we keep a second, always-
    running event loop in its own thread, and the InterceptingLLM's
    `run_coroutine_threadsafe` targets that loop.

    The inference server's methods are scheduled onto this background loop;
    the main `_fit_async` runs in the foreground loop. Both loops coexist
    without interference.

    Returns:
        (loop, thread). Stop with `_stop_background_loop(loop, thread)`.
    """
    loop = asyncio.new_event_loop()

    def run() -> None:
        asyncio.set_event_loop(loop)
        loop.run_forever()

    thread = threading.Thread(target=run, name="viberl-inference-loop", daemon=True)
    thread.start()
    return loop, thread


def _stop_background_loop(
    loop: asyncio.AbstractEventLoop | None,
    thread: threading.Thread | None,
) -> None:
    if loop is None or thread is None:
        return
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5.0)
    loop.close()
