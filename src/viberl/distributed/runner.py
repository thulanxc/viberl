"""
viberl.distributed.runner — RayTrainer, the public entry point.

Sibling of ``viberl.Trainer``. Same external shape — ``fit(agent_fn,
env_factory, num_steps)`` — but distributes rollouts across Ray actors.

Why ``env_factory`` instead of ``env`` (the way ``Trainer.fit`` takes it):
each rollout actor needs its OWN env instance (envs may hold dataset
handles, sandboxes, etc., and parallel actors must not share mutable env
state). ``env_factory`` is a no-arg callable that produces a fresh env;
each ``RayRolloutActor`` calls it once at init.

Lifecycle:

    cfg = ViberlConfig.from_yaml(...)
    cfg = cfg.model_copy(update={"ray": cfg.ray.model_copy(update={"enabled": True})})
    RayTrainer(cfg).fit(agent_fn, env_factory=BFCLEnv, num_steps=100)

What ``fit`` does, in order:
    1. ``ray.init(address=...)``. Local cluster if ``address=None``;
       attach to a running cluster otherwise.
    2. Spawn one ``RayTrainingActor`` and N ``RayInferenceActor``s.
    3. Spawn K ``RayRolloutActor``s, each handed a slice of the inference
       actor list (round-robin on its end).
    4. Initialize the driver-local ``TrajectoryBuffer`` and ``JsonlLogger``.
    5. For each step:
         a. Dispatch ``num_rollouts_per_step`` ``run_episode`` calls across
            the rollout actors. Wait for all to return.
         b. Push trajectories to the buffer.
         c. Sample a ``StepBatch``, attach GRPO ``group_ids``.
         d. ``ray.get(training_actor.forward_backward.remote(batch))``.
         e. ``ray.get(training_actor.step_optimizer.remote())``.
         f. ``training_actor.get_current_weights.remote()`` returns a
            Ray ``ObjectRef``. We pass that ref directly to every
            ``RayInferenceActor.swap_weights.remote(ref)`` — Ray's plasma
            store de-duplicates the payload, so each node fetches the
            bundle at most once.
         g. Update buffer's ``current_version`` from the training actor.
         h. Log everything to JSONL.
    6. ``ray.shutdown()`` (always, even on exception).

Used by: viberl.cli (``train-ray``); user run scripts.
Uses: ray (lazy import), viberl.core, viberl.distributed.{_actors,_interceptor},
      viberl.trainer (for _hash_prompt + factory helpers).
"""
from __future__ import annotations

import logging
from typing import Callable

from viberl.agent.sdk import AgentFn
from viberl.core.buffer import TrajectoryBuffer
from viberl.core.config import ViberlConfig
from viberl.core.errors import ViberlError, ConfigError
from viberl.distributed._actors import (
    RayInferenceActor,
    RayRolloutActor,
    RayTrainingActor,
)
from viberl.env.base import Environment
from viberl.observability.logger import JsonlLogger

logger = logging.getLogger(__name__)


class RayTrainer:
    """Multi-node Ray-backed trainer. See module docstring for the lifecycle.

    Args:
        config: full ``ViberlConfig``. Must have ``config.ray.enabled = True``;
            ``RayTrainer`` refuses to run otherwise so misconfiguration
            fails loudly instead of silently turning into a single-process
            run.

    Public methods:
        fit(agent_fn, env_factory, num_steps): the only entry point you
            normally call. Synchronous from the caller's perspective —
            runs the full training loop and returns when it's done.
    """

    def __init__(self, config: ViberlConfig) -> None:
        if not config.ray.enabled:
            raise ConfigError(
                "RayTrainer: ViberlConfig.ray.enabled is False. Either set "
                "ray.enabled=True in your config (and `pip install viberl[ray]`) "
                "or use the single-process viberl.Trainer instead."
            )
        self._config = config
        # Defer Ray import until fit() — keeps `import viberl` cheap and
        # avoids hard-failing when ray isn't installed but the user only
        # touches the single-process path.
        self._buffer = TrajectoryBuffer(config.rollout)
        self._logger = JsonlLogger(config.observability)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        agent_fn: AgentFn,
        env_factory: Callable[[], Environment],
        num_steps: int,
    ) -> None:
        """Run the full Ray-distributed training loop.

        ``agent_fn`` must be a top-level (picklable) callable — typically a
        function decorated with ``@viberl.agent(...)``. Closures and lambdas
        will fail to serialize across actors.

        ``env_factory`` is a no-arg callable that produces a fresh
        Environment per rollout actor. Examples::

            env_factory=lambda: BFCLEnv(seed=42)        # only if defined module-top
            env_factory=BFCLEnv                          # if BFCLEnv has no required args
            env_factory=functools.partial(BFCLEnv, seed=42)

        ``num_steps`` is the number of training steps (= optimizer updates).
        """
        # uv compatibility: Ray 2.50+ auto-detects driver-under-`uv run` and
        # tries to spawn workers via `uv run` too. The hook walks the
        # worker's cwd looking for the project's pyproject.toml — but the
        # worker's cwd is Ray's session dir, not the project, so uv fails
        # to find the project, picks a wrong Python without ray installed,
        # and the raylet retries 5× before giving up with
        # `ActorUnschedulableError` (~6 minutes burned).
        #
        # The fix is to set RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 *before*
        # `import ray` — Ray reads that constant at module-import time
        # (`ray._private.ray_constants`). Doing it after the import is too
        # late. setdefault leaves any user-set value alone. Harmless when
        # not running under uv (the hook only fires when uv is detected).
        import os
        os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

        try:
            import ray
        except ImportError as exc:
            raise ConfigError(
                "RayTrainer.fit: `ray` is not installed. Install it with "
                "`pip install viberl[ray]` (or `uv sync --extra ray`)."
            ) from exc

        ray_cfg = self._config.ray

        # Connect to a cluster (or start a local one if address=None).
        # ignore_reinit_error=True so pytest fixtures and notebook reruns
        # don't crash on a second init.
        ray.init(
            address=ray_cfg.address,
            ignore_reinit_error=True,
            log_to_driver=True,
        )
        try:
            self._fit_with_ray(ray, agent_fn, env_factory, num_steps)
        finally:
            # We DO NOT ray.shutdown() the cluster here — the caller (or
            # `ray start --head`) owns the cluster lifecycle. Just close
            # our actor handles and the logger.
            self._logger.close()

    # ------------------------------------------------------------------
    # Internal: the training loop with Ray
    # ------------------------------------------------------------------

    def _fit_with_ray(
        self,
        ray,  # the imported ray module
        agent_fn: AgentFn,
        env_factory: Callable[[], Environment],
        num_steps: int,
    ) -> None:
        ray_cfg = self._config.ray

        # 1. Spawn actors. We apply per-actor resources via .options(...).
        InferenceActorRemote = ray.remote(RayInferenceActor)
        TrainingActorRemote = ray.remote(RayTrainingActor)
        RolloutActorRemote = ray.remote(RayRolloutActor)

        inference_actors = [
            InferenceActorRemote.options(**ray_cfg.inference_resources_per_worker).remote(self._config)
            for _ in range(ray_cfg.num_inference_workers)
        ]
        training_actor = TrainingActorRemote.options(
            **ray_cfg.training_resources_per_worker,
        ).remote(self._config)
        rollout_actors = [
            RolloutActorRemote.options(**ray_cfg.rollout_resources_per_worker).remote(
                self._config, agent_fn, env_factory, inference_actors,
            )
            for _ in range(ray_cfg.num_rollout_workers)
        ]

        logger.info(
            "RayTrainer: spawned %d inference actor(s), %d training actor(s), "
            "%d rollout actor(s)",
            len(inference_actors), 1, len(rollout_actors),
        )

        # 2. Initialize the driver-local buffer with the training actor's
        #    starting version and start the logger.
        initial_version: str = ray.get(training_actor.current_version.remote())
        self._buffer.set_current_version(initial_version)
        self._logger.start()

        # 3. Bootstrap the cross-actor collective group if we're using
        #    NCCL/gloo broadcast for weight sync. Rank 0 = training actor,
        #    ranks 1..N = inference actors in order. Dispatch all
        #    .remote() init calls FIRST then ray.get — collective init
        #    blocks until every member has joined; serializing the .remote()
        #    + ray.get() pairs would deadlock (the lesson from V2).
        collective_mode = ray_cfg.weight_sync_mode in ("nccl_collective", "gloo_collective")
        if collective_mode:
            backend = "gloo" if ray_cfg.weight_sync_mode == "gloo_collective" else "nccl"
            collective_device = "cpu" if backend == "gloo" else "cuda:0"
            world_size = 1 + len(inference_actors)
            init_refs = [
                training_actor.init_collective_group.remote(
                    0, world_size, ray_cfg.collective_group_name, backend,
                ),
            ]
            init_refs.extend(
                a.init_collective_group.remote(
                    i + 1, world_size, ray_cfg.collective_group_name, backend,
                )
                for i, a in enumerate(inference_actors)
            )
            # Bound how long we'll block on collective bootstrap. Without
            # the timeout, a single failed actor (CUDA OOM, bad
            # NCCL_SOCKET_IFNAME, missing GPU) hangs the whole driver
            # silently — the surviving actors wait forever for the
            # missing rank to join. With it, ``ray.get`` raises
            # ``GetTimeoutError`` and the actor logs become discoverable.
            try:
                ray.get(init_refs, timeout=ray_cfg.collective_init_timeout)
            except Exception as exc:
                # Best-effort cancel of pending init futures so they don't
                # leak; ``ray.cancel`` is a no-op if the task already
                # finished. Re-raise so the driver visibly fails fast
                # rather than hanging on the next ``_sync_weights``.
                for ref in init_refs:
                    try:
                        ray.cancel(ref, force=True)
                    except Exception:  # noqa: BLE001
                        pass
                raise RuntimeError(
                    f"RayTrainer: collective group bootstrap exceeded "
                    f"{ray_cfg.collective_init_timeout:.0f}s. Likely one "
                    f"actor failed to join (check actor logs for CUDA "
                    f"OOM, NCCL_SOCKET_IFNAME, or device-resource "
                    f"errors). Increase RayConfig.collective_init_timeout "
                    f"only after confirming the actors are healthy."
                ) from exc
            logger.info(
                "RayTrainer: collective group %r initialized (%s, world_size=%d)",
                ray_cfg.collective_group_name, backend, world_size,
            )
        else:
            backend = None
            collective_device = None

        # 4. Sync the inference actors to the same starting version so the
        #    first batch of rollouts has matching `model_version` stamps.
        self._sync_weights(
            ray, training_actor, inference_actors,
            collective_mode=collective_mode,
            collective_group=ray_cfg.collective_group_name,
            collective_device=collective_device,
            bucket_bytes=ray_cfg.nccl_bucket_bytes,
        )

        rollout_cfg = self._config.rollout
        train_cfg = self._config.training

        try:
            for step in range(num_steps):
                # 4a. Dispatch rollouts. Round-robin across rollout actors.
                n_per_step = rollout_cfg.num_rollouts_per_step
                traj_refs = []
                for i in range(n_per_step):
                    actor = rollout_actors[i % len(rollout_actors)]
                    traj_refs.append(actor.run_episode.remote())

                # ``return_exceptions`` is implemented manually: if a single
                # actor raised, we don't want one bad episode to kill the
                # whole step. Walk the refs, swallow exceptions, count.
                trajectories = []
                n_failed = 0
                for ref in traj_refs:
                    try:
                        trajectories.append(ray.get(ref))
                    except Exception as exc:  # noqa: BLE001 — episode-level failure
                        logger.warning("RayTrainer: rollout failed: %r", exc)
                        n_failed += 1

                # 4b. Push to buffer.
                accepted = 0
                for t in trajectories:
                    if self._buffer.push(t):
                        accepted += 1

                # 4c. Sample + GRPO group ids.
                batch_size = train_cfg.micro_batch_size * train_cfg.gradient_accumulation_steps
                batch = self._buffer.sample(batch_size)
                if batch.size == 0:
                    logger.warning(
                        "RayTrainer step %d: empty batch (no fresh rollouts). "
                        "Skipping training step.", step,
                    )
                    self._logger.log(step, {
                        "train/rollouts_attempted": float(len(traj_refs)),
                        "train/rollouts_accepted": float(accepted),
                        "train/rollouts_failed": float(n_failed),
                        **self._buffer.metrics().as_dict(),
                    })
                    continue

                from viberl.trainer import _hash_prompt
                group_ids = [_hash_prompt(p) for p in batch.prompt_ids]
                batch_with_groups = batch.model_copy(update={"group_ids": group_ids})

                # 4d. Train one step on the dedicated training actor.
                # Recompute old_logprobs under the current policy first
                # if configured (mirrors the in-process trainer; see
                # TrainingConfig.recompute_old_logprobs).
                if self._config.training.recompute_old_logprobs:
                    batch_with_groups = ray.get(
                        training_actor.compute_log_probs.remote(batch_with_groups)
                    )
                ppo_epochs = max(1, self._config.training.ppo_epochs)
                for _epoch in range(ppo_epochs):
                    loss_out = ray.get(training_actor.forward_backward.remote(batch_with_groups))
                    effective_lr = ray.get(training_actor.step_optimizer.remote())

                # 4e. Buffer learns the new version BEFORE we sync weights.
                # Order matters: inference actors stamp tokens with the
                # version captured at generate-entry. While ``_sync_weights``
                # is running, rollouts arriving before the swap completes
                # still carry the OLD version (staleness=1 once the new
                # version registers); rollouts arriving after carry the NEW
                # version (staleness=0). The previous order (sync → set)
                # opened a window where post-swap rollouts registered
                # staleness=-1 against the still-old buffer current_version,
                # leaving the version-index ordering permanently off-by-one.
                # Mirrors the trainer.py:184-200 fix for the in-process path.
                new_version: str = ray.get(training_actor.current_version.remote())
                self._buffer.set_current_version(new_version)

                # 4f. Sync weights. Two transports — both selected at
                # config time, here we just dispatch.
                self._sync_weights(
                    ray, training_actor, inference_actors,
                    collective_mode=collective_mode,
                    collective_group=ray_cfg.collective_group_name,
                    collective_device=collective_device,
                    bucket_bytes=ray_cfg.nccl_bucket_bytes,
                )

                # 4g. Log.
                self._logger.log(step, {
                    **loss_out.metrics,
                    **self._buffer.metrics().as_dict(),
                    "train/effective_lr": effective_lr,
                    "train/rollouts_attempted": float(len(traj_refs)),
                    "train/rollouts_accepted": float(accepted),
                    "train/rollouts_failed": float(n_failed),
                    "ray/num_inference_actors": float(len(inference_actors)),
                    "ray/num_rollout_actors": float(len(rollout_actors)),
                })
        finally:
            # 5. Best-effort actor shutdown. We don't `ray.kill` — the
            # actor's `shutdown` method gives the underlying server a
            # chance to release GPU memory cleanly. The actors' shutdown
            # also tears down the collective group (if joined).
            for a in rollout_actors:
                try:
                    ray.get(a.shutdown.remote(), timeout=10)
                except Exception:  # noqa: BLE001 — shutdown is best-effort
                    pass
            for a in inference_actors:
                try:
                    ray.get(a.shutdown.remote(), timeout=30)
                except Exception:  # noqa: BLE001
                    pass
            try:
                ray.get(training_actor.shutdown.remote(), timeout=30)
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------
    # Internal: weight sync transport dispatch
    # ------------------------------------------------------------------

    def _sync_weights(
        self,
        ray,
        training_actor,
        inference_actors,
        *,
        collective_mode: bool,
        collective_group: str,
        collective_device: str | None,
        bucket_bytes: int,
    ) -> None:
        """Push the trainer's current weights into every inference actor.

        Two transports:

        - **object_store** (default): the trainer returns a ``WeightBundle``
          via Ray's object store; every inference actor pulls it through
          ``swap_weights``. Plasma de-duplicates per node — same-node
          actors share zero-copy, cross-node pays one TCP transfer.

        - **{nccl,gloo}_collective**: trainer rank 0 broadcasts the
          state_dict in fixed-size byte buckets via ``ray.util.collective``.
          Faster cross-node for large models. The collective group must
          have been initialized once at startup (caller's job).

        Both paths satisfy the same invariant: when this method returns,
        every inference actor's engine has loaded the new weights AND its
        ``current_version`` matches the trainer's.
        """
        if not collective_mode:
            weights_ref = training_actor.get_current_weights.remote()
            ray.get([a.swap_weights.remote(weights_ref) for a in inference_actors])
            return

        # ---- Collective broadcast path -------------------------------
        # 1) Trainer plans buckets (and gathers state_dict if FSDP-shardded).
        plans = ray.get(training_actor.plan_state_dict.remote(bucket_bytes))
        new_version = ray.get(training_actor.current_version.remote())

        # 2) Dispatch send + receives in parallel BEFORE ray.get. Ray's
        #    collective.broadcast is synchronous; if we serialized
        #    ``ray.get(send); ray.get(recv)``, send would block waiting
        #    for receivers that haven't started.
        sync_refs = [
            training_actor.send_state_dict_via_collective.remote(
                plans, collective_group, collective_device,
            ),
        ]
        for actor in inference_actors:
            sync_refs.append(
                actor.receive_state_dict_via_collective.remote(
                    plans, collective_group, collective_device, new_version,
                ),
            )
        ray.get(sync_refs)


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------

def run_with_ray(
    config: ViberlConfig,
    agent_fn: AgentFn,
    env_factory: Callable[[], Environment],
    num_steps: int | None = None,
) -> None:
    """One-call wrapper: build a ``RayTrainer`` and ``fit``.

    ``num_steps`` defaults to ``config.training.num_steps`` so a YAML
    config alone is enough to drive the run.
    """
    if num_steps is None:
        num_steps = config.training.num_steps
    if num_steps is None or num_steps <= 0:
        raise ConfigError(
            "run_with_ray: num_steps must be > 0. Pass it explicitly or set "
            "TrainingConfig.num_steps in your YAML."
        )
    if not config.ray.enabled:
        raise ConfigError(
            "run_with_ray: config.ray.enabled is False. Set ray.enabled=True "
            "or call viberl.Trainer(config).fit(...) for the single-process path."
        )
    if not callable(env_factory):
        raise ViberlError(
            "run_with_ray: env_factory must be a no-arg callable that returns "
            "an Environment. Pass a class (e.g. BFCLEnv) or a "
            "functools.partial(BFCLEnv, seed=42)."
        )
    RayTrainer(config).fit(agent_fn, env_factory=env_factory, num_steps=num_steps)
