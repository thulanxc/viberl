"""
viberl.distributed._actors — the three Ray actor classes.

  - ``RayInferenceActor`` — wraps an ``InferenceServer`` (vLLM / SGLang /
    Mock). Async actor: methods are ``async def`` so the underlying
    server's async API is preserved without spinning up an ad-hoc event
    loop per call.
  - ``RayTrainingActor`` — wraps a ``TrainingBackend`` (FSDP2 / Mock).
    Async actor for the same reason.
  - ``RayRolloutActor`` — runs the user's ``@agent`` function in a loop.
    Sync actor: the user's ``agent_fn`` is sync (default) and we want the
    plain blocking semantics. Holds one local ``Environment`` instance,
    constructed via the factory passed in at init.

Why ``@ray.remote`` is applied via ``ray.remote(...)`` factory calls in
``runner.py`` rather than as decorators here: keeping the class
definitions independent of ``ray`` lets test code import + inspect the
class without ``ray`` installed (the symbols here only ``import ray`` at
method-body level, which is delayed until actually invoked). It also lets
``runner.py`` attach per-actor resource specs (``num_cpus``, ``num_gpus``)
from the ``RayConfig`` at spawn time.

Used by: viberl.distributed.runner (RayTrainer).
Uses: ray (lazy), viberl.core, viberl.training, viberl.inference, viberl.agent.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable

from viberl.agent.interceptor import HFTokenizer, SimpleMockTokenizer, Tokenizer
from viberl.core.config import ViberlConfig
from viberl.core.errors import ViberlError, ConfigError
from viberl.core.types import Trajectory
from viberl.distributed._interceptor import RayInterceptingLLM
from viberl.env.base import Environment, MultiTurnEnv, SingleTurnEnv, ToolEnv
from viberl.inference.base import GenerationResult, InferenceServer, SamplingParams, WeightBundle
from viberl.training.backend import LossOutput, TrainingBackend

if TYPE_CHECKING:
    from ray.actor import ActorHandle

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Inference actor
# ---------------------------------------------------------------------------

class RayInferenceActor:
    """One inference server, wrapped as a Ray actor.

    Invariants:
      - Constructed with the full ``ViberlConfig``; reads only ``inference``
        + ``model`` to build its server.
      - All methods are async so the underlying ``InferenceServer.generate_
        with_metadata`` can be awaited directly inside the actor's event
        loop. Callers from sync code use ``ray.get(actor.method.remote(...))``;
        callers from async code can ``await`` the ObjectRef.
      - ``current_version`` is exposed as a regular method (not a property)
        because Ray actors don't proxy attribute access.

    Resource specs (``num_cpus``, ``num_gpus``) come from
    ``RayConfig.inference_resources_per_worker`` and are applied at spawn
    time in ``runner.py`` via ``RayInferenceActor.options(...).remote(...)``.
    """

    def __init__(self, config: ViberlConfig) -> None:
        # Build the underlying server using the same factory the single-process
        # Trainer uses. This keeps inference-engine selection in one place
        # (config.inference.engine) and ensures Ray-mode and single-process
        # mode use literally the same server class.
        from viberl.trainer import _make_inference_server
        self._server: InferenceServer = _make_inference_server(config)
        # Names of collective groups this actor has joined. We tear down
        # every joined group at ``shutdown``. Tracking the name (instead of
        # hardcoding ``"viberl_weight_sync"``) lets RayConfig.collective_
        # group_name take effect, and supports multi-group setups (e.g.
        # one group per inference replica).
        self._joined_groups: set[str] = set()

    async def generate_with_metadata(
        self,
        prompts: list[list[int]],
        sampling: SamplingParams,
    ) -> list[GenerationResult]:
        return await self._server.generate_with_metadata(prompts, sampling)

    async def swap_weights(self, bundle: WeightBundle) -> None:
        await self._server.swap_weights(bundle)

    def current_version(self) -> str:
        # Not async — just an attribute read.
        return getattr(self._server, "current_version", "unknown")

    # ---- NCCL / gloo collective weight-sync hooks ---------------------
    #
    # The driver calls these in this order, exactly once per training
    # step when RayConfig.weight_sync_mode is "nccl_collective" or
    # "gloo_collective":
    #
    #     init_collective_group(...)         # once at startup, not per-step
    #     receive_state_dict_via_collective(plans, ..., new_version)
    #
    # The first call joins the collective group. The second loops through
    # the bucket plans, broadcasts each bucket from the trainer rank, and
    # reconstructs a state_dict to hand to the underlying inference
    # server's ``_apply_colocated_state_dict`` (which already TP-shards
    # internally for vLLM TP > 1).
    def init_collective_group(
        self,
        rank: int,
        world_size: int,
        group_name: str,
        backend: str = "nccl",
    ) -> int:
        from viberl.distributed._collective import init_collective_group
        init_collective_group(rank, world_size, group_name, backend=backend)  # type: ignore[arg-type]
        self._joined_groups.add(group_name)
        return rank

    async def receive_state_dict_via_collective(
        self,
        plans: list,
        group_name: str,
        device: str,
        new_version: str,
    ) -> None:
        """Broadcast-receive a state_dict and load it into the engine.

        ``device`` matches the device the trainer packs on. For mock /
        gloo paths, ``"cpu"``. For NCCL paths, ``"cuda:0"`` (the actor's
        first visible GPU — Ray remaps device ids).
        """
        from viberl.distributed._nccl_sync import receive_state_dict
        state_dict = receive_state_dict(plans, group_name, device=device)
        # Reuse the existing engine loader; for mock servers this is a
        # no-op that just records the version. ``_apply_colocated_state_dict``
        # is the canonical contract: every viberl server implements it.
        apply = getattr(self._server, "_apply_colocated_state_dict", None)
        if apply is not None:
            await apply(state_dict)
        # Stamp the new version regardless — the bytes are loaded.
        set_version = getattr(self._server, "set_version", None)
        if set_version is not None:
            set_version(new_version)

    async def shutdown(self) -> None:
        from viberl.distributed._collective import destroy_group
        # Tear down every collective group we joined (was previously
        # hardcoded to ``"viberl_weight_sync"``, which silently leaked
        # any group with a non-default name). Safe if not in any.
        for name in tuple(self._joined_groups):
            try:
                destroy_group(name)
            except Exception:  # noqa: BLE001 — shutdown is best-effort
                pass
        self._joined_groups.clear()
        await self._server.shutdown()


# ---------------------------------------------------------------------------
# Training actor
# ---------------------------------------------------------------------------

class RayTrainingActor:
    """One training backend, wrapped as a Ray actor.

    Phase A: this is the *only* training actor. Multi-rank training that
    spans actors via NCCL PG bootstrap is Phase B (validated against by
    ``RayConfig._check_workers``).

    Inside the actor, ``TrainingConfig.num_gpus > 1`` still works for
    single-process FSDP2 — the actor itself becomes a multi-GPU training
    process. To use that, set the actor's ``num_gpus`` resource spec to
    match.

    The actor exposes the full ``TrainingBackend`` Protocol over Ray.
    """

    def __init__(self, config: ViberlConfig) -> None:
        from viberl.trainer import _make_training_backend
        self._backend: TrainingBackend = _make_training_backend(config)
        # Mirrors RayInferenceActor: track joined collective groups so
        # shutdown destroys every one (instead of the previous hardcoded
        # "viberl_weight_sync" leak).
        self._joined_groups: set[str] = set()

    async def forward_backward(self, batch: Any) -> LossOutput:
        return await self._backend.forward_backward(batch)

    async def compute_log_probs(self, batch: Any) -> Any:
        return await self._backend.compute_log_probs(batch)

    async def step_optimizer(self) -> float:
        return await self._backend.step_optimizer()

    async def get_current_weights(self) -> WeightBundle:
        return await self._backend.get_current_weights()

    def current_version(self) -> str:
        return self._backend.current_version

    # ---- NCCL / gloo collective weight-sync hooks ---------------------
    #
    # Driver calls these on the training actor:
    #
    #     init_collective_group(rank=0, ...)        # once at startup
    #     plans = plan_state_dict(bucket_bytes)     # once per step
    #     send_state_dict_via_collective(plans, ...) # once per step
    #
    # ``rank=0`` because the trainer is always the broadcaster
    # (collective.broadcast(src_rank=0)). Other ranks 1..N belong to
    # inference actors.
    def init_collective_group(
        self,
        rank: int,
        world_size: int,
        group_name: str,
        backend: str = "nccl",
    ) -> int:
        from viberl.distributed._collective import init_collective_group
        init_collective_group(rank, world_size, group_name, backend=backend)  # type: ignore[arg-type]
        self._joined_groups.add(group_name)
        return rank

    async def plan_state_dict(self, bucket_bytes: int) -> list:
        """Compute the bucket plan for the current state_dict.

        Returns a list of ``BucketPlan`` (picklable) the driver will ship
        to every inference actor before broadcast. Reads the bundle's
        state_dict once — for FSDP2 multi-GPU this triggers the all-gather.
        """
        from viberl.distributed._nccl_sync import plan_buckets
        bundle = await self._backend.get_current_weights()
        sd = getattr(bundle, "state_dict", None)
        if sd is None:
            # Mock backend or modes without a tensor payload — return empty
            # plan so the broadcast loop is a no-op (and just version-stamps).
            return []
        return plan_buckets(sd.items(), bucket_bytes=bucket_bytes)

    async def send_state_dict_via_collective(
        self,
        plans: list,
        group_name: str,
        device: str,
    ) -> None:
        from viberl.distributed._nccl_sync import send_state_dict
        if not plans:
            # No-op for mock backend; the receivers also got an empty
            # plan and will skip their loop in lockstep.
            return
        bundle = await self._backend.get_current_weights()
        sd = getattr(bundle, "state_dict", None) or {}
        send_state_dict(sd, plans, group_name, device=device)

    async def shutdown(self) -> None:
        from viberl.distributed._collective import destroy_group
        # Tear down every joined group (no longer hardcoded — was a leak
        # whenever RayConfig.collective_group_name was customised).
        for name in tuple(self._joined_groups):
            try:
                destroy_group(name)
            except Exception:  # noqa: BLE001 — shutdown is best-effort
                pass
        self._joined_groups.clear()
        await self._backend.shutdown()


# ---------------------------------------------------------------------------
# Rollout actor
# ---------------------------------------------------------------------------

class RayRolloutActor:
    """Runs the user's agent_fn against a local env. Sync actor.

    Each rollout actor:
      - Constructs its own ``Environment`` instance via ``env_factory``
        (factories must be picklable — typically a top-level function or a
        class). Multiple rollout actors do not share env state — each has
        its own.
      - Holds a tokenizer (HF or simple mock) for the
        ``RayInterceptingLLM`` to encode/decode prompts.
      - On each ``run_episode()``, picks an inference actor (round-robin)
        and runs the user's agent_fn against it.

    Why sync (not ``async def run_episode``): the user's agent_fn is
    typically synchronous (``llm.chat(...)`` blocks). Wrapping it in an
    async coroutine would force the rollout actor to manage its own event
    loop just to call ``ray.get``. Sync is cleaner.

    INV-R1: ``run_episode`` returns exactly one ``Trajectory`` (possibly
            empty if the agent_fn produced no chat calls). Failures
            propagate as exceptions; the driver counts them.
    INV-R2: After ``run_episode`` returns, the actor's env is reusable —
            we don't accumulate per-episode state on ``self``. (BFCLEnv
            and friends stash everything in PromptState.metadata.)
    """

    def __init__(
        self,
        config: ViberlConfig,
        agent_fn: Callable,
        env_factory: Callable[[], Environment],
        inference_actors: list[ActorHandle],
        chat_timeout_seconds: float = 300.0,
    ) -> None:
        self._config = config
        self._agent_fn = agent_fn
        self._env: Environment = env_factory()
        if not inference_actors:
            raise ConfigError(
                "RayRolloutActor: inference_actors list is empty. The driver "
                "must spawn at least one RayInferenceActor before constructing "
                "rollout actors. Check RayConfig.num_inference_workers."
            )
        self._inference_actors = inference_actors
        self._next_inf_idx = 0
        self._tokenizer: Tokenizer = _build_tokenizer(config)
        self._default_sampling = SamplingParams(
            max_tokens=config.rollout.max_response_tokens,
            temperature=config.rollout.temperature,
            top_p=config.rollout.top_p,
            top_k=config.rollout.top_k,
        )
        self._chat_timeout_seconds = chat_timeout_seconds

    def run_episode(self) -> Trajectory:
        """Drive one episode end-to-end and return the resulting Trajectory.

        Sync from the actor's perspective. Inside ``RayInterceptingLLM.chat``
        we call ``ray.get`` to block on the inference actor; that's the only
        cross-actor wait. This means each rollout actor runs episodes
        serially — to scale, spawn more rollout actors.
        """
        import asyncio

        # Rotate inference actor for load balancing. Vol pool is shared; each
        # actor's vLLM still does continuous batching internally so two
        # rollouts hitting the same actor coalesce on one GPU.
        inf_actor = self._inference_actors[self._next_inf_idx % len(self._inference_actors)]
        self._next_inf_idx += 1

        interceptor = RayInterceptingLLM(
            inference_actor=inf_actor,
            tokenizer=self._tokenizer,
            default_sampling=self._default_sampling,
            chat_timeout_seconds=self._chat_timeout_seconds,
            max_model_len=self._config.inference.max_model_len,
        )

        # env.reset/step are async. We're inside a sync method on a sync
        # actor, so spin up a private loop for these awaits. This is cheap
        # because env operations don't suspend — they complete before the
        # await returns. (Mock, GSM8K, BFCL all match.)
        loop = asyncio.new_event_loop()
        try:
            state = loop.run_until_complete(self._env.reset())

            if isinstance(self._env, ToolEnv):
                _attach_sync_tool_dispatcher(state, self._env, loop)

            # Call the user's agent_fn. Always sync from this side; if the
            # user wrote an async agent_fn we run it on our private loop.
            if asyncio.iscoroutinefunction(self._agent_fn):
                response_text = loop.run_until_complete(
                    self._agent_fn(state, interceptor),
                )
            else:
                response_text = self._agent_fn(state, interceptor)

            if not isinstance(self._env, (SingleTurnEnv, MultiTurnEnv, ToolEnv)):
                raise ViberlError(
                    f"RayRolloutActor: env {type(self._env).__name__} is not "
                    f"a known Environment subclass. Subclass SingleTurnEnv / "
                    f"MultiTurnEnv / ToolEnv (see viberl/env/base.py)."
                )
            result = loop.run_until_complete(
                self._env.step(response_text or "", state),
            )
        finally:
            loop.close()

        return interceptor.finish(result.reward, env_name=self._env.name)

    def shutdown(self) -> None:
        # Envs may hold expensive handles; give them a chance to close.
        import asyncio
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(self._env.close())
        except Exception as exc:  # noqa: BLE001 — shutdown should not crash the run
            logger.warning("RayRolloutActor: env.close() raised: %r", exc)
        finally:
            loop.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_tokenizer(config: ViberlConfig) -> Tokenizer:
    """Pick a tokenizer for the rollout actor.

    Mirrors ``viberl.trainer._build_tokenizer``. Mock engine = simple
    char-codepoint tokenizer (no HF download); real engine = HF
    AutoTokenizer for the model.
    """
    if config.inference.engine == "mock":
        return SimpleMockTokenizer()
    from transformers import AutoTokenizer  # type: ignore[import-untyped]
    name = config.model.tokenizer_name or config.model.name
    tk = AutoTokenizer.from_pretrained(
        name,
        trust_remote_code=config.model.trust_remote_code,
    )
    return HFTokenizer(tk)


def _attach_sync_tool_dispatcher(
    state: Any,
    env: ToolEnv,
    loop: Any,
) -> None:
    """Same shape as ``viberl.rollout._shared.attach_tool_dispatcher`` but
    self-contained so the rollout actor doesn't need a long-lived
    background loop.

    Tool dispatch is rare (one call per turn at most) so creating a fresh
    coro on the actor's private loop per call is fine.
    """
    async def _dispatch(call):
        return await env.execute_tool(call, state)

    def execute_tool_sync(call):
        return loop.run_until_complete(_dispatch(call))

    state.metadata["execute_tool"] = execute_tool_sync
    state.metadata["_execute_tool_async"] = _dispatch
