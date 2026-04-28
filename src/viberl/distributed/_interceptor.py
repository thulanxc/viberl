"""
viberl.distributed._interceptor — RayInterceptingLLM.

Sibling of ``viberl.agent.interceptor.InterceptingLLM``. Same external
contract (``chat(prompt) -> ChatResponse``, records a Step per call,
``finish(reward, env_name)`` returns a Trajectory), but the dispatch goes
to a remote ``RayInferenceActor`` instead of an in-process ``InferenceServer``.

Why a separate class instead of teaching ``InterceptingLLM`` two transports:

  - The two transports differ in *how you block on the result*. The
    in-process version uses ``asyncio.run_coroutine_threadsafe(coro,
    background_loop).result()``; the Ray version uses ``ray.get(handle.
    method.remote(...))``. Conflating them with a transport flag hides a
    real semantic difference (event-loop coupling vs object-store
    serialization) behind a runtime branch.
  - Keeping them sibling lets each one fail loudly in its own clear way
    (timeout vs Ray error) without cross-talk in the diagnostic.
  - The user never sees this object directly — the rollout actor
    constructs one and passes it as ``llm`` to the user's ``agent_fn``.
    Same call site, same return type.

Used by: viberl.distributed._actors (RayRolloutActor).
Uses: ray, viberl.agent.interceptor (for ChatResponse + token helpers),
      viberl.inference.base (SamplingParams).
"""
from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from viberl.agent.interceptor import (
    ChatResponse,
    Tokenizer,
    _encode_prompt,
    _parse_tool_calls,
    _strip_tool_call_json,
)
from viberl.core.errors import InferenceServerError
from viberl.core.types import Step, ToolCall, ToolDef, Trajectory
from viberl.inference.base import SamplingParams

if TYPE_CHECKING:
    from ray.actor import ActorHandle


class RayInterceptingLLM:
    """The ``llm`` argument given to the user's ``@agent`` function inside a
    rollout actor.

    Identical surface to ``viberl.agent.interceptor.InterceptingLLM`` —
    sync ``chat(...)``, returns a ``ChatResponse``, records a ``Step``
    per call, builds a ``Trajectory`` on ``finish()``. The difference is
    purely transport: ``chat`` blocks on a Ray remote call instead of a
    cross-thread asyncio future.

    Args:
        inference_actor: a ``ray.actor.ActorHandle`` for one
            ``RayInferenceActor``. Multiple rollout actors may share one
            inference actor (vLLM batches requests internally) or each
            rollout may pin to its own inference actor (better isolation,
            higher resource cost). The choice is the caller's.
        tokenizer: the same ``Tokenizer`` interface the in-process path
            uses. Built per-rollout-actor; constructed once at actor
            startup.
        default_sampling: per-rollout default ``SamplingParams``. Per-call
            overrides (``temperature=...``) layer on top.
        chat_timeout_seconds: caps how long one ``chat`` call may block.
            Ray itself does not enforce a per-call timeout, so we wrap
            ``ray.get`` with one. On timeout we raise
            ``InferenceServerError`` — the rollout fails loudly and the
            scheduler counts it.

    Concurrency: ``chat`` is sync. The rollout actor is itself a regular
    (non-async) Ray actor, so within one actor only one ``chat`` is in
    flight at a time. Different rollout actors run in parallel processes.
    """

    def __init__(
        self,
        inference_actor: ActorHandle,
        tokenizer: Tokenizer,
        default_sampling: SamplingParams,
        chat_timeout_seconds: float = 300.0,
        max_model_len: int | None = None,
    ) -> None:
        self._actor = inference_actor
        self._tokenizer = tokenizer
        self._default_sampling = default_sampling
        self._steps: list[Step] = []
        self._trajectory_id = uuid.uuid4().hex
        self._chat_timeout_seconds = chat_timeout_seconds
        self._max_model_len = max_model_len

    # ------------------------------------------------------------------
    # User-facing API
    # ------------------------------------------------------------------

    def chat(
        self,
        prompt: str | list[dict[str, Any]],
        tools: list[ToolDef] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> ChatResponse:
        """Generate one response. Blocks the caller (the user's agent_fn)
        until the inference actor returns.

        Mirrors ``InterceptingLLM.chat`` exactly so user code is
        transport-agnostic.
        """
        import ray

        prompt_ids = _encode_prompt(self._tokenizer, prompt, tools)
        if not prompt_ids:
            raise InferenceServerError(
                "RayInterceptingLLM.chat: prompt encoded to 0 tokens. "
                "Likely cause: empty messages list or empty content fields. "
                "Pass a non-empty prompt before calling chat()."
            )

        max_tok = max_tokens if max_tokens is not None else self._default_sampling.max_tokens
        if self._max_model_len is not None:
            if len(prompt_ids) + max_tok > self._max_model_len:
                raise InferenceServerError(
                    f"RayInterceptingLLM.chat: prompt_len={len(prompt_ids)} + "
                    f"max_tokens={max_tok} = {len(prompt_ids) + max_tok} "
                    f"exceeds inference.max_model_len={self._max_model_len}. "
                    f"Either shorten the prompt, reduce max_tokens, or raise "
                    f"InferenceConfig.max_model_len."
                )

        sampling = SamplingParams(
            max_tokens=max_tok,
            temperature=temperature if temperature is not None else self._default_sampling.temperature,
            top_p=top_p if top_p is not None else self._default_sampling.top_p,
            top_k=self._default_sampling.top_k,
            stop=list(self._default_sampling.stop),
            tools=tools,
        )

        ref = self._actor.generate_with_metadata.remote([prompt_ids], sampling)
        try:
            results = ray.get(ref, timeout=self._chat_timeout_seconds)
        except ray.exceptions.GetTimeoutError as exc:
            # Best effort: tell Ray to cancel the in-flight task.
            ray.cancel(ref, force=False)
            raise InferenceServerError(
                f"RayInterceptingLLM.chat: timed out after "
                f"{self._chat_timeout_seconds:.0f}s waiting for the remote "
                f"inference actor. Causes: the actor process crashed (check "
                f"`ray status` and the actor's stderr in the run dir), the "
                f"underlying engine hung (vLLM CUDA deadlock), or the prompt "
                f"is so long that generation legitimately exceeded the "
                f"timeout. Increase chat_timeout_seconds in your run script "
                f"if generation should be allowed to take longer."
            ) from exc
        if not results:
            raise InferenceServerError(
                "RayInterceptingLLM.chat: inference actor returned an empty "
                "result list — the remote engine produced no completions for "
                "a single-prompt request. Check the actor's stderr for an "
                "earlier exception."
            )
        result = results[0]

        # Detokenize, parse tool calls, build Step. Same as the in-process
        # interceptor — see viberl.agent.interceptor for rationale on the
        # skip_special split and the metadata key precedence.
        parsed_tool_calls: list[ToolCall] = []
        if tools:
            response_for_parse = self._tokenizer.decode(result.response_ids, skip_special=False)
            parsed_tool_calls = _parse_tool_calls(response_for_parse)
        response_text = self._tokenizer.decode(result.response_ids, skip_special=True)
        content_only = _strip_tool_call_json(response_text) if parsed_tool_calls else response_text

        engine_meta = dict(result.metadata) if result.metadata else {}
        step = Step(
            prompt_ids=prompt_ids,
            response_ids=result.response_ids,
            logprobs=result.logprobs,
            model_version=result.model_version,
            reward=0.0,  # filled in by .finish() later
            tool_calls=parsed_tool_calls,
            metadata={
                "server_request_id": result.request_id,
                "finish_reason": result.finish_reason,
                "engine_metadata": engine_meta,
            },
        )
        self._steps.append(step)

        return ChatResponse(
            content=content_only,
            tool_calls=parsed_tool_calls,
            finish_reason=result.finish_reason,
        )

    # ------------------------------------------------------------------
    # Trainer-facing API
    # ------------------------------------------------------------------

    def finish(self, reward: float, env_name: str, agent_name: str = "default") -> Trajectory:
        """Wrap the recorded Steps into a Trajectory with the terminal reward.

        The reward is placed on the last Step. Identical to
        ``InterceptingLLM.finish``.
        """
        if not self._steps:
            return Trajectory(
                id=self._trajectory_id,
                steps=[],
                env_name=env_name,
                agent_name=agent_name,
            )
        last = self._steps[-1]
        last_with_reward = last.model_copy(update={"reward": reward})
        final_steps = [*self._steps[:-1], last_with_reward]
        return Trajectory(
            id=self._trajectory_id,
            steps=final_steps,
            env_name=env_name,
            agent_name=agent_name,
        )
