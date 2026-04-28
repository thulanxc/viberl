"""
viberl.rollout._shared — helpers used by both sync Trainer and async Scheduler.

These are per-episode glue: attach a tool dispatcher so agent_fn can call
tools without threading the env around, and call agent_fn uniformly whether
it's a coroutine or a regular sync function.

Lives here (not in trainer.py or scheduler.py) so both entry points import
from a neutral module — no weird direction where Trainer pulls `_`-prefixed
symbols out of Scheduler. Both the sync trainer path
(``trainer._run_tool_env_episode``) and the async scheduler path
(``scheduler._run_fresh``) share this helper so there is exactly one
definition of the tool-dispatch contract.

Used by: trainer, rollout.scheduler.
Uses: asyncio, env.base.
"""
from __future__ import annotations

import asyncio
from typing import Any

from viberl.env.base import ToolEnv


class _ToolsHandle:
    """User-facing typed accessor exposed as ``state.tools``.

    The legacy contract was ``state.metadata['execute_tool']``,
    which was invisible to anyone reading the docstrings — they had no
    way to discover the callable without grep. This typed handle gives
    users ``state.tools.execute(call)`` (sync) and
    ``state.tools.execute_async(call)`` (coroutine) with proper
    autocomplete + type hints.

    Both callables are attached to ``state.metadata`` for back-compat;
    new code should prefer this handle.
    """

    def __init__(self, sync_fn, async_fn) -> None:
        self._sync = sync_fn
        self._async = async_fn

    def execute(self, call):
        return self._sync(call)

    async def execute_async(self, call):
        return await self._async(call)


async def attach_tool_dispatcher(
    state: Any,
    env: ToolEnv,
    loop: asyncio.AbstractEventLoop,
) -> None:
    """Expose tool dispatch on ``state.tools`` (typed) AND
    ``state.metadata['execute_tool']`` (legacy).

    The @agent user function runs either on a worker thread (sync
    agent_fn) or on the main loop (coroutine agent_fn). Sync callers
    use ``state.tools.execute(call)``; async callers use
    ``state.tools.execute_async(call)``.
    """
    async def _dispatch(call):
        # Catch tool exceptions, populate ``call.error`` with a short
        # description, and return a string the model can observe and
        # recover from. Without this, a buggy tool raised straight up
        # the stack and crashed the whole rollout — the agent never
        # learned to retry / pick a different tool.
        try:
            result = await env.execute_tool(call, state)
        except Exception as exc:  # noqa: BLE001 — surface to the model as a string
            err_msg = f"{type(exc).__name__}: {exc}"
            try:
                call.error = err_msg
            except Exception:  # noqa: BLE001 — frozen ToolCall in some envs
                pass
            return f"ERROR: {err_msg}"
        return result

    def execute_tool_sync(call):
        fut = asyncio.run_coroutine_threadsafe(_dispatch(call), loop)
        return fut.result()

    state.metadata["execute_tool"] = execute_tool_sync
    state.metadata["_execute_tool_async"] = _dispatch
    # Typed handle. Setting it on ``state.tools`` would shadow the
    # tool *definitions* (PromptState already uses ``tools`` for
    # ``list[ToolDef]``); we expose the dispatcher under
    # ``state.tools_handle`` and additionally let users access via
    # ``state.metadata['tools_handle']`` for symmetry.
    handle = _ToolsHandle(execute_tool_sync, _dispatch)
    # PromptState is a frozen Pydantic model in some envs and rejects
    # attribute additions with ValueError; catch broadly because
    # different Pydantic versions raise different exception types.
    try:
        object.__setattr__(state, "tools_handle", handle)
    except Exception:  # noqa: BLE001
        pass
    state.metadata["tools_handle"] = handle


async def call_user_agent(agent_fn, state, interceptor) -> str | None:
    """Invoke the user's @agent function, bridging sync and async.

    If the user declared ``async def agent(...)``, we await it directly on
    the current loop. If sync, we run it on a worker thread via
    ``asyncio.to_thread`` so that ``llm.chat`` can block (dispatching back
    to the inference loop via ``run_coroutine_threadsafe``) without
    deadlocking the current loop.
    """
    if asyncio.iscoroutinefunction(agent_fn):
        return await agent_fn(state, interceptor)
    return await asyncio.to_thread(agent_fn, state, interceptor)
