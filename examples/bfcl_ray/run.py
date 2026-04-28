"""
examples/bfcl_ray/run.py — Ray-distributed BFCL training.

The agent code is identical to ``examples/bfcl/run.py``: a multi-turn loop
that calls ``llm.chat(..., tools=...)`` and dispatches tool calls. The
plumbing is what changes — the same ``agent_fn`` runs inside a Ray rollout
actor, ``llm`` is a ``RayInterceptingLLM`` whose ``chat()`` blocks on
``ray.get`` instead of an in-process asyncio future. User code is
transport-agnostic.

Run (single-machine CPU smoke test, no GPU):

    viberl train-ray examples/bfcl_ray/config.yaml

Equivalent Python:

    python examples/bfcl_ray/run.py

For multi-node, start a Ray cluster first (``ray start --head`` /
``ray start --address=...``) and run with ``--address=auto``. See
``docs/multi-node-ray.md`` for the full operator guide.
"""
from __future__ import annotations

from functools import partial

from viberl import ViberlConfig, agent
from viberl.distributed import RayTrainer
from viberl.env import BFCLEnv


@agent(model="mock")  # model name is informational; the inference engine config drives the real choice
def bfcl_agent(state, llm):
    """Multi-turn loop. Calls tools until the model emits a tool-call-free reply.

    Identical to examples/bfcl/run.py — the @agent contract is the same in
    both single-process and Ray modes.
    """
    messages = list(state.messages)
    execute_tool = state.metadata["execute_tool"]

    for _ in range(state.max_turns):
        reply = llm.chat(messages, tools=state.tools, max_tokens=400)
        messages.append({
            "role": "assistant",
            "content": reply.content,
            "tool_calls": [tc.model_dump() for tc in reply.tool_calls] if reply.tool_calls else None,
        })
        if not reply.tool_calls:
            return reply.content
        for tc in reply.tool_calls:
            tc.result = execute_tool(tc)
            messages.append({"role": "tool", "name": tc.name, "content": tc.result})
    return reply.content


def main() -> None:
    config = ViberlConfig.from_yaml("examples/bfcl_ray/config.yaml")
    # ``env_factory`` must be a no-arg callable that produces a fresh env.
    # We use functools.partial so seed is bound and the factory is picklable
    # (Ray ships it to each rollout actor).
    env_factory = partial(BFCLEnv, seed=config.env.seed)
    RayTrainer(config).fit(
        bfcl_agent,
        env_factory=env_factory,
        num_steps=config.training.num_steps,
    )


if __name__ == "__main__":
    main()
