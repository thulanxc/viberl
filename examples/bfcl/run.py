"""
examples/bfcl/run.py — multi-turn tool-calling training.

The agent receives a task that requires tool calls (calculator, search),
loops calling the LLM up to `max_turns` times, dispatches any tool_calls
the model emits to the env, and returns a final plain-text answer for the
env to grade.

Run:
    python examples/bfcl/run.py

Equivalent CLI:
    viberl train examples/bfcl/config.yaml

Notes:
- `state.metadata["execute_tool"]` is a sync dispatcher the Trainer attaches
  when the env is a ToolEnv. Calling it runs the tool via the env on the
  background event loop and blocks for the result.
- Tool-call parsing is currently text-based (regex over JSON blocks in the
  model output). Real production-quality tool calling should use structured
  outputs from the inference engine; that path is Phase-1 work.
"""
from __future__ import annotations

from viberl import ViberlConfig, Trainer, agent
from viberl.env import BFCLEnv


@agent(model="Qwen/Qwen2.5-0.5B-Instruct")
def bfcl_agent(state, llm):
    """Multi-turn loop. Calls tools until the model emits a tool-call-free reply."""
    messages = list(state.messages)
    execute_tool = state.metadata["execute_tool"]

    for _ in range(state.max_turns):
        reply = llm.chat(messages, tools=state.tools, max_tokens=400)
        # Append the assistant message (with any tool_calls) to history.
        # F5 fix: every entry in ``tool_calls`` carries an ``id`` that
        # the follow-up tool message references via ``tool_call_id``,
        # which is what OpenAI / HF chat templates require. The old
        # ``"name": tc.name`` form rendered to a malformed prompt that
        # most templates ignored or errored on.
        messages.append({
            "role": "assistant",
            "content": reply.content,
            "tool_calls": (
                [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments},
                    }
                    for tc in reply.tool_calls
                ]
                if reply.tool_calls else None
            ),
        })
        if not reply.tool_calls:
            # Plain reply — we're done.
            return reply.content
        # Execute each tool and append results as "tool" messages.
        for tc in reply.tool_calls:
            tc.result = execute_tool(tc)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": tc.result,
            })
    # Exceeded max_turns — fall back to whatever we have.
    return reply.content


def main() -> None:
    config = ViberlConfig.from_yaml("examples/bfcl/config.yaml")
    env = BFCLEnv(seed=config.env.seed)
    Trainer(config).fit(bfcl_agent, env=env, num_steps=config.training.num_steps)


if __name__ == "__main__":
    main()
