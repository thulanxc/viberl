# Adding an environment to viberl

This is a walkthrough of adding a new environment. It mirrors what the two
existing envs (`GSM8KEnv` and `BFCLEnv`) look like; when in doubt, read
those two files — they're each under 200 lines.

## When to subclass which ABC

Three base classes live in `src/viberl/env/base.py`:

- `SingleTurnEnv` — one prompt → one response → one scalar reward. Override
  `reset()` and `score()`. `step()` is inherited and just calls your
  `score()` and sets `done=True`. Example: `GSM8KEnv`.
- `MultiTurnEnv` — multi-turn without any built-in tool structure.
  Override `reset()` and `step()` both. You decide what counts as a
  "turn" and when the episode is done.
- `ToolEnv` — multi-turn with advertised tools. Override `reset()`,
  `step()`, and `execute_tool()`. Set the `tools` property. The rollout
  loop will attach a sync `execute_tool` callable to
  `state.metadata["execute_tool"]` for your agent function to invoke.
  Example: `BFCLEnv`.

Pick the smallest base that fits your shape.

## The minimum viable single-turn env (all it takes)

```python
# src/viberl/env/myenv.py
from __future__ import annotations

from viberl.env.base import PromptState, SingleTurnEnv


class MyEnv(SingleTurnEnv):
    """One-sentence description of what this env rewards."""

    def __init__(self, seed: int = 0) -> None:
        import random
        self._rng = random.Random(seed)
        # any dataset / state init here

    async def reset(self, seed: int | None = None) -> PromptState:
        # pick an example, build the prompt
        question, gold = self._rng.choice([...])
        return PromptState(
            observation=question,
            messages=[{"role": "user", "content": question}],
            tools=[],
            turn_index=0,
            max_turns=1,
            metadata={"gold": gold},
        )

    async def score(self, response: str, state: PromptState) -> float:
        return 1.0 if response.strip() == state.metadata["gold"] else 0.0
```

That's it. No registration, no config plumbing — the Trainer receives an
Environment instance and drives it polymorphically.

## The minimum viable tool env

```python
# src/viberl/env/myenv.py
from __future__ import annotations

from viberl.core.types import ToolCall, ToolDef
from viberl.env.base import EnvStepResult, PromptState, ToolEnv


class MyToolEnv(ToolEnv):

    @property
    def tools(self) -> list[ToolDef]:
        return [
            ToolDef(
                name="my_tool",
                description="Describe what the tool does.",
                parameters={
                    "type": "object",
                    "properties": {"arg": {"type": "string"}},
                    "required": ["arg"],
                },
            ),
        ]

    async def reset(self, seed: int | None = None) -> PromptState:
        return PromptState(
            observation="Do the task.",
            messages=[{"role": "user", "content": "Do the task."}],
            tools=self.tools,
            turn_index=0,
            max_turns=4,
            metadata={"gold_substring": "42"},
        )

    async def execute_tool(self, call: ToolCall, state: PromptState) -> str:
        if call.name == "my_tool":
            return f"you passed {call.arguments.get('arg')}"
        return f"unknown tool {call.name!r}"

    async def step(self, action: str, state: PromptState) -> EnvStepResult:
        correct = state.metadata["gold_substring"] in action.lower()
        return EnvStepResult(new_state=state, reward=1.0 if correct else 0.0, done=True)
```

## Wiring it into the CLI (optional)

If you want `viberl train <your-config.yaml>` to construct your env
automatically from `env.name`, there are two approaches:

1. **Via `--agent-module`** (no code change to viberl): point the CLI at
   a Python function that returns your env:

   ```python
   # myproj/envs.py
   from viberl.env.myenv import MyEnv
   def my_env_factory():
       return MyEnv(seed=0)
   ```

   Then: `viberl train config.yaml --agent-module myproj.agents:my_solver,myproj.envs:my_env_factory`

2. **Via the builtin resolver** (one-line change in viberl): add a branch
   to `_make_builtin_env` in `src/viberl/cli.py`. See the existing
   `"gsm8k"` and `"bfcl"` branches for the pattern.

## Tests

Every env should have a test file at `tests/test_env_<name>.py` with, at
minimum:

- `test_<name>_reset_...` — `reset()` returns a valid PromptState with
  whatever metadata your `score`/`step` will need.
- `test_<name>_step_correct_...` — a known-correct response produces
  reward 1.0 (or whatever your env's max is).
- `test_<name>_step_wrong_...` — a known-wrong response produces 0.0.

Tests should work offline. If your env uses a remote dataset / API, add a
fixture fallback the way `GSM8KEnv` does (`use_fixture=True` forces the
in-memory fallback).

## Things that are easy to get wrong

- **Returning `state.metadata` as a raw dict vs using PromptState**. Every
  return value must be a typed object from `viberl.core.types` / `viberl.env.base`.
  Tuples or bare dicts will pass through Python's type system unchecked
  and break downstream.
- **Making `reset` or `step` synchronous**. They must be `async def`.
  Even if your env has no I/O, declare them async — the rollout loop
  awaits them and non-async implementations will throw "object is not
  awaitable".
- **Mutating `state` inside `reset`**. PromptState is not frozen (so
  multi-turn envs can set state in-place), but it's easy to accidentally
  share state between episodes. If in doubt, construct a fresh
  PromptState on each `reset()` call.
- **Putting tool execution inside `score` / `step` for ToolEnv**. The
  rollout loop dispatches tool calls during the agent function's
  generation loop; `step` is called on the final plain-string reply. If
  you execute tools in `step`, you'll double-execute.
