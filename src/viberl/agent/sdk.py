"""
viberl.agent.sdk — the @agent decorator.

Usage:
    @agent(model="Qwen/Qwen2.5-0.5B-Instruct")
    def my_solver(state, llm):
        return llm.chat(state.observation).content

The decorator does **not** execute the function. It attaches metadata
(the model name, any extra kwargs the user wanted to record) to the
function, and the Trainer reads that metadata when wiring up rollouts.
No magic runtime rewriting.

The decorated function has one signature:
    fn(state: PromptState, llm: InterceptingLLM) -> str | None

- `state` is the PromptState handed out by the environment at the start
  of each episode (or each turn, for multi-turn envs driven by user code).
- `llm` is an InterceptingLLM that records every chat call as a Step.
- The return value is the agent's final response string (for SingleTurnEnv
  this is what gets scored; for ToolEnv, this is what gets passed to
  env.step when the agent chooses to stop tool-calling). `None` may be
  returned to signal "no response" (only useful in edge cases).

The function may be sync or async. The Trainer detects and awaits async ones.

Why not a fancier decorator:
    We deliberately did not make `@agent` do runtime code rewriting, model
    preloading, or global registration. All it does is attach attributes
    the Trainer can read. This keeps the mental model simple: the
    decorated function is still a plain Python function you can call
    yourself for debugging (with a real OpenAI client, say). Magic
    decorators that change call semantics are bad for agent-readability;
    explicit metadata attachment is good.

Used by: trainer (reads `.viberl_agent_meta`), examples/*/run.py (as decorator).
Uses: stdlib only.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


@dataclass(frozen=True)
class AgentMeta:
    """Metadata attached to an @agent-decorated function.

    Read by Trainer.fit() to configure the rollout loop. The metadata
    is load-bearing — system_prompt feeds the chat
    template's first turn, max_turns is the loop bound for multi-turn
    envs, and chat_template lets users override the model's default.

    Fields:
        model: HF model id. Mandatory.
        system_prompt: optional system message text. When non-empty, the
            interceptor prepends ``{"role": "system", "content": system_prompt}``
            to user-provided messages so the model sees a consistent
            system instruction. Defaults to "" (no system message).
        max_turns: cap on the number of agent turns for multi-turn /
            tool-using envs. The Trainer copies this into the env's
            PromptState if set. Defaults to 1 (single-turn).
        chat_template: optional Jinja chat-template string. When set,
            the HFTokenizer uses this instead of the model-default
            chat template. None means "use whatever the tokenizer
            shipped with".
        extra: free-form user metadata, opaque to viberl.
    """
    model: str
    system_prompt: str = ""
    max_turns: int = 1
    chat_template: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# Public alias for anyone who wants to type-hint "a function with @agent metadata".
AgentFn = Callable[..., Any]


def agent(
    *,
    model: str,
    system_prompt: str = "",
    max_turns: int = 1,
    chat_template: str | None = None,
    **extra: Any,
) -> Callable[[F], F]:
    """Tag a function as an viberl agent.

    Args:
        model: the model id this agent is intended to be trained with.
        system_prompt: optional system message text. Plumbed
            into the interceptor as a leading ``{"role": "system"}``
            message; the chat template handles the rest.
        max_turns: maximum agent turns for multi-turn envs.
            Picked up by the Trainer when it builds PromptState.
        chat_template: optional Jinja chat-template override.
            None = use the model's bundled template.
        **extra: any additional metadata the user wants to record.

    Returns:
        A decorator. Applying it to `fn` leaves `fn` callable unchanged
        and sets `fn.viberl_agent_meta: AgentMeta`.
    """
    meta = AgentMeta(
        model=model,
        system_prompt=system_prompt,
        max_turns=max_turns,
        chat_template=chat_template,
        extra=dict(extra),
    )

    def decorate(fn: F) -> F:
        fn.viberl_agent_meta = meta  # type: ignore[attr-defined]
        return fn

    return decorate


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Any:
    """Decorator that turns a Python function into a registered tool.

    Equivalent to constructing ``ToolDef.from_function(fn)`` and
    storing it on the function; the decorated function still works as
    a plain Python callable. Cleaner than the constructor form when
    declaring a small library of tools because the call site stays
    one line.

    Usage:
        @tool
        def calculator(expr: str) -> str:
            '''Evaluate a Python arithmetic expression.'''
            return str(eval(expr))

        # The ToolDef is reachable via:
        calculator.viberl_tool_def         # ToolDef instance

        # Or rename / re-document at decoration time:
        @tool(name="calc", description="Math.")
        def _math(x: int) -> int:
            return x

    The function's signature + docstring are read once at decoration
    time. Rebuilding (e.g., after monkey-patching the function) means
    re-decorating.
    """
    from viberl.core.types import ToolDef

    def decorate(f: Callable[..., Any]) -> Callable[..., Any]:
        td = ToolDef.from_function(f, name=name, description=description)
        f.viberl_tool_def = td  # type: ignore[attr-defined]
        return f

    if fn is None:
        # Called as @tool(name=..., description=...) — return decorator.
        return decorate
    # Called as @tool (bare) — fn is the function.
    return decorate(fn)


def get_agent_meta(fn: Callable[..., Any]) -> AgentMeta:
    """Retrieve the AgentMeta from a decorated function, or raise a clear error.

    Used by the Trainer.
    """
    meta = getattr(fn, "viberl_agent_meta", None)
    if meta is None:
        raise ValueError(
            f"Function {fn!r} was not decorated with @agent(...). "
            f"Wrap it like:\n"
            f"    from viberl.agent import agent\n"
            f"    @agent(model='your-model-id')\n"
            f"    def {fn.__name__}(state, llm): ...\n"
            f"The Trainer needs the @agent metadata to know which model to "
            f"train and how to wire the rollout loop."
        )
    return meta
