"""
viberl.agent — user-facing SDK for writing agents.

The `@agent` decorator (in `sdk.py`) tags a user function as the "agent"
that the Trainer should drive during rollout. The InterceptingLLM (in
`interceptor.py`) is what the decorated function receives as its `llm`
argument — a sync-style client that internally dispatches to the
InferenceServer and records every call as a Step.
"""
from viberl.agent.interceptor import ChatResponse, InterceptingLLM
from viberl.agent.sdk import AgentFn, agent, tool

__all__ = ["AgentFn", "ChatResponse", "InterceptingLLM", "agent", "tool"]
