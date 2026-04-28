"""
viberl — Agentic RL training framework.

Public API. Deeper imports from viberl.core, viberl.env, viberl.training, ... are stable.

Example:
    from viberl import Trainer, agent
    from viberl.env import GSM8KEnv

    @agent(model="Qwen/Qwen2.5-7B-Instruct")
    def solver(state, llm):
        return llm.chat(state.question)

    Trainer(config).fit(solver, env=GSM8KEnv())
"""
from viberl.agent.sdk import agent, tool
from viberl.core.config import ViberlConfig, LossConfig, TrainingConfig
from viberl.core.errors import ViberlError
from viberl.core.types import (
    EnvReturn,
    Episode,
    Step,
    ToolCall,
    ToolDef,
    Trajectory,
)
from viberl.trainer import Trainer

# Single source of truth: read the installed package metadata so the
# pyproject ``version`` field is authoritative. Falls back to a
# build-time constant only when ``importlib.metadata`` can't find the
# distribution (editable install during local dev usually works).
try:
    from importlib.metadata import PackageNotFoundError, version as _pkg_version
    try:
        __version__ = _pkg_version("viberl")
    except PackageNotFoundError:
        __version__ = "0.0.0+unknown"
except ImportError:  # pragma: no cover — Python <3.8
    __version__ = "0.0.0+unknown"

__all__ = [
    "ViberlConfig",
    "ViberlError",
    "EnvReturn",
    "Episode",
    "LossConfig",
    "Step",
    "ToolCall",
    "ToolDef",
    "Trainer",
    "TrainingConfig",
    "Trajectory",
    "__version__",
    "agent",
    "tool",
]
