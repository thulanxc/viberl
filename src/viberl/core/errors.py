"""
viberl.core.errors — exception hierarchy.

Purpose: every viberl error subclasses ViberlError. Error messages are
teachers — they say (a) what happened, (b) why it's wrong, (c) how to fix.

Used by: everything.
Uses: stdlib only.
"""
from __future__ import annotations


class ViberlError(Exception):
    """Base for all viberl errors.

    Prefer narrow subclasses where they exist. Raise ViberlError directly
    only when no subclass fits, and always include a hint pointing at the
    contract or docstring that was violated.

    Example:
        raise ViberlError(
            "Config.num_gpus (0) must be >= 1. "
            "Set it in your yaml or via --num-gpus."
        )
    """


class ConfigError(ViberlError):
    """Configuration is invalid or self-inconsistent."""


class SchemaError(ViberlError):
    """A Step / Trajectory / Episode violates a shape invariant.

    See src/viberl/core/types.py for the canonical invariants.
    """


class StaleWeightError(ViberlError):
    """Operation rejected because weights are older than the retired floor.

    Trigger: TrajectoryBuffer.push with a Step.model_version that is older
    than the buffer's configured max-staleness floor.
    """


class InferenceServerError(ViberlError):
    """An inference server returned an invalid result or failed mid-call."""


class EnvError(ViberlError):
    """An environment misbehaved (bad action, bad reward, etc.)."""


class BackendError(ViberlError):
    """A training backend failed (FSDP2, Megatron, ...)."""


class TrainerShutdownTimeout(ViberlError):
    """Shutdown of a trainer-managed coroutine exceeded its timeout.

    Raised by ``Trainer._run_coro`` when the background-loop coroutine
    (typically an InferenceServer / Backend / Env shutdown) does not
    return within the deadline. The caller can decide whether to log
    and continue (best-effort cleanup) or re-raise (strict shutdown).

    Previously this case silently returned ``None`` and only logged a
    warning — masking hung shutdowns from the caller. Surfacing it as
    an explicit error type lets users assert on it in tests and lets
    Ray actor shutdown distinguish "timed out" from "no event loop".
    """

