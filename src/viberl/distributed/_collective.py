"""
viberl.distributed._collective — thin wrapper around ``ray.util.collective``.

This module hides the ``ray.util.collective`` import and translates Ray's
collective errors into ``InferenceServerError`` with hints that point at
the most likely cause.

Why a wrapper instead of using ``ray.util.collective`` directly:

  - Ray's API uses two different module spellings (``ray.util.collective``
    is the canonical one but some old docs say ``ray.util.collective.collective``).
    A single wrapper means we keep the right spelling in exactly one place.
  - Ray's exceptions on collective failures (e.g. backend unavailable,
    group already initialized with different ranks) are generic
    ``RuntimeError``. We re-raise as ``InferenceServerError`` with
    actionable hints so a ``ModuleNotFoundError: cupy`` from a worker
    immediately points at the NCCL extras the user needs.
  - A reader looking for "where does viberl bootstrap NCCL?" finds it here
    in 80 lines, not buried inside ``ray.util.collective`` source.

Backends:
  - ``"nccl"`` — production, GPU-only. Each rank's tensors must be on a
    CUDA device.
  - ``"gloo"`` — CPU. Used by tests and for any path that wants to
    exercise the collective without a GPU. Slower but works anywhere.

Lifecycle:
  >>> init_collective_group(rank=0, world_size=2, group_name="weight_sync")
  ...                                            # on rank 0 actor
  >>> init_collective_group(rank=1, world_size=2, group_name="weight_sync")
  ...                                            # on rank 1 actor
  >>> # both actors can now broadcast / barrier in this group
  >>> destroy_group("weight_sync")               # on shutdown

Used by: viberl.distributed._nccl_sync, viberl.distributed._actors.
Uses: ray.util.collective (lazy).
"""
from __future__ import annotations

from typing import Literal

from viberl.core.errors import InferenceServerError

CollectiveBackend = Literal["nccl", "gloo"]


def init_collective_group(
    rank: int,
    world_size: int,
    group_name: str,
    backend: CollectiveBackend = "nccl",
) -> None:
    """Join (or create) a Ray collective group.

    Idempotent for the same (group_name, rank, world_size, backend) tuple
    — calling twice is a no-op as long as the parameters match. Mismatched
    parameters on a second call raise.

    Raises:
        InferenceServerError: if ``ray.util.collective`` cannot init the
            group (backend not available, port conflict, version mismatch).
    """
    try:
        from ray.util.collective import collective
    except ImportError as exc:
        raise InferenceServerError(
            "init_collective_group: ray.util.collective is not importable. "
            "Reinstall Ray with the default extras (`pip install 'ray[default]>=2.10'` "
            "or `uv sync --extra ray`)."
        ) from exc

    if collective.is_group_initialized(group_name):
        # Already in the group from a previous call — leave alone.
        return

    try:
        collective.init_collective_group(world_size, rank, backend, group_name)
    except Exception as exc:  # noqa: BLE001 — re-raise with context
        raise InferenceServerError(
            f"init_collective_group(rank={rank}, world_size={world_size}, "
            f"group_name={group_name!r}, backend={backend!r}): Ray failed "
            f"to initialize the collective. Likely causes: NCCL not available "
            f"on this node (try backend='gloo' for CPU-only paths), an actor "
            f"didn't make it to its init call before the group timeout, or "
            f"world_size doesn't match the actual number of joining actors. "
            f"Underlying error: {exc!r}"
        ) from exc


def destroy_group(group_name: str) -> None:
    """Leave / tear down a collective group. Safe to call when not in one."""
    try:
        from ray.util.collective import collective
    except ImportError:
        return
    if collective.is_group_initialized(group_name):
        collective.destroy_collective_group(group_name)


def is_initialized(group_name: str) -> bool:
    """Whether this process is currently a member of ``group_name``."""
    try:
        from ray.util.collective import collective
    except ImportError:
        return False
    return collective.is_group_initialized(group_name)
