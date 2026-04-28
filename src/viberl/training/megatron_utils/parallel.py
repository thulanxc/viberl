"""
viberl.training.megatron_utils.parallel — distributed + Megatron parallel-state init.

Mirrors the order verl / slime / AReaL all use (``"tp-cp-ep-dp-pp"``) and
the seed-after-init / before-model-build ordering that Megatron requires
for deterministic dropout + weight init across TP ranks.

Used by: viberl.training.megatron.MegatronBackend.__init__.
Uses: torch.distributed, megatron.core.parallel_state, megatron.core.tensor_parallel.

Why this is its own file:
    - The init is delicate (seed ordering, env-var handshake, idempotency
      across multiple engines in one process).
    - Tests want to assert the init was called with the right args
      without instantiating the full backend.
    - Other helpers (``hf_convert``, ``tp_gather``) read parallel_state
      after init; isolating the init makes the dependency direction
      obvious.
"""
from __future__ import annotations

import logging
import os
from datetime import timedelta

from viberl.core.errors import BackendError

logger = logging.getLogger(__name__)


def require_megatron():
    """Lazy-import Megatron-Core and re-raise as BackendError on failure.

    Returns the ``megatron.core`` module object so callers can reach
    sub-modules without re-importing. Doing the import lazily keeps
    ``import viberl.training.megatron_utils.parallel`` cheap and
    importable on machines without megatron-core (CI, Mac dev boxes).
    """
    try:
        import megatron.core  # type: ignore[import-untyped]
        return megatron.core
    except ImportError as exc:
        raise BackendError(
            "megatron-core is not installed. Install the megatron extra:\n\n"
            "    pip install -e \".[megatron]\"\n\n"
            "Megatron-Core is a heavyweight dep (CUDA + transformer-engine "
            "compiled wheels) and is therefore optional. For pure-FSDP2 "
            "training set TrainingConfig.backend='fsdp2'."
        ) from exc


def init_distributed_if_needed(timeout_minutes: int = 30) -> None:
    """Bring up ``torch.distributed`` if a previous call hasn't already.

    Does nothing if ``torch.distributed`` reports it's already
    initialized — important because multiple engines (actor + ref +
    critic) in the same process share one global group.

    Reads ``MASTER_ADDR``, ``MASTER_PORT``, ``WORLD_SIZE``, ``RANK``,
    ``LOCAL_RANK`` from the environment (set by ``torchrun`` or Ray's
    ``setup_torch_distributed``). On single-rank dev boxes without any
    of these set, falls back to a localhost group-of-1 so unit tests
    can construct the backend without spawning torchrun.

    AReaL's ``engine.py:188-193`` flags an important constraint we
    inherit: do **not** pass ``device_id=`` to ``init_process_group``.
    The NCCL weight-update group built later in the run breaks if you
    do, because Megatron creates its own per-PP-rank communicators on
    the assumption that the global group is device-agnostic.
    """
    import torch
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return

    # Single-rank fallback: synthesize the env vars so init_process_group
    # works without torchrun. This is the path tests + non-distributed
    # smoke runs take.
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")

    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(
        backend=backend,
        timeout=timedelta(minutes=timeout_minutes),
    )


def init_megatron_parallel(
    *,
    tensor_model_parallel_size: int = 1,
    pipeline_model_parallel_size: int = 1,
    context_parallel_size: int = 1,
    expert_model_parallel_size: int = 1,
    seed: int = 42,
) -> None:
    """Initialize Megatron's parallel state and seed the TP RNG.

    Idempotent: a second call is a no-op when ``parallel_state`` is
    already initialized. Single-process actors that build multiple
    engines (actor + ref + critic) rely on this — only the first call
    actually allocates NCCL groups.

    Order matters:
        1. ``torch.distributed.init_process_group`` (done by
           ``init_distributed_if_needed`` upstream).
        2. ``parallel_state.initialize_model_parallel(...)``.
        3. ``tensor_parallel.model_parallel_cuda_manual_seed(seed)``.
    Step 3 must come AFTER step 2 (it reads the TP rank Megatron just
    set) and BEFORE any model construction (or dropout / weight init
    differs across TP ranks → silent training divergence). verl
    ``transformer_impl.py:88`` enforces the same ordering, slime
    ``initialize.py:23`` notes it explicitly.

    The ``order='tp-cp-ep-dp-pp'`` is hardcoded — all three reference
    frameworks (verl, slime, AReaL) use this exact ordering and
    deviating produces silently wrong NCCL group layouts.
    """
    mcore = require_megatron()
    mpu = mcore.parallel_state
    tensor_parallel = mcore.tensor_parallel

    if mpu.is_initialized():
        # Multiple engines in same process: reuse the existing groups.
        # The ``# TODO: set different parallelism for actor, critic, ref``
        # comment in verl's transformer_impl.py:128 documents the limit
        # — different parallelism per engine requires separate processes.
        logger.info(
            "init_megatron_parallel: parallel_state already initialized; "
            "reusing existing TP=%d/PP=%d groups.",
            mpu.get_tensor_model_parallel_world_size(),
            mpu.get_pipeline_model_parallel_world_size(),
        )
        return

    mpu.initialize_model_parallel(
        tensor_model_parallel_size=tensor_model_parallel_size,
        pipeline_model_parallel_size=pipeline_model_parallel_size,
        context_parallel_size=context_parallel_size,
        expert_model_parallel_size=expert_model_parallel_size,
        order="tp-cp-ep-dp-pp",
    )
    tensor_parallel.model_parallel_cuda_manual_seed(seed)
    logger.info(
        "init_megatron_parallel: TP=%d PP=%d CP=%d EP=%d (DP derived from world_size).",
        tensor_model_parallel_size,
        pipeline_model_parallel_size,
        context_parallel_size,
        expert_model_parallel_size,
    )


def is_pipeline_last_stage() -> bool:
    """Whether the current rank is the last PP stage (``ignore_virtual=True``).

    For PP=1 always True. Wrapped here so callers don't directly import
    Megatron's parallel_state in dozens of places.

    verl uses ``is_pipeline_last_stage(ignore_virtual=True)`` everywhere;
    we follow the same convention. Without ``ignore_virtual=True`` you
    get the VPP "last stage", which can produce surprising metric
    averaging when VPP > 1.
    """
    mcore = require_megatron()
    return mcore.parallel_state.is_pipeline_last_stage(ignore_virtual=True)


def get_data_parallel_group():
    """Return the DP process group (with CP folded in)."""
    mcore = require_megatron()
    return mcore.parallel_state.get_data_parallel_group(with_context_parallel=True)


def get_tensor_model_parallel_group():
    mcore = require_megatron()
    return mcore.parallel_state.get_tensor_model_parallel_group()


def get_tensor_model_parallel_rank() -> int:
    mcore = require_megatron()
    return mcore.parallel_state.get_tensor_model_parallel_rank()


def get_tensor_model_parallel_world_size() -> int:
    mcore = require_megatron()
    return mcore.parallel_state.get_tensor_model_parallel_world_size()


def destroy_megatron_parallel() -> None:
    """Tear down Megatron parallel state. Idempotent.

    Symmetric counterpart of ``init_megatron_parallel``. Tests use this
    to reset between runs; production runs typically don't need it
    (process exits and OS cleans up).
    """
    mcore = require_megatron()
    if mcore.parallel_state.is_initialized():
        mcore.parallel_state.destroy_model_parallel()
