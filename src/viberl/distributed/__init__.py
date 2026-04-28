"""
viberl.distributed — Ray-based multi-node orchestration.

The default ``viberl.Trainer`` is a single-process orchestrator. This module
adds an alternative entry point, ``RayTrainer``, that scales rollout
collection across many machines via Ray.

Architecture (Phase A):

    ┌──── Driver (head node, this process) ────┐
    │   - holds TrajectoryBuffer + JsonlLogger │
    │   - drives the for-step training loop    │
    └────┬───────────┬─────────────────┬───────┘
         │           │                 │
         ▼           ▼                 ▼
    ┌──────────┐  ┌─────────────┐  ┌───────────────┐
    │ Inference│  │  Training   │  │   Rollout     │
    │ Actor x N│  │  Actor (1)  │  │   Actor x K   │
    │ (vLLM/   │  │  (FSDP2/    │  │  (runs user's │
    │  SGLang/ │  │   Mock)     │  │   agent_fn)   │
    │  Mock)   │  │             │  │               │
    └──────────┘  └─────────────┘  └───────────────┘

Constraints intentionally accepted in Phase A:

  - **One** training actor (single-rank inside it). Multi-rank training
    that spans Ray actors via NCCL PG bootstrap is Phase B.
  - Weight sync rides on Ray's object store (plasma): same-node zero-copy,
    cross-node TCP. ``bucketed_nccl`` for direct NCCL stays a stub. For
    the typical ≤7B-param Phase-A model this is acceptable.
  - No automatic actor restart / fault tolerance. An actor crash crashes
    the run; you read the Ray traceback and restart.

What this module IS:

  A clean, testable Ray entry point that lets BFCL (and any other env)
  fan rollouts out across machines while training stays single-rank. The
  user's ``@agent`` function is unchanged — it runs inside a rollout
  actor, talks to a ``RayInterceptingLLM`` whose ``chat()`` dispatches via
  ``ray.get`` instead of asyncio.

Public API:
    >>> from viberl.distributed import RayTrainer
    >>> RayTrainer(config).fit(agent_fn, env_factory=BFCLEnv, num_steps=100)

Used by: viberl.cli (``viberl train-ray``); user run scripts.
Uses: ray (optional dep), viberl.core, viberl.training, viberl.inference.
"""
from __future__ import annotations

from viberl.distributed.runner import RayTrainer

__all__ = ["RayTrainer"]
