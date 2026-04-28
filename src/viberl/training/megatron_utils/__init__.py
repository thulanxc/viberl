"""
viberl.training.megatron_utils — helpers for the Megatron-Core backend.

This subpackage exists to keep ``viberl/training/megatron.py`` focused on
the TrainingBackend Protocol implementation. Each module here is a
self-contained piece that the main backend composes.

Layout:
    parallel.py    — distributed init + Megatron parallel-state setup
    tp_gather.py   — TP-aware logprob gather + parameter all-gather
    hf_convert.py  — HF ↔ Megatron weight conversion (delegates to mbridge)
    loss_wrap.py   — wrap unified_pg_loss for Megatron's per-microbatch callback

All modules import ``megatron`` / ``mbridge`` lazily so the package can be
imported (and partially type-checked) even on machines without the deps.
Any function that actually needs Megatron raises a clear error pointing
at the install command.
"""
from __future__ import annotations
