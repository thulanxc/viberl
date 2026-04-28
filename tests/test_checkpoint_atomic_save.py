"""
tests/test_checkpoint_atomic_save.py — atomic save + RNG capture + schema check.

These tests exercise FSDP2Backend's save/load checkpoint plumbing without
actually loading a HF model — we synthesize a tiny torch module + AdamW
optimizer and bind them onto a backend skeleton via attribute assignment.
That keeps the tests CPU-only and fast.

Bugs addressed:
  - A3: schema_version mismatch must fail-closed (no silent partial load).
  - E5: save must be atomic (no half-written file at the target path).
  - I2: numpy + python RNG must round-trip.
"""
from __future__ import annotations

import asyncio
import os
import random as _random
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _make_backend_skeleton(tmp_path):
    """Build a minimal FSDP2Backend-shaped object whose save/load checkpoint
    methods we can drive directly. Avoids the heavy AutoModelForCausalLM
    load path, which the unit test doesn't need."""
    from viberl.training.fsdp2 import FSDP2Backend

    # Bypass __init__ — it requires loading an HF model. We patch the
    # bare minimum the save/load methods touch.
    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend._model = torch.nn.Linear(8, 4)
    backend._optimizer = torch.optim.AdamW(backend._model.parameters(), lr=1e-4)
    backend._step_count = 7
    backend._device = torch.device("cpu")
    backend._is_distributed = False
    return backend


def test_save_checkpoint_writes_atomically(tmp_path) -> None:
    backend = _make_backend_skeleton(tmp_path)
    path = str(tmp_path / "ckpt.pt")
    asyncio.run(backend.save_checkpoint(path))
    # The destination exists and the .tmp shadow does NOT.
    assert os.path.exists(path)
    assert not os.path.exists(path + ".tmp")


def test_save_checkpoint_captures_numpy_and_python_rng(tmp_path) -> None:
    backend = _make_backend_skeleton(tmp_path)
    path = str(tmp_path / "ckpt.pt")
    asyncio.run(backend.save_checkpoint(path))

    blob = torch.load(path, map_location="cpu", weights_only=False)
    assert "numpy_rng_state" in blob
    assert "python_rng_state" in blob
    assert "schema_version" in blob
    assert blob["schema_version"] == 1


def test_load_checkpoint_round_trip_restores_step_count_and_rng(tmp_path) -> None:
    backend = _make_backend_skeleton(tmp_path)
    path = str(tmp_path / "ckpt.pt")

    # Set deterministic numpy + python RNG, save, mutate, then load and
    # verify the RNG state was restored.
    _random.seed(123)
    np.random.seed(123)
    py_before = _random.getstate()
    np_before = np.random.get_state()
    asyncio.run(backend.save_checkpoint(path))

    # Perturb the RNG and step_count.
    _random.seed(999)
    np.random.seed(999)
    backend._step_count = 0

    asyncio.run(backend.load_checkpoint(path))
    assert backend._step_count == 7
    # numpy / python RNG state restored.
    assert _random.getstate() == py_before
    assert np.random.get_state()[0] == np_before[0]
    assert (np.random.get_state()[1] == np_before[1]).all()


def test_load_checkpoint_rejects_unknown_schema_version(tmp_path) -> None:
    """A3: by default load fails closed on unknown schema."""
    from viberl.core.errors import BackendError

    backend = _make_backend_skeleton(tmp_path)
    path = str(tmp_path / "future.pt")
    # Hand-craft a checkpoint with a schema we don't understand.
    torch.save({"schema_version": 99, "step_count": 1}, path)

    with pytest.raises(BackendError, match="schema_version"):
        asyncio.run(backend.load_checkpoint(path))


def test_load_checkpoint_force_load_incompatible_overrides(tmp_path) -> None:
    """force_load_incompatible=True bypasses the schema check (with a warning)."""
    backend = _make_backend_skeleton(tmp_path)
    path = str(tmp_path / "future.pt")
    torch.save({"schema_version": 99, "step_count": 13}, path)

    asyncio.run(backend.load_checkpoint(path, force_load_incompatible=True))
    assert backend._step_count == 13


def test_load_checkpoint_missing_schema_version_rejected(tmp_path) -> None:
    """A pre-schema or hand-crafted checkpoint without ``schema_version``
    is treated as version 0 → rejected by default."""
    from viberl.core.errors import BackendError

    backend = _make_backend_skeleton(tmp_path)
    path = str(tmp_path / "no_schema.pt")
    torch.save({"step_count": 5}, path)

    with pytest.raises(BackendError, match="schema_version"):
        asyncio.run(backend.load_checkpoint(path))


def test_load_checkpoint_missing_file_raises_clearly(tmp_path) -> None:
    from viberl.core.errors import BackendError

    backend = _make_backend_skeleton(tmp_path)
    with pytest.raises(BackendError, match="does not exist"):
        asyncio.run(backend.load_checkpoint(str(tmp_path / "no_such.pt")))
