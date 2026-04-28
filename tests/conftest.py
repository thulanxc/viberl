"""
tests/conftest.py — pytest shared fixtures and markers.

Markers:
    @pytest.mark.gpu — requires a CUDA GPU; skipped unless RUN_GPU=1.
    @pytest.mark.slow — takes several seconds; skipped unless RUN_SLOW=1.

Why env-variable opt-ins rather than pytest CLI flags: agents running tests
programmatically find env vars easier to set and harder to forget than
`pytest --run-gpu` CLI flags.
"""
from __future__ import annotations

import os

# IMPORTANT: must run BEFORE any `import ray` anywhere in the test session.
# Ray 2.50+ reads RAY_ENABLE_UV_RUN_RUNTIME_ENV at *module import time* (it's
# stored as a module constant in ray._private.ray_constants). When that
# constant is True (the default) AND the driver is running under `uv run`,
# Ray spawns workers via `uv run` with a cwd inside Ray's session dir. uv
# then can't find the project's pyproject.toml from that cwd, picks a
# fallback Python without `ray` installed, and the worker crashes with
# `ModuleNotFoundError: No module named 'ray'`. The raylet retries 5x
# before giving up — burning ~6 minutes per test. Setting this env var to
# "0" here, before any test module triggers `import ray`, makes Ray fall
# back to spawning workers via `sys.executable` directly, which is the
# venv's Python and has `ray` installed. No-op for non-uv contexts.
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import pytest  # noqa: E402  — must come after the env-var setdefault


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: requires a CUDA GPU")
    config.addinivalue_line("markers", "slow: slow test (>1s); opt in via RUN_SLOW=1")


def pytest_collection_modifyitems(config, items):
    run_gpu = os.environ.get("RUN_GPU") == "1"
    run_slow = os.environ.get("RUN_SLOW") == "1"
    skip_gpu = pytest.mark.skip(reason="needs RUN_GPU=1")
    skip_slow = pytest.mark.skip(reason="needs RUN_SLOW=1")
    for item in items:
        if "gpu" in item.keywords and not run_gpu:
            item.add_marker(skip_gpu)
        if "slow" in item.keywords and not run_slow:
            item.add_marker(skip_slow)
