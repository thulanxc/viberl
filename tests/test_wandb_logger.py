"""
tests/test_wandb_logger.py — JsonlLogger + W&B integration unit tests.

All tests use ``wandb_mode="disabled"`` so no network call ever fires.
The W&B-specific behaviours we cover:

- Default-on wandb (``wandb_enabled=True`` by default).
- ``wandb_mode="disabled"`` short-circuits before ``wandb.init`` so a
  missing login / no network never crashes.
- Secret redaction (``wandb_api_key`` and friends never reach the
  config block).
- Monotonic step guard for resume.
- Rank-0 gate (non-rank-0 starts/closes are no-ops).
- ``log_generations`` builds an accumulating list of rows.
- ``state_dict`` / ``load_state_dict`` round-trip the monotonic step.

These tests do NOT require a real W&B account; we either mock the
``wandb`` module entirely or use ``wandb_mode="disabled"`` which makes
``_init_wandb`` exit early without calling ``wandb.init``.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from unittest.mock import MagicMock, patch


def _config(tmp_path: Path, **overrides):
    from viberl.core.config import ObservabilityConfig
    base = {
        "run_name": "unit-test",
        "output_dir": str(tmp_path),
        "wandb_enabled": True,
        "wandb_mode": "disabled",  # short-circuit before wandb.init
    }
    base.update(overrides)
    return ObservabilityConfig(**base)


# ---------- defaults ------------------------------------------------------

def test_wandb_enabled_is_default_true() -> None:
    """Per the user's brief: wandb is on out of the box."""
    from viberl.core.config import ObservabilityConfig
    cfg = ObservabilityConfig()
    assert cfg.wandb_enabled is True
    assert cfg.wandb_mode == "online"
    assert cfg.wandb_project == "viberl"


# ---------- mode='disabled' short-circuits --------------------------------

def test_disabled_mode_skips_wandb_init(tmp_path: Path) -> None:
    """``wandb_mode='disabled'`` must NOT call ``wandb.init`` (avoids the
    side effect of building a run object that just no-ops every log)."""
    from viberl.observability.logger import JsonlLogger
    cfg = _config(tmp_path, wandb_mode="disabled")
    log = JsonlLogger(cfg, console=False)
    with patch("viberl.observability.logger.logger.warning"):
        log.start(run_config={"hello": "world"})
    assert log._wandb_run is None  # noqa: SLF001 — internal-state check
    log.close()


# ---------- missing wandb falls back gracefully ---------------------------

def test_missing_wandb_falls_back_to_jsonl(tmp_path: Path) -> None:
    """If ``import wandb`` fails inside ``_init_wandb``, training must
    NOT crash — we drop back to JSONL-only with a single warning.

    Implementation: stash a sentinel in ``sys.modules`` so the
    ``import wandb`` line raises ImportError, without disturbing any
    other import. ``__import__``-level patching has a habit of
    cascading into unrelated modules and is best avoided.
    """
    import sys
    from viberl.observability.logger import JsonlLogger
    cfg = _config(tmp_path, wandb_mode="online")  # exercise the init path
    log = JsonlLogger(cfg, console=False)

    saved = sys.modules.pop("wandb", None)
    sys.modules["wandb"] = None  # any import access raises ImportError
    try:
        log.start(run_config={})
    finally:
        # Restore.
        if saved is not None:
            sys.modules["wandb"] = saved
        else:
            sys.modules.pop("wandb", None)

    assert log._wandb_run is None  # noqa: SLF001
    # JSONL should still be open and writable.
    log.log(0, {"a": 1.0})
    log.close()
    metrics_file = tmp_path / "unit-test" / "metrics.jsonl"
    assert metrics_file.exists()
    assert "\"a\": 1.0" in metrics_file.read_text()


# ---------- secret redaction ---------------------------------------------

def test_redact_secrets_strips_known_secret_keys() -> None:
    from viberl.observability.logger import _redact_secrets
    cfg = {
        "model": {"name": "Qwen/Qwen2.5-0.5B-Instruct"},
        "wandb_api_key": "sk_live_DO_NOT_LOG",
        "hf_token": "hf_xxxxxxxxxxxx",
        "nested": {"openai_api_key": "leak"},
        "list_with_secrets": [{"my_secret": "shh"}, {"safe": 1}],
        "regular_field": 42,
    }
    out = _redact_secrets(cfg)
    assert out["wandb_api_key"] == "<redacted>"
    assert out["hf_token"] == "<redacted>"
    assert out["nested"]["openai_api_key"] == "<redacted>"
    assert out["list_with_secrets"][0]["my_secret"] == "<redacted>"
    assert out["list_with_secrets"][1]["safe"] == 1
    assert out["regular_field"] == 42
    assert out["model"] == {"name": "Qwen/Qwen2.5-0.5B-Instruct"}


def test_redact_secrets_recognises_suffix_patterns() -> None:
    from viberl.observability.logger import _redact_secrets
    cfg = {
        "some_token": "x",
        "service_secret": "y",
        "user_password": "z",
        "model_key": "ALSO_A_SECRET",  # ends in _key
        "endpoint_url": "ok",          # not secret
    }
    out = _redact_secrets(cfg)
    for key in ("some_token", "service_secret", "user_password", "model_key"):
        assert out[key] == "<redacted>", f"{key} should be redacted"
    assert out["endpoint_url"] == "ok"


# ---------- monotonic step ----------------------------------------------

def test_monotonic_step_guard_prevents_replay(tmp_path: Path) -> None:
    """A resumed run that tries to log step 5 after wandb already saw
    step 8 must be remapped to step 9 (max + 1) so wandb doesn't drop
    the call. We exercise this via a fake wandb run."""
    from viberl.observability.logger import JsonlLogger
    cfg = _config(tmp_path)
    log = JsonlLogger(cfg, console=False)
    log.start()
    fake_run = MagicMock()
    log._wandb_run = fake_run  # noqa: SLF001
    log._wandb = MagicMock()    # noqa: SLF001
    # First call: step 5.
    log._wandb_log(5, {"loss": 0.1})  # noqa: SLF001
    # Second call: step 5 again (replay). Should map to step 6.
    log._wandb_log(5, {"loss": 0.05})  # noqa: SLF001
    # Third call: step 3 (fully out of order). Should map to step 7.
    log._wandb_log(3, {"loss": 0.02})  # noqa: SLF001
    log.close()
    assert fake_run.log.call_count == 3
    steps_used = [call.kwargs["step"] for call in fake_run.log.call_args_list]
    assert steps_used == [5, 6, 7]


# ---------- internal-key filtering --------------------------------------

def test_count_suffix_keys_are_stripped(tmp_path: Path) -> None:
    """Keys ending in ``__count`` are internal accounting (AReaL
    pattern) — they must not be sent to wandb."""
    from viberl.observability.logger import JsonlLogger
    cfg = _config(tmp_path)
    log = JsonlLogger(cfg, console=False)
    log.start()
    fake_run = MagicMock()
    log._wandb_run = fake_run  # noqa: SLF001
    log._wandb = MagicMock()    # noqa: SLF001
    log._wandb_log(0, {"reward": 1.0, "reward__count": 64.0})  # noqa: SLF001
    log.close()
    sent = fake_run.log.call_args_list[0].args[0]
    assert "reward" in sent
    assert "reward__count" not in sent


# ---------- rank gating --------------------------------------------------

def test_non_rank0_logger_is_noop(tmp_path: Path) -> None:
    """Other ranks under torch.distributed must NOT touch the file
    system. We patch ``_is_logging_rank`` directly because patching
    ``sys.modules['torch.distributed']`` doesn't catch already-cached
    imports inside the logger module.
    """
    from viberl.observability.logger import JsonlLogger
    cfg = _config(tmp_path)
    log = JsonlLogger(cfg, console=False)

    with patch.object(JsonlLogger, "_is_logging_rank", return_value=False):
        log.start()
        log.log(0, {"a": 1.0})
        log.log(1, {"b": 2.0})
        log.close()

    # No file should have been created.
    metrics_path = tmp_path / "unit-test" / "metrics.jsonl"
    assert not metrics_path.exists()


def test_rank0_logger_writes_jsonl(tmp_path: Path) -> None:
    from viberl.observability.logger import JsonlLogger
    cfg = _config(tmp_path)
    log = JsonlLogger(cfg, console=False)
    log.start()
    log.log(0, {"a": 1.0})
    log.log(1, {"b": 2.0})
    log.close()
    metrics_path = tmp_path / "unit-test" / "metrics.jsonl"
    assert metrics_path.exists()
    lines = metrics_path.read_text().strip().splitlines()
    assert len(lines) == 2


# ---------- log_generations ---------------------------------------------

def test_log_generations_disabled_by_default(tmp_path: Path) -> None:
    from viberl.observability.logger import JsonlLogger
    cfg = _config(tmp_path)  # wandb_log_generations defaults to False
    log = JsonlLogger(cfg, console=False)
    log.start()
    fake_run = MagicMock()
    log._wandb_run = fake_run  # noqa: SLF001
    log._wandb = MagicMock()    # noqa: SLF001
    log.log_generations(0, [{"prompt": "p", "response": "r", "reward": 1.0}])
    log.close()
    fake_run.log.assert_not_called()


def test_log_generations_accumulates_rows(tmp_path: Path) -> None:
    from viberl.observability.logger import JsonlLogger
    cfg = _config(tmp_path, wandb_log_generations=True, wandb_log_generations_n=2)
    log = JsonlLogger(cfg, console=False)
    log.start()
    fake_run = MagicMock()
    fake_table_cls = MagicMock()
    fake_wandb = MagicMock()
    fake_wandb.Table = fake_table_cls
    log._wandb_run = fake_run  # noqa: SLF001
    log._wandb = fake_wandb     # noqa: SLF001

    log.log_generations(0, [
        {"prompt": "a", "response": "1", "reward": 1.0, "version": "v0"},
        {"prompt": "b", "response": "2", "reward": 0.0, "version": "v0"},
    ])
    log.log_generations(1, [
        {"prompt": "c", "response": "3", "reward": 1.0, "version": "v1"},
    ])
    log.close()

    # Two log calls (one per log_generations invocation).
    assert fake_run.log.call_count == 2
    # Second invocation should pass a Table whose data includes all
    # rows so far (verl pattern — accumulating table).
    second_call_data = fake_table_cls.call_args_list[1].kwargs["data"]
    assert len(second_call_data) == 3  # 2 + 1


# ---------- state_dict round trip ---------------------------------------

def test_state_dict_roundtrip(tmp_path: Path) -> None:
    from viberl.observability.logger import JsonlLogger
    cfg = _config(tmp_path)
    log = JsonlLogger(cfg, console=False)
    log.start()
    fake_run = MagicMock()
    log._wandb_run = fake_run  # noqa: SLF001
    log._wandb = MagicMock()    # noqa: SLF001
    log._wandb_log(42, {"a": 1.0})  # noqa: SLF001
    state = log.state_dict()
    log.close()

    log2 = JsonlLogger(cfg, console=False)
    log2.load_state_dict(state)
    assert log2._last_logged_step == 42  # noqa: SLF001
    log2.start()
    fake_run2 = MagicMock()
    log2._wandb_run = fake_run2  # noqa: SLF001
    log2._wandb = MagicMock()     # noqa: SLF001
    # New log at step 10 — should be remapped to 43 (max + 1).
    log2._wandb_log(10, {"a": 0.5})  # noqa: SLF001
    log2.close()
    sent_step = fake_run2.log.call_args_list[0].kwargs["step"]
    assert sent_step == 43


# ---------- version info -------------------------------------------------

def test_version_info_includes_viberl_version() -> None:
    from viberl.observability.logger import _get_version_info
    info = _get_version_info()
    assert "viberl" in info
    # git_* keys may or may not be present depending on whether the
    # repo is a git checkout — just check the structure.
    assert isinstance(info, dict)
