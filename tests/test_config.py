"""
tests/test_config.py — verify Pydantic config behavior.

Locks down three properties:
1. `extra="forbid"` rejects typo'd keys (the whole reason we use it).
2. Literal discriminators refuse unknown values with a clear message.
3. Yaml roundtrip preserves semantics.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from viberl.core.config import (
    ViberlConfig,
    EnvConfig,
    InferenceConfig,
    LossConfig,
    ModelConfig,
    TrainingConfig,
)
from viberl.core.errors import ConfigError


def _minimal_config() -> ViberlConfig:
    return ViberlConfig(
        model=ModelConfig(name="mock"),
        env=EnvConfig(name="mock"),
    )


# ---------- extra='forbid' blocks typos -----------------------------------

def test_training_config_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        TrainingConfig(backeend="fsdp2")  # type: ignore[call-arg]  # typo intentional


def test_inference_config_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        InferenceConfig(enginee="vllm")  # type: ignore[call-arg]


def test_viberlconfig_rejects_unknown_top_level_section() -> None:
    with pytest.raises(ValidationError):
        ViberlConfig(
            model=ModelConfig(name="mock"),
            env=EnvConfig(name="mock"),
            nonsense_section={"foo": 1},  # type: ignore[call-arg]
        )


# ---------- Literal discriminators --------------------------------------

def test_training_backend_literal_rejects_unknown_value() -> None:
    with pytest.raises(ValidationError):
        TrainingConfig(backend="definitely-not-a-backend")  # type: ignore[arg-type]


def test_loss_flavor_literal_rejects_unknown_value() -> None:
    with pytest.raises(ValidationError):
        LossConfig(flavor="imaginary-algo")  # type: ignore[arg-type]


def test_loss_is_correction_literal_rejects_unknown_value() -> None:
    with pytest.raises(ValidationError):
        LossConfig(is_correction="not-a-correction")  # type: ignore[arg-type]


# ---------- validators -----------------------------------------------------

def test_training_num_gpus_zero_rejected_with_hint() -> None:
    with pytest.raises(ConfigError) as exc:
        TrainingConfig(num_gpus=0)
    assert "num_gpus" in str(exc.value)


# ---------- frozen configs --------------------------------------------------

def test_training_config_is_frozen() -> None:
    cfg = TrainingConfig()
    with pytest.raises(ValidationError):
        cfg.learning_rate = 1.0  # type: ignore[misc]


# ---------- yaml roundtrip --------------------------------------------------

def test_viberlconfig_yaml_roundtrip() -> None:
    original = _minimal_config()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        path = Path(f.name)
    try:
        original.to_yaml(path)
        reloaded = ViberlConfig.from_yaml(path)
        assert reloaded == original
    finally:
        path.unlink(missing_ok=True)


def test_viberlconfig_from_yaml_missing_file_raises_clear_error() -> None:
    with pytest.raises(ConfigError) as exc:
        ViberlConfig.from_yaml("/tmp/viberl_test_nope_nope_nope.yaml")
    assert "not found" in str(exc.value)


def test_viberlconfig_from_yaml_list_root_raises_clear_error() -> None:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("- a\n- b\n")
        path = Path(f.name)
    try:
        with pytest.raises(ConfigError) as exc:
            ViberlConfig.from_yaml(path)
        assert "mapping" in str(exc.value).lower()
    finally:
        path.unlink(missing_ok=True)
