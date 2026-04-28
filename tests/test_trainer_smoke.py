"""
tests/test_trainer_smoke.py — end-to-end smoke test for the whole Trainer loop.

Runs the `minimal_mock` example's code path programmatically with a tiny
num_steps. If this passes, the whole Phase-0 pipeline is wired correctly:
config loads, inference server produces generations, trajectories push to
buffer, buffer samples, training backend consumes, weight swap updates
versions, logger writes a metrics.jsonl.

No GPU, no model download, completes in a few seconds.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from viberl import ViberlConfig, Trainer, agent
from viberl.core.config import (
    EnvConfig,
    InferenceConfig,
    LossConfig,
    ModelConfig,
    ObservabilityConfig,
    RolloutConfig,
    TrainingConfig,
)
from viberl.env.base import PromptState, SingleTurnEnv


class _TinyEnv(SingleTurnEnv):
    async def reset(self, seed=None):
        return PromptState(observation="hello", tools=[], max_turns=1)

    async def score(self, response, state):
        return min(1.0, len(response) / 20.0)


@agent(model="mock")
def _tiny_agent(state, llm):
    return llm.chat(state.observation, max_tokens=8).content


def _make_cfg(tmp_path: Path, num_steps: int = 2) -> ViberlConfig:
    return ViberlConfig(
        model=ModelConfig(name="mock"),
        training=TrainingConfig(
            backend="mock",
            num_gpus=1,
            num_steps=num_steps,
            micro_batch_size=1,
        ),
        inference=InferenceConfig(engine="mock", weight_sync="mock"),
        rollout=RolloutConfig(
            num_rollouts_per_step=2,
            max_response_tokens=8,
            max_staleness_steps=100,
        ),
        loss=LossConfig(flavor="grpo", is_correction="tis", kl_coef=0.0),
        env=EnvConfig(name="mock"),
        observability=ObservabilityConfig(
            run_name="smoke_test",
            output_dir=str(tmp_path),
            wandb_enabled=False,
            log_every_n_steps=1,
        ),
    )


def test_trainer_smoke_runs_and_writes_metrics(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, num_steps=2)
    trainer = Trainer(cfg)
    trainer.fit(_tiny_agent, env=_TinyEnv(), num_steps=2)

    metrics_path = tmp_path / "smoke_test" / "metrics.jsonl"
    assert metrics_path.exists(), f"Trainer did not write {metrics_path}"
    lines = metrics_path.read_text().strip().splitlines()
    assert len(lines) >= 1

    # Each line is a valid JSON object with a step index.
    records = [json.loads(line) for line in lines]
    steps = [r["step"] for r in records]
    assert steps == sorted(steps)  # monotonic
    # Each record includes some key buffer metrics.
    assert "buffer/size" in records[0]
    assert "mock/batch_size" in records[0]
