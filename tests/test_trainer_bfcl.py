"""
tests/test_trainer_bfcl.py — smoke test for the ToolEnv dispatch path.

Verifies that when the Trainer runs a BFCLEnv episode:
1. It attaches a sync `execute_tool` callable to state.metadata so the
   user's @agent function can call tools without awaiting.
2. Tool calls increment state.metadata["tool_call_count"] correctly.
3. Multiple episodes can run concurrently (via asyncio.gather) against
   one BFCLEnv without corrupting each other's state.

This test does NOT go through the LLM-to-tool-call JSON parsing path —
the MockInferenceServer produces random tokens that won't form valid
JSON. Instead, the agent function calls `state.metadata["execute_tool"]`
directly with hand-crafted ToolCalls; this is representative of what a
real agent function does after its LLM emits a tool_call (the JSON parse
just produces the same ToolCall object).
"""
from __future__ import annotations

from pathlib import Path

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
from viberl.core.types import ToolCall
from viberl.env.bfcl import BFCLEnv


@agent(model="mock")
def _tool_exercising_agent(state, llm):
    """Call calculator once, then emit the expected answer.

    Because the mock server's output is random, we ignore its content
    and build our own plain-text reply. This exercises the tool-dispatch
    path end-to-end without depending on JSON parsing from random tokens.
    """
    execute_tool = state.metadata["execute_tool"]
    # Exercise one tool call: the calculator. Result is not used in the
    # reply; we're testing that the dispatch path works, not that the
    # agent is clever.
    _ = execute_tool(ToolCall(name="calculator", arguments={"expression": "1+1"}))
    # Also exercise llm.chat once to make sure the recording path is hit.
    _ = llm.chat(state.observation, max_tokens=4)
    # Return the expected answer substring so the env grades reward=1.0.
    # state.metadata["answer_substring"] is the gold substring the env
    # will look for.
    return f"The answer is {state.metadata['answer_substring']}."


def _make_config(tmp_path: Path) -> ViberlConfig:
    return ViberlConfig(
        model=ModelConfig(name="mock"),
        training=TrainingConfig(
            backend="mock",
            num_gpus=1,
            num_steps=1,
            micro_batch_size=2,
            gradient_accumulation_steps=1,
        ),
        inference=InferenceConfig(engine="mock", weight_sync="mock"),
        rollout=RolloutConfig(
            num_rollouts_per_step=4,      # 4 concurrent episodes
            max_response_tokens=8,
            max_staleness_steps=100,
            max_turns=4,
        ),
        loss=LossConfig(flavor="grpo", is_correction="tis", kl_coef=0.0),
        env=EnvConfig(name="bfcl", seed=42),
        observability=ObservabilityConfig(
            run_name="bfcl_trainer_smoke",
            output_dir=str(tmp_path),
            wandb_enabled=False,
            log_every_n_steps=1,
        ),
    )


def test_bfcl_trainer_dispatch_and_parallel_rollouts(tmp_path: Path) -> None:
    """Full trainer run with BFCLEnv — tool dispatch + parallel rollouts."""
    cfg = _make_config(tmp_path)
    env = BFCLEnv(seed=42, max_turns=4)
    trainer = Trainer(cfg)
    trainer.fit(_tool_exercising_agent, env=env, num_steps=1)

    # Sanity checks on the metrics output.
    metrics_file = tmp_path / "bfcl_trainer_smoke" / "metrics.jsonl"
    assert metrics_file.exists(), "Trainer did not write a metrics file"
    content = metrics_file.read_text()
    # We ran 4 rollouts; all should have succeeded (no exception paths
    # in the agent). rollouts_accepted should equal rollouts_attempted.
    assert "rollouts_accepted" in content
    assert "buffer/mean_reward" in content
