"""
examples/minimal_mock/run.py — the simplest end-to-end viberl script.

This example exercises the whole pipeline on CPU with no model download and
no GPU. It is the "smoke test that your install is correct" example.

What it shows, in order:
1. How to build an ViberlConfig in Python.
2. How to write an @agent-decorated function.
3. How to construct a simple custom Environment (inline here, just to show
   how little code it takes).
4. How to call `Trainer.fit` to run training end-to-end.

Running this file should complete in a few seconds and produce
`runs/minimal_mock/metrics.jsonl` with one line per step.

Run:
    python examples/minimal_mock/run.py
Or equivalently via the CLI:
    viberl train examples/minimal_mock/config.yaml
"""
from __future__ import annotations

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


class SayHiEnv(SingleTurnEnv):
    """The simplest possible env: one fixed prompt, reward = clamped length.

    Exists to show how small an environment can be: one reset method returning
    a PromptState, one score method returning a float. Everything else is
    inherited from SingleTurnEnv.
    """

    async def reset(self, seed: int | None = None) -> PromptState:
        return PromptState(
            observation="say hi",
            messages=[{"role": "user", "content": "say hi"}],
            tools=[],
            turn_index=0,
            max_turns=1,
            metadata={},
        )

    async def score(self, response: str, state: PromptState) -> float:
        # Reward = min(1.0, len(response) / 10). Nonsense reward, but it
        # gives a non-constant signal to the (mock) training backend so
        # the buffer metrics move around.
        return min(1.0, len(response) / 10.0)


@agent(model="mock")
def say_hi_agent(state, llm):
    """A tiny agent that just asks the mock server for one completion.

    `llm.chat` returns a ChatResponse whose .content is the detokenized
    response from the (mock) inference server. Since we're using the mock
    server, the content is random characters — that's fine; we just want
    to see the pipeline complete.
    """
    reply = llm.chat(state.observation, max_tokens=16)
    return reply.content


def main() -> None:
    config = ViberlConfig(
        model=ModelConfig(name="mock", dtype="float32"),
        training=TrainingConfig(
            backend="mock",
            num_gpus=1,
            num_steps=5,
            micro_batch_size=2,
            gradient_accumulation_steps=1,
            learning_rate=1e-6,
            seed=42,
        ),
        inference=InferenceConfig(
            engine="mock",
            weight_sync="mock",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.0,
            max_model_len=256,
        ),
        rollout=RolloutConfig(
            num_rollouts_per_step=4,
            group_size=2,
            max_response_tokens=16,
            temperature=0.7,
            top_p=0.95,
            max_turns=1,
            max_staleness_steps=100,
        ),
        loss=LossConfig(
            flavor="grpo",
            is_correction="tis",
            clip_ratio=0.2,
            tis_max_ratio=2.0,
            kl_coef=0.0,
        ),
        env=EnvConfig(name="mock", split="train", seed=42),
        observability=ObservabilityConfig(
            run_name="minimal_mock",
            output_dir="runs",
            wandb_enabled=False,
            log_every_n_steps=1,
        ),
    )

    trainer = Trainer(config)
    trainer.fit(say_hi_agent, env=SayHiEnv(), num_steps=5)
    print("\n[minimal_mock] done. Inspect runs/minimal_mock/metrics.jsonl.")


if __name__ == "__main__":
    main()
