"""
examples/gsm8k/run.py — real GSM8K training with a small open-weights model.

Prerequisites:
- One CUDA-capable GPU with >= 24 GB VRAM.
- `pip install -e ".[vllm]"` (or just `pip install vllm` on top of a core viberl install).
- Network access to Hugging Face to download the model and dataset.

Run:
    python examples/gsm8k/run.py

Equivalent CLI:
    viberl train examples/gsm8k/config.yaml

Known Phase-0 rough edge: the weight-sync path from FSDP2Backend -> VLLMServer
is not yet wired end-to-end, so the config currently sets weight_sync="mock".
The vLLM server will not see updated weights during this run — policy
improvement will not happen until the Phase-1 sync path is implemented.
Until then this example exercises the plumbing (rollouts, loss, logging)
against a real model.
"""
from __future__ import annotations

from viberl import ViberlConfig, Trainer, agent
from viberl.env import GSM8KEnv


@agent(model="Qwen/Qwen2.5-0.5B-Instruct")
def gsm8k_solver(state, llm):
    """Single-turn: ask the model, return whatever it says.

    The env's `reset()` has already composed the instruction to produce a
    "#### <number>" line, so we don't need to do more prompt shaping here.
    """
    reply = llm.chat(state.observation, max_tokens=512)
    return reply.content


def main() -> None:
    config = ViberlConfig.from_yaml("examples/gsm8k/config.yaml")
    env = GSM8KEnv(split=config.env.split, seed=config.env.seed)
    Trainer(config).fit(gsm8k_solver, env=env, num_steps=config.training.num_steps)


if __name__ == "__main__":
    main()
