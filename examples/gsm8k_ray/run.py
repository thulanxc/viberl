"""
examples/gsm8k_ray/run.py — Ray-distributed GSM8K training.

Same agent code as ``examples/gsm8k/run.py``: one ``llm.chat`` call,
return the content. The Ray runner ships this @agent function across
rollout actors; ``llm`` is a ``RayInterceptingLLM`` whose ``chat()``
blocks on ``ray.get`` instead of an in-process asyncio future. User
code is transport-agnostic.

Run (single-machine CPU smoke test, no GPU):
    viberl train-ray examples/gsm8k_ray/config.yaml

Equivalent Python:
    python examples/gsm8k_ray/run.py

Multi-node:
    ray start --head                                     # head node
    ray start --address=<head-ip>:6379                   # other nodes
    viberl train-ray examples/gsm8k_ray/config.yaml --address=auto
"""
from __future__ import annotations

from functools import partial

from viberl import ViberlConfig, agent
from viberl.distributed import RayTrainer
from viberl.env import GSM8KEnv


@agent(model="mock")  # informational; the real engine choice lives in inference.engine
def gsm8k_solver(state, llm):
    reply = llm.chat(state.observation, max_tokens=512)
    return reply.content


def main() -> None:
    config = ViberlConfig.from_yaml("examples/gsm8k_ray/config.yaml")
    # env_factory is a no-arg picklable callable; functools.partial binds
    # the seed and split so each rollout actor builds an identical env.
    env_factory = partial(
        GSM8KEnv,
        split=config.env.split,
        seed=config.env.seed,
        use_fixture=bool(config.env.extra.get("use_fixture", False)),
    )
    RayTrainer(config).fit(
        gsm8k_solver,
        env_factory=env_factory,
        num_steps=config.training.num_steps,
    )


if __name__ == "__main__":
    main()
