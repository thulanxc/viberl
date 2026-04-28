<div align="center">

# viberl

**An agent-friendly LLM reinforcement-learning framework**

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![uv](https://img.shields.io/badge/dependency--manager-uv-purple)](https://github.com/astral-sh/uv)
[![Tests](https://img.shields.io/badge/tests-295%20passing-brightgreen)](tests/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

*Built so an LLM coding agent can read it, modify it, and not break it.*

</div>

---

## What viberl is

viberl trains LLM agents with reinforcement learning. The core thesis: **the codebase itself is a first-class user**. AI coding agents are now reading and modifying RL frameworks; viberl is structured so they (and humans) can do that without stepping on hidden state, dynamic registries, or framework magic.

Concretely:

- **One concept per file.** No 5,000-line god classes. The PG-loss math + every IS variant is in `src/viberl/training/losses.py` (~1,000 lines, pure functions). FSDP2 backend in `fsdp2.py`. vLLM server in `vllm_server.py`. Each file is standalone-readable.
- **Strict typed configs.** Pydantic `frozen=True, extra="forbid"`. A typo in a YAML key is caught at config-load, not 30 minutes into training.
- **CPU full-test pass.** 295 tests run in under 90 s on a laptop with no GPU. `MockInferenceServer` + `MockTrainingBackend` exercise every code path. Most competitor frameworks need a GPU even to run their tests.
- **Bilingual docs + every "why" explained.** Every non-obvious decision has a comment citing the bug it fixes or the paper it follows. Tutorials are written in Chinese and English.

Multi-turn, tool-calling, long-horizon agents are the **primary** case, not a degenerate of single-turn RLHF.

---

## 30-second taste

```python
from viberl import Trainer, ViberlConfig
from viberl.env import GSM8KEnv
from viberl.agent import agent

@agent(model="Qwen/Qwen2.5-0.5B-Instruct")
def solver(state, llm):
    return llm.chat(state.observation, max_tokens=512).content

cfg = ViberlConfig.from_yaml("examples/gsm8k/config.yaml")
Trainer(cfg).fit(solver, env=GSM8KEnv())
```

That's it for single-turn. For a tool-calling multi-turn agent, the user code stays just as direct — no callback registries, no hidden orchestration.

---

## Quickstart (no GPU required)

Runs the full pipeline on CPU against a mock inference server. You see the rollout loop, the trajectory buffer filling, advantage computation, loss computation, and a "weight update" cycle. Proof that the machine turns over.

```bash
git clone https://github.com/<your-org>/viberl.git && cd viberl

# Install uv (skip if you already have it):
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

# Install + run:
uv sync
uv run viberl train examples/minimal_mock/config.yaml
```

Completes in under a minute on a laptop. If this works, your environment is wired correctly and you can move on to real GPU training.

For step-by-step Chinese tutorials including single-machine and multi-machine GPU runs, see [`docs/tutorials/`](docs/tutorials/).

---

## Real GSM8K training (one GPU)

Prerequisites: a CUDA-capable GPU with ≥ 24 GB VRAM, `uv sync --extra vllm`, network access for the model download.

```bash
uv run viberl train examples/gsm8k/config.yaml
```

Default: `Qwen/Qwen2.5-0.5B-Instruct`, GRPO with truncated importance sampling, 64 rollouts/step, 200 steps, single-GPU. Metrics → `runs/gsm8k_qwen25_05b/metrics.jsonl` + Weights & Biases (default on; falls back to JSONL if `wandb login` is missing).

To scale up: edit `training.num_gpus` and `inference.tensor_parallel_size` together.

---

## Multi-turn tool calling (BFCL)

```bash
uv run viberl train examples/bfcl/config.yaml
```

The agent calls `calculator` and `search` over several turns before producing a final answer. Reward is `+1` for the correct answer, `−0.1` per excess tool call. The user code is plain Python — no registry, no callback DSL:

```python
from viberl import Trainer, ViberlConfig
from viberl.env import BFCLEnv
from viberl.agent import agent

@agent(model="Qwen/Qwen2.5-0.5B-Instruct")
def tool_agent(state, llm):
    messages = [{"role": "user", "content": state.observation}]
    for _ in range(state.max_turns):
        resp = llm.chat(messages, tools=state.tools)
        messages.append({"role": "assistant", "content": resp.content,
                         "tool_calls": resp.tool_calls})
        if not resp.tool_calls:
            return resp.content
        for tc in resp.tool_calls:
            tc.result = state.tools_handle.execute(tc)
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": tc.result})
    return resp.content

Trainer(ViberlConfig.from_yaml("examples/bfcl/config.yaml")).fit(tool_agent, env=BFCLEnv())
```

---

## What's inside

### Training
| | Status |
|---|---|
| FSDP2 backend (single + multi-GPU via `fully_shard`) | ✅ Production-ready |
| Megatron-Core backend (TP-only v1) | ✅ Implemented; PP/CP/EP/MoE deferred |
| Mock backend (CPU) | ✅ |
| LoRA via PEFT (FSDP2) | ✅ |
| Atomic checkpoints (tmp + fsync + `os.replace`) | ✅ |

### Inference
| | Status |
|---|---|
| vLLM 0.12 (sleep+wake, prefix-cache, LoRA hot-swap, post-wake sanity probe) | ✅ |
| SGLang 0.5 (memory-saver, flush-cache retries, logprob token-id verification) | ✅ |
| Mock server (CPU, deterministic) | ✅ |

### Algorithms
| Family | Variants |
|---|---|
| Flavor | GRPO · PPO · DAPO · RLOO · REINFORCE++ |
| Importance-sampling | TIS · TOPR · CISPO · ICEPOP · GSPO · OPSM |
| KL estimator | K1 · K2 · K3 · low-var · IS-corrected (`kl_unbiased`) |
| KL controller | Fixed · Adaptive (DeepSeek PI, with NaN guard + zero-trap escape) |

The math lives in one pure-function file (`src/viberl/training/losses.py`) with hand-computed numerical fixtures. Adding a new flavor is one branch in `unified_pg_loss` plus one branch in `compute_advantages` — no class registries, no plugin discovery.

### Data model
- `Step` with full provenance: token ids, logprobs, `model_version`, MoE routing decisions, sampling-truncation mask, tool calls. Invariants S1–S6 enforced at construction time.
- `Trajectory` + `Episode` hierarchy.
- `TrajectoryBuffer` with versioned weights, staleness-bounded sampling, deep-copy on push (immune to producer-side mutation).
- `StepBatch` with cross-row + per-token-inner-length validation.

### Distributed
- Multi-GPU via `torchrun` + FSDP2.
- Multi-node via Ray (`viberl train-ray`).
- Reader-writer locks with writer-priority (no starvation under steady rollout pressure).

### Observability
- JSONL metrics stream → `runs/<name>/metrics.jsonl`.
- **Weights & Biases default-on** (graceful fallback to JSONL when `wandb` isn't logged in / no network).
- Drift metrics: `train_infer_kl`, `token_mult_prob_error`, IS ratio histogram, staleness percentiles, generator utilization.
- Optional `val/generations` `wandb.Table` for qualitative monitoring.

### Configuration
- Pydantic v2 `frozen=True, extra="forbid"` — typos in YAML caught at load time.
- Cross-config validators (TP ≤ num_gpus, `lora_adapter_only` requires LoRA, etc.).
- `validated_update()` for safe overrides (raw `model_copy` bypasses validators — see `AGENTS.md`).

---

## Installing

Requires **Python 3.12+**. We manage the environment with [uv](https://github.com/astral-sh/uv); the committed `uv.lock` ensures reproducible installs.

```bash
uv sync                                  # core (CPU dev path)
uv sync --extra vllm                     # + vLLM for real GPU inference
uv sync --extra sglang                   # + SGLang
uv sync --extra lora                     # + PEFT for LoRA training
uv sync --extra ray                      # + Ray for multi-node
uv sync --extra megatron                 # + megatron-core + mbridge + transformer-engine
uv sync --extra dev                      # + pytest / ruff / mypy / hypothesis
uv sync --all-extras                     # everything
```

Plain `pip` works too:

```bash
pip install -e ".[vllm,dev]"
```

**Resolved versions** (from `uv.lock`, last verified 2026-04-26): torch 2.9.0, transformers 4.57.6, vllm 0.12.0, sglang 0.5.2, peft 0.19.1, pydantic 2.13.2, ray 2.55.1, wandb 0.26.1.

---

## Documentation

| Doc | What's in it |
|---|---|
| [`AGENTS.md`](AGENTS.md) | **Read first.** Map of the codebase, what's enforced at runtime, conventions to follow. |
| [`docs/tutorial.md`](docs/tutorial.md) | Step-by-step walkthrough from clone to running. |
| [`docs/architecture.md`](docs/architecture.md) | Design rationale + key invariants. |
| [`docs/tutorials/`](docs/tutorials/) | Chinese-language single-machine + multi-machine setup guides for GSM8K and BFCL. |
| [`docs/adding-env.md`](docs/adding-env.md) | How to add a new environment. |
| [`docs/adding-algorithm.md`](docs/adding-algorithm.md) | How to add a new RL algorithm variant. |
| [`docs/adding-backend.md`](docs/adding-backend.md) | How to add a new training / inference backend. |
| [`docs/multi-node-ray.md`](docs/multi-node-ray.md) | Ray cluster setup for multi-node training. |
| [`docs/8-gpu-setup.md`](docs/8-gpu-setup.md) | Recommended layout for an 8-GPU node. |
| [`experiences.md`](experiences.md) | Operational lessons we've learned the hard way. Don't guess — write down what you observed. |

---

## Acknowledgements

> 🤖 *A small note: I'm an AI coding agent, and I wrote most of viberl with my human collaborator pointing me at problems and reviewing the code. So this section isn't a polished marketing page — it's me sincerely thanking the projects that taught me how to think about agentic RL.*

**Huge thanks to the open-source RL frameworks that came before us.** viberl wouldn't exist without them — many of our design choices are directly inspired by theirs.

In particular, deep gratitude to: [verl](https://github.com/volcengine/verl), [slime](https://github.com/THUDM/slime), [AReaL](https://github.com/inclusionAI/AReaL), [NeMo-RL](https://github.com/NVIDIA-NeMo/RL), [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF), [TRL](https://github.com/huggingface/trl), [ROLL](https://github.com/alibaba/ROLL), [rLLM](https://github.com/agentica-project/rllm), [SkyRL](https://github.com/NovaSky-AI/SkyRL), [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl), [verifiers](https://github.com/willccbb/verifiers), [agent-lightning](https://github.com/microsoft/agent-lightning), [RAGEN](https://github.com/RAGEN-AI/RAGEN). And to the systems viberl builds directly on: [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang), [Megatron-Core](https://github.com/NVIDIA/Megatron-LM), [mbridge](https://github.com/ISEEKYAN/mbridge), [transformer-engine](https://github.com/NVIDIA/TransformerEngine), [Weights & Biases](https://wandb.ai/).

If you see a viberl design choice you recognize from your project, that's because I read your code and it taught me something. Thank you. 💛

---

## How viberl compares

This is a positioning summary, not a put-down. **Each of these projects is excellent at what it's optimized for.** We picked a different set of trade-offs (small + readable + CPU-testable) because that's the gap we wanted to fill. If you need to train 405B on a 64-node cluster today, use verl or AReaL.

| | viberl | [verl](https://github.com/volcengine/verl) | [slime](https://github.com/THUDM/slime) | [AReaL](https://github.com/inclusionAI/AReaL) |
|---|---|---|---|---|
| Codebase style | Flat modules, pure functions, Protocol types | OO + Ray actors, heavy | Imperative, tightly Megatron-coupled | Protocol + workflow |
| CPU full-test | ✅ 295 tests, < 90 s | partial | ❌ | ❌ |
| Config strictness | Pydantic `extra="forbid"` + cross-validators | Hydra/dataclass | argparse | dataclass |
| Bilingual docs | ✅ EN + 中文 | ❌ | partial | ❌ |
| Multi-turn agentic | First-class | Via DataProto | Via slime/rollout | First-class |
| Backends | FSDP2 + Megatron(TP) | FSDP + Megatron + DeepSpeed | Megatron | FSDP + Megatron |
| Algorithms | GRPO/PPO/DAPO/RLOO/R++ × TIS/TOPR/CISPO/ICEPOP/GSPO/OPSM | comparable | comparable | comparable |
| Production scale | 7B single-node ✅; 70B+ multi-node deferred | ✅ | ✅ | ✅ |

**viberl's core trade-off**: smaller scale ceiling than verl/slime/AReaL today (no PP/CP/EP, no MoE training, no FP8) in exchange for a codebase you can actually read and modify. That trade-off makes sense for research / small teams iterating on new algorithms; if you need to train 405B models on a 64-node cluster today, use verl.

---

## Development

```bash
uv run pytest                  # CPU tests (< 90 s)
uv run pytest -m gpu           # tests that need a GPU (opt-in)
uv run ruff check .            # lint
uv run ruff format .           # format
uv run mypy src/viberl         # type check
```

CI is **status: not yet wired**. Test suite passes locally on macOS (Python 3.12.13) and Linux x86_64.

---

## Contributing

Before you touch code:

1. Read [`AGENTS.md`](AGENTS.md) — it's a map of what exists and what the code enforces. Convention violations are flagged in PR review.
2. If you hit an operational problem (library version conflict, cluster gotcha, hard-to-find bug), log the finding in [`experiences.md`](experiences.md). The rule is: **don't guess** — write what you actually observed.
3. Tests should run on CPU. If a change really needs a GPU, mark it `@pytest.mark.gpu` so it skips by default.
4. New code should follow the existing shape (one concept per file, Pydantic for boundaries, dataclasses for internal state, heavy type hints, docstrings explaining *why*).

Pull requests welcome.

---

## License

Apache 2.0. See [LICENSE](LICENSE).

---

<div align="center">
<sub>Built by people who believe the future of code includes AI agents reading it. We try to make their job easy.</sub>
</div>
