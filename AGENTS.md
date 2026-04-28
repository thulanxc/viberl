# AGENTS.md — information for agents and humans working on viberl

This file is a map, not a manual. It describes what exists in the repository, what the code enforces at runtime, and the conventions that have shaped the codebase so far. It does not tell you what to do. Read it, make judgment calls.

The other document you should know about is `experiences.md` at the repo root. That one collects real operational lessons — library-version quirks, Ray parameters, things that surprised us when we actually ran the code. This file (AGENTS.md) is about stable shape; `experiences.md` is about accumulated tribal knowledge.

**The only rule**: don't guess. If you write something here, in `experiences.md`, or in a docstring, it should come from something you actually verified, observed, or cited from a specific source. Speculative knowledge creates wrong lore that wastes the next agent's time. Silence is better than a fabricated "helpful hint".

---

## Facts (code enforces these at runtime)

These are not conventions or preferences. Each is checked by a Pydantic validator, a Protocol signature, or an explicit `raise` somewhere in the code. Violating one will crash the program — often on a specific line you can grep for.

### Step / Trajectory / Episode invariants

Defined in `src/viberl/core/types.py`. The Pydantic `model_validator` methods enforce these; see their `raise SchemaError` messages for exact wording.

- **S1**: `len(Step.logprobs) == len(Step.response_ids)`. One logprob per emitted token.
- **S2**: if `Step.token_rewards is not None`, its length equals `len(Step.response_ids)`.
- **S3**: if `Step.routing_decisions is not None` (MoE provenance), its outer length equals `len(Step.response_ids)`.
- **S4**: `Step.model_version` is a non-empty string. This is the identifier of the weights that produced this step; importance sampling depends on it.
- **S5**: `Step.reward` is finite (not NaN / inf).

### TrajectoryBuffer invariants

Defined in `src/viberl/core/buffer.py`.

- **B1**: every pushed Step satisfies S1–S5 (re-validated on push, even though Pydantic already checked at construction; the re-check is defense against deserialized-from-disk/RPC data).
- **B2**: a trajectory whose oldest step is older than `RolloutConfig.max_staleness_steps` relative to the buffer's current version is rejected on push.
- **B3**: `TrajectoryBuffer.sample()` never returns steps older than `max_staleness_steps`. Even if such steps are still physically in the buffer, they are filtered out on read.

### Config surface

Defined in `src/viberl/core/config.py`. All config classes use `model_config = ConfigDict(frozen=True, extra="forbid")`. This means:

- You **cannot** pass unknown keys to a config. `extra="forbid"` raises on unknown fields, on purpose, because silent drops of mis-typed config keys cause production bugs that are very hard to diagnose.
- Config objects are immutable after construction. To change a value, use `cfg.model_copy(update={...})`.

### Extension contracts (Protocols)

- `viberl.inference.base.InferenceServer` — every rollout engine conforms to this async Protocol. Files: `vllm_server.py`, `mock_server.py`, future `sglang_server.py`, etc.
- `viberl.env.base.Environment` (and subclasses `SingleTurnEnv`, `MultiTurnEnv`, `ToolEnv`) — every environment implements these ABCs.
- `viberl.training.backend.TrainingBackend` — every training backend conforms to this Protocol. Files: `fsdp2.py`, future `megatron.py`, etc.

You can add a new concrete implementation by creating a new file that matches the Protocol / ABC. You cannot change the Protocol itself without updating every implementation and every test that uses it.

---

## Directory layout

```
/                              (repo root)
├── AGENTS.md                  this file
├── experiences.md             real operational lessons (see its header)
├── README.md                  quickstart + overview
├── LICENSE                    Apache 2.0
├── pyproject.toml             package metadata + deps
├── .gitignore
├── src/viberl/
│   ├── __init__.py            public API re-exports
│   ├── core/                  data model, config, buffer, errors
│   │   ├── types.py           Step, Trajectory, Episode, ToolCall, EnvReturn, SamplingMask, StepBatch
│   │   ├── config.py          all user-facing Pydantic configs
│   │   ├── buffer.py          TrajectoryBuffer (in-memory, versioned)
│   │   └── errors.py          ViberlError hierarchy
│   ├── inference/             rollout / generation
│   │   ├── base.py            InferenceServer Protocol + value types
│   │   ├── mock_server.py     CPU-only mock server for testing + demos
│   │   ├── vllm_server.py     vLLM concrete (+ abort/resume + LoRA hot-swap)
│   │   ├── sglang_server.py   SGLang concrete (radix-tree prefix cache)
│   │   └── weight_sync.py     MockSync / Collocated / LoRAAdapterOnly / CUDAIPC / BucketedNCCL
│   ├── env/                   environments
│   │   ├── base.py            Environment Protocol + SingleTurnEnv / MultiTurnEnv / ToolEnv
│   │   ├── gsm8k.py           single-turn math
│   │   ├── bfcl.py            multi-turn tool-calling
│   │   └── pool.py            EnvPool (ephemeral / spawn-on-demand)
│   ├── training/              learning
│   │   ├── backend.py         TrainingBackend Protocol
│   │   ├── fsdp2.py           FSDP2 concrete (single-GPU + multi-GPU torchrun)
│   │   ├── megatron.py        Megatron-Core skeleton (Phase 2)
│   │   ├── lora.py            PEFT LoRA wrap + adapter extract
│   │   └── losses.py          unified_pg_loss + advantage estimators (pure functions)
│   ├── agent/                 user-facing SDK
│   │   ├── sdk.py             @agent decorator + RolloutState
│   │   └── interceptor.py     InterceptingLLM client; builds Steps from chat calls
│   ├── observability/
│   │   ├── metrics.py         is_ratio_stats, staleness_percentile, eff_batch,
│   │   │                      train_infer_kl, GeneratorUtilization
│   │   └── logger.py          structured logger (jsonl + optional wandb)
│   ├── rollout/               streaming rollout driver (Phase 1, async mode)
│   │   ├── scheduler.py       RolloutScheduler + _CapacityLimiter
│   │   └── continuation.py    PartialRolloutState + ContinuationManager
│   ├── trainer.py             top-level Trainer (sync + async paths)
│   └── cli.py                 viberl train / viberl eval entry points
├── examples/
│   ├── minimal_mock/          pure-CPU demo; runs in seconds, needs no GPU/vLLM
│   ├── gsm8k/                 single-turn math with a small model (real training)
│   └── bfcl/                  multi-turn tool calling with a small model
├── tests/                     CPU-runnable tests (pytest)
├── uv.lock                    uv-managed lockfile; commit to ensure reproducible installs
├── .python-version            uv-pinned Python version ("3.12")
└── docs/                      architecture + extension walkthroughs + tutorial (bilingual)

```

Current tree depth under `src/viberl/` is 2. That has been enough to organize everything we've written so far.

---

## Conventions currently followed in this codebase

These are the shapes the code has grown into — not rules. Deviating from them may be the right call for your change; deviating has a cost (inconsistency), so it's worth a moment's thought.

- **One concept per file**. `types.py` holds types; `buffer.py` holds one buffer class; `losses.py` holds loss functions.
- **Protocols in a `base.py`, concretes in named files.** `inference/base.py` defines `InferenceServer`; `inference/vllm_server.py` implements it.
- **Pure functions for algorithms**. Advantage estimators and loss functions are module-level functions, not methods on stateful classes. Pure functions are easier to test with tiny fixtures.
- **Pydantic for data that crosses boundaries** (config loaded from yaml, Steps serialized to disk/RPC). **Dataclasses for internal runtime state** (metric accumulators, running counters). The split is about validation cost: Pydantic validates on every construction, which is overkill for ephemeral internal state.
- **Heavy type hints.** We avoid `Any` where a concrete type exists. Where `Any` is unavoidable (e.g. engine-specific opaque dicts), a comment explains why.
- **Errors explain themselves.** Each `raise` inside `src/viberl/` tries to state (a) what was observed, (b) why it's wrong, (c) where to look to fix it. See `ViberlError` usage patterns in `buffer.py` and `types.py`.
- **Docstrings lean long and clear over short and terse.** Agents read fast; cramped docstrings save nobody time. Each module has a header docstring covering purpose, invariants, and neighbors (used-by / uses).
- **`from __future__ import annotations`** at the top of every `.py` under `src/viberl/`. Simplifies Protocol / forward-reference usage.

Patterns that have, so far, not been needed and are not currently present in the codebase:

- Class registries, `importlib.import_module(name)` for plugin discovery, entry-point based extension loading.
- Decorators that mutate class state or register into module globals (apart from `@agent`, whose behavior is documented at its definition).
- Deep inheritance chains (the current max is 2 levels: `ToolEnv -> MultiTurnEnv -> Environment`).
- Module-level mutable state or singletons (apart from `logging` module usage, which is Python-wide convention).
- Circular imports.
- `**kwargs: Any` passthrough chains.

If your change introduces one of the above, it's worth looking twice — maybe there's a simpler shape that doesn't need it. If there isn't, that's fine.

---

## Pointers for common changes

This section says where to start, not what to do. Follow whatever process makes sense for your change.

### Adding a new environment

The simplest working single-turn environment is `src/viberl/env/gsm8k.py`. The simplest multi-turn-with-tools one is `src/viberl/env/bfcl.py`. Reading either gives you the shape. Environment ABCs live in `src/viberl/env/base.py`. Tests for environments live in `tests/test_env_*.py`.

### Adding a new RL algorithm variant

Existing loss and advantage functions live in `src/viberl/training/losses.py`. The config switch that picks between them is `LossConfig.flavor` in `src/viberl/core/config.py`. Existing tests live in `tests/test_losses.py`, with hand-computed numerical fixtures you can mirror.

### Adding a new inference engine

The Protocol is in `src/viberl/inference/base.py`. Two existing implementations: `mock_server.py` (tiny; shows the shape) and `vllm_server.py` (real). Methods are all async.

### Adding a new training backend

The Protocol is in `src/viberl/training/backend.py`. Existing implementation: `fsdp2.py`.

### Adding a new weight-sync strategy

`src/viberl/inference/weight_sync.py` holds the currently implemented strategies. The enum of available modes is `WeightSyncMode` in `src/viberl/core/config.py`.

---

## Running the tests

We manage Python + deps with [uv](https://github.com/astral-sh/uv). Prefix
every invocation with `uv run` or activate the venv (`source .venv/bin/activate`)
once.

```bash
uv run pytest                           # all
uv run pytest tests/test_types.py       # one file
uv run pytest -k grpo                   # match name substring
uv run pytest -x                        # stop on first failure
```

All CPU-runnable tests in the current `tests/` directory should pass on any machine with the viberl dev extras installed (`uv sync --extra dev`). Tests that require a GPU are marked with `@pytest.mark.gpu` and skipped by default.

Plain pip still works if you prefer: `pip install -e ".[dev]"` then drop the `uv run` prefix.

A change that breaks a test is worth investigating, not working around. The test is usually the more trustworthy source of truth than your change.

---

## Values documented as unverified

Several numeric defaults in `src/viberl/core/config.py` are currently best-guess rather than empirically tuned. They are annotated in the code with `# TODO: verify` next to the default. When someone runs viberl on real hardware and observes a better value, updating the default and removing the annotation is a welcome change — ideally logged in `experiences.md`.

---

## A note on this file

This document describes the code as it currently stands. If you change the code, you may also need to change this document. The code itself is the source of truth; this file is a high-bandwidth summary of what the code says.

Nothing here is mandatory. It's just what the next agent (or human) would want to know before they start reading.
