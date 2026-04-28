# Multi-node training with Ray

viberl ships a single-process trainer (`viberl.Trainer`, used by
`viberl train ...`) and a Ray-based multi-node runner (`viberl.distributed.RayTrainer`,
used by `viberl train-ray ...`). This doc covers the Ray path: when to use
it, how to set it up, what works in Phase A, what doesn't.

## When you want this

The default single-process trainer is enough whenever:

- You have one machine (any number of GPUs).
- Rollout collection isn't the bottleneck.

You want the Ray runner when **rollouts are the bottleneck** — typical of
multi-turn agentic tasks like BFCL, web-browsing agents, or anything where
each episode is a long chain of LLM calls + tool calls. Scaling rollout
concurrency requires either many CPU cores (to run many `agent_fn`
instances in parallel) or many machines (when one node can't host enough
inference replicas). Ray gives you both.

## What Phase A does

```
                ┌──────── driver (head node) ────────┐
                │   - holds TrajectoryBuffer         │
                │   - drives the for-step loop       │
                │   - writes JSONL metrics           │
                └────┬───────────┬─────────────┬─────┘
                     │           │             │
                     ▼           ▼             ▼
              ┌──────────┐  ┌──────────┐  ┌──────────────┐
              │Inference │  │Training  │  │   Rollout    │
              │ Actor x N│  │ Actor (1)│  │  Actor x K   │
              │(vLLM/    │  │(FSDP2/   │  │(runs your    │
              │ SGLang/  │  │ Mock)    │  │ @agent fn)   │
              │ Mock)    │  │          │  │              │
              └──────────┘  └──────────┘  └──────────────┘
```

Per training step:

1. Driver dispatches `num_rollouts_per_step` `run_episode` calls across
   the rollout actors (round-robin).
2. Each rollout actor runs the user's `agent_fn` against its local env
   instance, talking to one of the inference actors via a `RayInterceptingLLM`.
3. Trajectories return to the driver, get pushed to a driver-local buffer.
4. Driver samples a batch, sends it to the (single) training actor.
5. Training actor runs forward/backward/optimizer, returns loss metrics.
6. Driver fetches new weights from training actor as a Ray ObjectRef and
   `swap_weights`-es every inference actor with that ref. Ray's plasma
   store deduplicates the bundle per node.
7. Buffer learns the new version, loop repeats.

## What Phase A explicitly does NOT do

| Capability | Status | Workaround |
|---|---|---|
| Multi-rank training across actors via NCCL PG | Stub (raises) | Use one training actor with `num_gpus > 1` (FSDP2 inside the actor via `torchrun` semantics) |
| Direct NCCL bucketed broadcast for weight sync | Stub | Object-store transfer via `colocated_state_dict` works (slower for >7B models) |
| Auto-restart on actor crash | Not wired | `ray status` + manual restart |
| Auto-scaling | Not wired | Pre-size `num_*_workers` for your peak load |

These all have explicit raise-with-hint paths so misconfiguration fails
loudly. See `RayConfig._check_workers` in `core/config.py` and the stub
modes in `inference/weight_sync.py`.

## Setup

### 1. Install with the `ray` extra

```bash
uv sync --extra ray --extra vllm     # vllm extra for real GPU runs
```

### 2. Five-minute single-machine smoke test

This uses the bundled `examples/bfcl_ray/config.yaml`, which sets
`engine: "mock"` + `backend: "mock"` so it runs anywhere with no GPU and
no model download:

```bash
uv run viberl train-ray examples/bfcl_ray/config.yaml
```

What happens:
- Ray spins up a local cluster (no `ray start` needed).
- One mock inference actor, one mock training actor, four rollout actors.
- Five training steps. JSONL goes to `runs/bfcl_ray_mock/metrics.jsonl`.

If this passes, your install is correct. Move on to real training.

### 3. Single-machine real training

Edit `examples/bfcl_ray/config.yaml`:

```yaml
model:
  name: "Qwen/Qwen2.5-0.5B-Instruct"   # was "mock"

training:
  backend: "fsdp2"                      # was "mock"
  num_steps: 200

inference:
  engine: "vllm"                        # was "mock"
  weight_sync: "colocated_state_dict"   # was "mock"
  tensor_parallel_size: 2

ray:
  inference_resources_per_worker: { num_gpus: 1.0 }
  training_resources_per_worker:  { num_gpus: 1.0 }
```

Then:

```bash
uv run viberl train-ray examples/bfcl_ray/config.yaml
```

### 4. Multi-node real training

On the head node:

```bash
ray start --head --port=6379
# note the head IP printed in the output
```

On every worker node (must have viberl installed and the same Python env):

```bash
ray start --address=<head-ip>:6379
```

Verify the cluster sees all the resources you expect:

```bash
ray status
```

Then on the head node only, launch training:

```bash
uv run viberl train-ray examples/bfcl_ray/config.yaml --address=auto
```

`--address=auto` tells Ray to attach to the existing cluster instead of
starting a local one.

To shut down: kill the training command, then on every node run
`ray stop`.

### 5. Operational knobs

The interesting ones are in `RayConfig`:

```yaml
ray:
  num_inference_workers: 4    # one vLLM TP group per actor; total GPUs = N × tensor_parallel_size
  num_training_workers: 1     # Phase A: must be 1
  num_rollout_workers: 32     # the BFCL knob — pure parallelism
  inference_resources_per_worker: { num_gpus: 2.0 }   # match TP size
  training_resources_per_worker:  { num_gpus: 4.0 }   # for FSDP2 inside the actor
  rollout_resources_per_worker:   { num_cpus: 1.0 }
```

The Ray scheduler places actors on nodes that satisfy the resource specs.
Without GPU specs you'll end up with everything on the head node — which
is usually the wrong outcome.

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `ConfigError: RayTrainer: ViberlConfig.ray.enabled is False` | Either set `ray.enabled: true` in the YAML or use `--address` (the CLI auto-flips it). |
| `ConfigError: num_training_workers=2: Phase A only supports 1` | You set `num_training_workers > 1`. Phase A doesn't bootstrap NCCL across actors. Run one training actor with `num_gpus > 1`. |
| `ImportError: ray not installed` | `uv sync --extra ray`. |
| `ray.init` hangs | Check `ray status` from another shell. Common cause: a dead node holding the lock. `ray stop --force` and retry. |
| Rollouts are 5× slower under Ray than single-process | Object-store serialization on every chat call. Expected for tiny prompts; insignificant for real BFCL workloads with multi-turn long contexts. |
| Inference actor crashes on weight sync | Check the actor's stderr in `~/ray_results/...`. Most likely: `colocated_state_dict` mode but the bundle's `state_dict` field didn't survive Ray serialization (rare; usually means custom non-picklable param hooks). |
| `RayInterceptingLLM.chat: timed out` | The remote inference actor died or hung. `ray status` to confirm. Increase `chat_timeout_seconds` in your run script if generations legitimately take longer. |

## Why this design

- **Driver-local buffer.** Could be its own actor; isn't because the
  driver's network is rarely the bottleneck for typical batch sizes
  (≤256 trajectories per step) and centralizing it keeps the
  off-policy bookkeeping (staleness, version index) in one place.
- **Single training actor (Phase A).** Multi-rank training across Ray
  actors requires bootstrapping a PyTorch process group with NCCL,
  which means each actor needs the cluster's master addr/port and a
  rank assignment. That's doable but it's a Phase B job — Phase A
  proves the rest of the design works first.
- **Object-store weight sync, not NCCL.** Same plasma-store pattern
  every Ray RL framework uses (SkyRL's WeightSync.collocate, ROLL's
  colocate_actors, slime's WeightUpdaterColocate). Slow for big models
  (>30B); we trade speed for one fewer thing to debug. NCCL bucketed
  is the obvious Phase B.
- **`@ray.remote` applied at spawn time, not as decorator.** Lets you
  import `RayInferenceActor` etc. without `ray` installed, which makes
  test triage and code reading easier for contributors who don't run
  the Ray path.

## Further reading

- `src/viberl/distributed/runner.py` — RayTrainer, the public API.
- `src/viberl/distributed/_actors.py` — the three actor classes.
- `src/viberl/distributed/_interceptor.py` — RayInterceptingLLM.
- `tests/test_ray_runner.py` — end-to-end CPU tests.
- `examples/bfcl_ray/` — the canonical Ray BFCL recipe.
- `docs/architecture.md` and `docs/architecture.html` — the system-wide
  design rationale (sync trainer + Ray runner together).
