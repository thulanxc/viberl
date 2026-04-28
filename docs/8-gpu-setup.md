# Running viberl on an 8-GPU node (Phase 0.5)

This document describes the current recommended layout for running the
GSM8K or BFCL examples on a single 8×H100 (or similar) node. It is also
an honest description of what viberl Phase 0.5 does and does **not** use
the extra GPUs for; if you want to help fill in the gaps, PRs welcome
and the next-step pointers are at the bottom.

## The honest layout

For a 0.5B model (Qwen2.5-0.5B-Instruct), the Phase 0.5 code uses
**two** of the eight GPUs:

- **GPUs 0 and 1 (vLLM, TP=2)** — inference / rollout.
- **A training GPU assigned by PyTorch** (typically GPU 0 again by default,
  or set via `CUDA_VISIBLE_DEVICES`) — single-process training.
- **GPUs 2-7** — idle.

With `tensor_parallel_size: 2` in the config and the current
single-process design, the training process and the vLLM workers live
in the same Python process. vLLM's CUDA contexts own GPUs 0 and 1;
the training model loads onto whatever device `torch.cuda` sees first.

This is deliberately conservative. Multi-GPU **training** via FSDP2
wrapping is Phase-1 work (requires a torchrun entrypoint plus correct
process-group / state-dict-gather plumbing; see `docs/phase-1-plan.md`
once it exists). For a 0.5B model, a single training GPU already
saturates a modest batch size; the bottleneck is rollout throughput
(~60 tool-using episodes × ~4 turns each), which is why we put vLLM
on two GPUs instead.

## Commands

```bash
# one-time setup (via uv)
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv sync --extra vllm --extra wandb --extra dev

# smoke-test the pipeline on CPU first — no GPU needed, confirms install
uv run viberl train examples/minimal_mock/config.yaml

# real BFCL training
uv run viberl train examples/bfcl/config.yaml

# real GSM8K training
uv run viberl train examples/gsm8k/config.yaml
```

If you want to pick specific GPUs for vLLM and training (e.g. the node
is shared), set `CUDA_VISIBLE_DEVICES` before launching:

```bash
CUDA_VISIBLE_DEVICES=0,1 uv run viberl train examples/bfcl/config.yaml
```

This pins both vLLM TP=2 and training to GPUs 0 and 1, leaving 2-7
untouched for other users.

## Expected throughput (ballpark)

The numbers below are informed estimates, not measured. If you run
this on real hardware, please update `experiences.md` with actual
timings and any config tweaks that mattered.

For Qwen2.5-0.5B-Instruct, BFCL example, the bfcl config defaults:

| Phase | Cost per step | Dominant work |
|---|---|---|
| Rollout (64 episodes × ~3 turns × ~400 tok) | 20-40 s | vLLM generation |
| Weight sync (colocated_state_dict) | 1-3 s | `model.load_weights` tensor copy |
| Training (batch 8, 512 tokens) | 0.2-0.5 s | FSDP2Backend forward/backward |
| Logging / buffer bookkeeping | < 0.1 s | JSONL append |

200 steps finish in roughly 1-1.5 hours. Numbers scale linearly with
`num_rollouts_per_step`; if you have RAM + KV cache headroom, set it to
128 or 256.

## What is and isn't efficient

Currently efficient:
- **Parallel rollouts** — all episodes per step run via `asyncio.gather`
  and vLLM batches them internally. This is usually the right thing:
  adding more concurrent requests lets vLLM's continuous batching shine.
- **Colocated weight sync** — no disk I/O, no NCCL setup; the state_dict
  is passed by reference between training and inference in one process.
- **Gradient accumulation** — `micro_batch_size * gradient_accumulation_steps`
  sets the effective batch; the backend splits automatically.
- **vLLM prefix caching** — on by default; same-prompt completions share
  KV cache.

Currently **not** efficient (Phase-1 work):
- **Multi-GPU training**. We don't wrap the model with FSDP2 yet. For
  0.5B this doesn't matter; for 7B+ it will.
- **Cross-process weight sync**. Colocated is simple and fast for one
  node but forces training and inference to share CUDA context. For
  multi-node or true disaggregation we need CUDA-IPC or NCCL bucketed
  transport; both are stubbed with clear errors today.
- **Mixed-resource rollout**. RollArt's lesson is that prefill-heavy vs
  decode-heavy rollouts benefit from different GPU types (H100 vs H20).
  We do not route this way yet.

## Common problems

This section is intentionally short: it only lists what we have actually
hit during development (per the "don't guess" rule in AGENTS.md). If you
hit something new, please log it in `experiences.md`.

None yet — please be the first to add an entry.

## Phase-1 next steps

If you want to help, these are the concrete items that unlock more
GPU utilization:

1. **FSDP2 multi-GPU wrapping** in `src/viberl/training/fsdp2.py`. This
   needs a `torchrun` entrypoint, process-group init, `fully_shard`
   calls, and a `get_model_state_dict(full_state_dict=True)` gather in
   `get_current_weights`.
2. **CUDA IPC weight sync** in `src/viberl/inference/weight_sync.py` and
   its hook in `VLLMServer._apply_cuda_ipc_weights`. Lets training and
   inference live in separate processes on the same node.
3. **Cross-node bucketed NCCL** for the same strategy across nodes.
4. **vLLM separate-process launch** — a `VLLMServerProcess` that spawns
   vLLM via subprocess with its own CUDA visibility, talks to the main
   viberl process over HTTP or ZMQ. Enables the "vLLM on dedicated GPUs"
   setup without sharing CUDA context.

When any of these lands, update this document with the measured numbers.
