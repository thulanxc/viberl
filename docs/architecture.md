# viberl architecture

This is the detailed design document. If you only want to read one thing,
read [AGENTS.md](../AGENTS.md) — this document is longer and assumes you've
read AGENTS.md first. If you want to *run* viberl end-to-end, read
[docs/tutorial.md](tutorial.md) first.

---

## 1. The big picture

viberl trains LLM agents with reinforcement learning. The training loop has
four kinds of work:

1. **Rollout** — run the current policy against an environment to collect
   trajectories (prompt, response, reward triples, possibly with tool calls).
2. **Buffering** — collect trajectories into a pool we can sample from,
   tracking which weights each trajectory was produced by so we can do
   correct off-policy correction.
3. **Training** — sample a batch of steps, compute importance-weighted
   advantages, compute a policy-gradient loss, backprop, step the optimizer.
4. **Weight sync** — push the updated weights to the inference side so
   the next rollouts reflect the new policy.

Every competitor framework does these four things, in some order, with
some degree of async between them. The design choices — which are
disaggregated, which are colocated, what transport weights use, how
off-policy data is treated — define what that framework is.

viberl's axis choices:

| Axis | Choice | Rationale |
|---|---|---|
| Rollout / training split | **Disaggregated by default**, colocated supported via process-affinity configs | Every recent framework (slime, AReaL, prime-rl) converges on this. Lets you scale inference GPUs and training GPUs independently. |
| Sync / async | **Sync for Phase 0**, async with bounded staleness for Phase 1+ | Sync is simpler and correct; async is 2-8× faster. We start with the correct one and add the fast one once the correct one works. |
| Weight transport | **CUDA IPC** (single-node GPU) **/ bucketed NCCL** (multi-node) **/ mock** (CPU tests) | CUDA IPC is ~1-10ms same-node; NCCL bucketed is ~20ms per bucket cross-node (verl shows this). Both are well-studied. Per-forward-pass swap (PipelineRL) is faster but requires deep inference-engine integration — deferred. |
| Off-policy correction | **TIS** (Phase 0) | Truncated Importance Sampling is the simplest well-studied choice. More variants (TOPR / CISPO / Kimi15 / OPSM) land in Phase 1. |
| Data model | **Episode → Trajectory → Step** with full provenance on each Step | Inspired by rLLM. First-class multi-turn / tool-call support. The routing_decisions and sampling_mask fields (currently unused) are the hooks for Phase-3 train/infer-mismatch detection. |
| Config | **Flat Pydantic v2** with `extra="forbid"` | Rejects typos loudly. No Hydra composition magic; what you see in the yaml is what runs. |
| Extensibility | **Protocols + explicit imports**, no registries | Reading `from viberl.inference.vllm_server import VLLMServer` tells you exactly where the code lives. Plugin discovery is beautiful in library code and painful in code agents need to modify. |

---

## 2. Data flow, step by step

```
 ┌──────────────────────────────┐
 │  Environment                 │
 │  (reset → step)              │
 └──────────────┬───────────────┘
                │  PromptState (observation, messages, tools, …)
                ▼
 ┌──────────────────────────────────────────────┐
 │  @agent-decorated user function              │
 │                                              │
 │      def solver(state, llm):                 │
 │          reply = llm.chat(state.observation) │
 │          return reply.content                │
 └──────────────┬───────────────────────────────┘
                │
                │  llm.chat(...)                 ▲
                ▼                                │  ChatResponse (content, tool_calls)
 ┌──────────────────────────────────┐            │
 │  InterceptingLLM                 │────────────┘
 │                                  │
 │  - tokenizes prompt              │
 │  - calls InferenceServer         │
 │  - records Step                  │
 └──────────────┬───────────────────┘
                │  (Step objects accumulated per episode)
                ▼
 ┌──────────────────────────────────┐
 │  TrajectoryBuffer                │
 │                                  │
 │  - push(Trajectory)              │   (rejected if too stale)
 │  - sample(n) → StepBatch         │   (filters stale on read)
 │  - metrics() → BufferMetrics     │
 └──────────────┬───────────────────┘
                │  StepBatch
                ▼
 ┌──────────────────────────────────┐
 │  TrainingBackend.forward_backward│
 │                                  │
 │  1. pad → [B, T] tensors         │
 │  2. compute policy logprobs      │
 │  3. compute_grpo_advantage       │
 │  4. unified_pg_loss (GRPO + TIS) │
 │  5. loss.backward()              │
 └──────────────┬───────────────────┘
                │
                ▼
 ┌──────────────────────────────────┐
 │  optimizer.step()                │
 │  backend.current_version++       │
 └──────────────┬───────────────────┘
                │  WeightBundle
                ▼
 ┌──────────────────────────────────┐
 │  InferenceServer.swap_weights    │   (via WeightSync strategy picked
 │                                  │    by InferenceConfig.weight_sync)
 └──────────────┬───────────────────┘
                │
                ▼
 ┌──────────────────────────────────┐
 │  JsonlLogger.log(metrics)        │   runs/<run_name>/metrics.jsonl
 └──────────────────────────────────┘
```

## 3. Process and threading model

viberl runs two asyncio event loops:

1. **Main loop** (in the Trainer's `asyncio.run(self._fit_async(...))`).
   This loop owns the rollout scheduling, buffer pushes, training-step
   orchestration, and logging. It runs on the main thread.

2. **Background loop** (started by `_start_background_loop`).
   The inference server's async methods are scheduled onto this loop
   (via `asyncio.run_coroutine_threadsafe`). It runs on a dedicated thread.

The user's `@agent`-decorated function runs synchronously in a **worker
thread** spawned by `asyncio.to_thread(...)`. When the user calls
`llm.chat(...)`, the InterceptingLLM:

- Constructs the inference-server coroutine `server.generate_with_metadata(...)`.
- Schedules it on the background loop via `run_coroutine_threadsafe`.
- Blocks the worker thread on `fut.result()` until the coroutine returns.

Why two loops instead of one: if we ran everything on the main loop, the
main loop would be blocked awaiting the worker thread that in turn is
blocked awaiting a coroutine on the same main loop. Deadlock. A second
always-running loop in its own thread sidesteps this with no user-visible
complexity.

Single-threaded simpler alternative (reject): make the user's @agent
function `async` and require `await llm.chat(...)`. This works but forces
users who want to write a synchronous rollout loop (e.g., a tool-calling
agent with a for-loop) to rewrite it as async. We preferred letting user
code stay sync.

## 4. Provenance: the Step schema

The `Step` class is the source of truth for one model generation. It
captures:

- **Token ids and logprobs** — the basics you need for importance ratios.
- **model_version** — so the buffer and the loss can do correct IS.
- **tool_calls** — structured records of tool invocations within this
  step's response.
- **env_return** — optional; what the environment returned for this action.
- **routing_decisions** — optional; per-token list of MoE expert ids,
  populated when the inference server records them. Phase-3 train/infer
  mismatch detection uses this.
- **sampling_mask** — optional; the top-p/top-k kept set. Phase-3 replay
  uses this to enforce training-time distribution.
- **metadata** — free-form dict for observability; never read by training
  logic.

Step is frozen (Pydantic `frozen=True`) and extra-forbidden. You cannot
set a field after construction, and you cannot accidentally attach a
typo'd field. `SCHEMA_VERSION` is a module-level constant in
`viberl.core.types`; bump it in any PR that breaks Step's shape.

## 5. The loss pipeline

The Phase-0 loss is `unified_pg_loss(policy_logprobs, old_logprobs,
advantages, response_mask, config)`. It:

1. Computes `ratio = exp(policy_logprobs - old_logprobs)`.
2. Applies IS correction (TIS in Phase 0, more variants in Phase 1).
3. Applies flavor (GRPO in Phase 0, PPO/DAPO/REINFORCE++ in Phase 1).
4. Applies response mask, means over active tokens.
5. Adds optional KL penalty using the Schulman K3 estimator.
6. Returns a `LossOutput` with a scalar loss tensor and a metrics dict.

Each step of this pipeline is a pure function in `losses.py`, so you
can test them independently. The test suite includes hand-computed
numerical fixtures for GRPO advantages, TIS clipping, K3 KL, and the
overall loss with and without clipping.

## 6. Environments

The environment hierarchy has three ABCs:

- `SingleTurnEnv` — implement `reset()` and `score()`. `step()` is
  provided. Use for math, single-turn classification, code against unit
  tests.
- `MultiTurnEnv` — implement `reset()` and `step()` directly.
- `ToolEnv` — extends `MultiTurnEnv` with a `tools` property and an
  `execute_tool()` method. The Trainer's rollout loop will attach a
  sync `execute_tool` callable to `state.metadata` for the user's
  agent function to invoke.

Built-ins: `GSM8KEnv` (single-turn math, real dataset with a fixture
fallback) and `BFCLEnv` (multi-turn tool calling with calculator +
search, self-contained).

## 7. Inference servers

Two concrete servers:

- `MockInferenceServer` — CPU, deterministic, returns random token
  sequences with plausible logprobs. Used by `minimal_mock` and tests.
- `VLLMServer` — wraps vllm. Real GPU path. Phase 0 ships the generation
  path; weight sync (`cuda_ipc`, `bucketed_nccl`) is stubbed behind
  clear errors that point you at what needs wiring. For Phase 0,
  use it with `weight_sync="mock"` to smoke-test the plumbing; policy
  will not actually update until Phase 1.

Weight-sync strategies are in `inference/weight_sync.py`. Each is a
tiny class with an `apply(server, bundle)` method that dispatches to
engine-specific code on the server via duck typing.

## 8. Training backends

Two concrete backends:

- `MockTrainingBackend` — CPU, no model, returns zero loss. Used by
  tests and the `minimal_mock` example. Its `current_version` is a
  monotonic `mock-step-N`.
- `FSDP2Backend` — real PyTorch + HF transformers path. Supports
  single-GPU in Phase 0; multi-GPU FSDP2 wrapping is Phase-1 work.

## 9. Observability

`JsonlLogger` writes one JSON object per step to
`<output_dir>/<run_name>/metrics.jsonl`. Optional console output echoes
selected metrics. Optional wandb forwarding is gated by
`ObservabilityConfig.wandb_enabled`.

Metrics currently logged per step include:
- **From the loss**: `policy_loss`, `mean_ratio`, `mean_advantage`,
  `clip_frac`, `response_tokens`, optionally `kl_loss` / `mean_kl`.
- **From the buffer**: `buffer/size`, `buffer/trajectories`,
  `buffer/mean_staleness`, `buffer/p95_staleness`,
  `buffer/max_staleness`, `buffer/reject_rate`, `buffer/mean_reward`,
  `buffer/max_reward`.
- **From the training loop**: `train/effective_lr`,
  `train/rollouts_accepted`, `train/rollouts_attempted`.

See `observability/metrics.py` for reusable pure functions computing
importance-ratio stats, staleness percentiles, and Kish's effective
batch size.

## 10. What Phase 1 does not do

Documented so you don't expect it:

- **Cross-process weight sync**. `cuda_ipc` and `bucketed_nccl` modes
  raise with clear hints pointing at `colocated_state_dict` /
  `lora_adapter_only` as same-process alternatives.
- **Per-forward-pass weight swap** (PipelineRL style). Fastest mode on
  paper but requires forking vLLM internals.
- **Real KV-cache reuse on resume**. Current `resume_from_prefix` path
  concatenates the prefix into a new prompt and leans on vLLM's
  automatic prefix caching; explicit KV-cache handoff is Phase 2.
- **Megatron-Core**. Skeleton only; real impl is Phase 2.
- **SGLang LoRA**. The vLLM LoRA path works; SGLang's LoRA shares the
  same state_dict extraction but its load API expects a filesystem path;
  wired cleanly in Phase 2.
- **Multi-node**. Single-node multi-GPU via FSDP2 works; multi-node
  NCCL bucketed broadcast is Phase 2.

## 10-legacy. What Phase 0.5 does not do

Documented so you don't expect it:

- No **cross-process** weight sync. `cuda_ipc` and `bucketed_nccl` are
  reserved for multi-process / multi-node setups and raise `BackendError`
  with a clear hint pointing at the in-process `colocated_state_dict`
  alternative. (Phase-0.5 default: colocated, works end-to-end.)
- No multi-GPU FSDP2 wrapping. The single training process uses plain
  PyTorch; multi-GPU FSDP2 wrap is Phase-1 work.
- No LoRA-only weight sync.
- No partial rollout / abort-resume.
- No SGLang or Tinker adapter.
- No scale-mode orchestrator (multi-node, Ray / K8s).
- No multi-agent Episode DAG.
- No MoE expert-parallel weight sync.
- No FP8 rollout.

Each of these has a slot in the codebase (either a raised error with a
hint, or a Literal value with no concrete impl, or a `# TODO Phase-1`
comment). None of them have speculative half-implementations.

## 10a. What Phase 0.5 **does** do (new vs Phase 0)

- **Real in-process weight sync** via `colocated_state_dict`. The training
  backend produces a `state_dict()`; vLLM loads it via its internal
  `model.load_weights(...)` API. Policy actually updates between steps.
  Cost ~1-3 s for a 0.5B model on H100.
- **Parallel rollouts** via `asyncio.gather` across all episodes in a step.
  Given vLLM's continuous batching, this is close to optimal inference
  utilization for a single server instance.
- **Gradient accumulation** in `FSDP2Backend.forward_backward`: splits
  the sampled batch into `micro_batch_size`-sized microbatches and scales
  per-microbatch loss by `1/num_microbatches` so the accumulated
  gradient equals mean-over-batch.
- **Parallel-safe built-in envs**: `GSM8KEnv` and `BFCLEnv` keep all
  per-episode state in `PromptState.metadata`, so many concurrent
  episodes against a single env instance don't corrupt each other.

## 10b. What Phase 1 **does** do (new vs Phase 0.5)

- **Async streaming rollout mode** (`RolloutConfig.async_enabled=True`) via
  `viberl.rollout.scheduler.RolloutScheduler`. Rollouts flow continuously
  into the buffer; training consumes microbatches as soon as they're
  fresh. Bounded by `max_concurrent_rollouts` (in-flight) and
  `staleness_alpha` (versions behind). See
  the internal design notes.
- **Partial rollouts** (`enable_partial_rollout=True`) via
  `viberl.rollout.continuation`. Interrupted rollouts land in a
  continuation buffer and get resumed under the next policy version
  instead of being discarded. APRIL-style.
- **Multi-GPU FSDP2**. If `TrainingConfig.num_gpus > 1` and viberl is
  launched via `torchrun`, `FSDP2Backend._maybe_fsdp2_wrap` wraps each
  transformer layer with `fully_shard`. Full state_dict gather happens
  on demand for weight sync.
- **LoRA training path**. `TrainingConfig.lora_enabled=True` wraps the
  model via `viberl.training.lora.apply_lora_to_model` (PEFT). Pair with
  `InferenceConfig.weight_sync="lora_adapter_only"` for sub-millisecond
  weight sync.
- **SGLang inference**. `InferenceConfig.engine="sglang"` uses
  `viberl.inference.sglang_server.SGLangServer` with its radix-tree
  prefix cache — often better than vLLM on multi-turn agentic loads
  with shared prompt prefixes.
- **Megatron backend skeleton**. `TrainingConfig.backend="megatron"`
  selects a placeholder that fails loudly; the real impl lands in Phase 2.
- **Full loss family**. `unified_pg_loss` now dispatches on
  flavor ∈ {grpo, ppo, dapo, reinforce_plusplus, rloo} and
  is_correction ∈ {none, tis, topr, cispo, opsm} (kimi15 raises).
- **Length-bucketed microbatching** (`TrainingConfig.length_bucketed_batching`)
  groups similar-length samples per microbatch to reduce padding waste.
- **Env pool** (`viberl.env.pool.EnvPool`) for expensive-to-create envs
  (Docker sandboxes, Jupyter kernels). Ephemeral or spawn-on-demand.
- **train/infer KL probe** (`viberl.observability.metrics.compute_train_infer_kl`).
  Nobody else ships this. Detects silent MoE routing drift, sampling-mask
  divergence, quantization mismatch — the bugs every framework ran into
  in 2025.

## 11. Things that might surprise you

- The Trainer spawns the inference server's event loop in a separate
  thread. Reason above in §3.
- `Step` is frozen: if you want to change reward after generation, you
  must `step.model_copy(update={"reward": r})`. See
  `InterceptingLLM.finish`.
- Advantages are computed **per step** in GRPO, grouped by prompt hash
  (see `_hash_prompt` in `trainer.py`). You can override by setting
  `StepBatch.group_ids` yourself in a custom trainer.
- `extra="forbid"` on every config class means a typo in your yaml
  crashes at load time with a clear Pydantic error. This is intentional.
- There is no global state, no registry, no dynamic import. Changing
  which server or backend viberl uses is a config change, period.

## 12. Further reading

- the design docs — the framework survey we
  started from.
- the design docs — bug patterns observed in
  competitor frameworks' public issues (useful context; not viberl's
  own observations).
- the design docs — the original design pitch,
  before Phase 0 implementation. Some details have evolved.
- `experiences.md` — real operational findings from running viberl.
