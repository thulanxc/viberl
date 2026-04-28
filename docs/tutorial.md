# Tutorial — from fresh clone to trained BFCL agent

This tutorial walks every command you need to go from a blank machine to
a running GSM8K or BFCL training job. It is intentionally long and
explicit — each step lists its expected output and what to check if
something looks wrong. If a later step fails, do not skip ahead; the
earlier checks usually identify why.

The tutorial is split into three ramps:

1. **Five-minute CPU smoke test** — works on any laptop, proves your
   install is correct, uses no GPU, downloads nothing.
2. **Single-node GPU training with GSM8K** — single-turn math.
   Assumes you have at least one CUDA-capable GPU.
3. **Single-node GPU training with BFCL** — multi-turn tool calling.
   Same hardware requirements as GSM8K.

Every command is copy-paste ready. If you change directories, that is
called out explicitly.

---

## 0. Prerequisites

- A Unix-y machine (Linux or macOS). Windows via WSL should work but is
  not tested.
- Either Python 3.12 installed, or the ability to install `uv` (which
  can install Python itself).
- For GPU training: one or more CUDA 12-capable NVIDIA GPUs with recent
  drivers. The GSM8K and BFCL defaults target an 8×H100 node but will
  also run on a single 24 GB+ GPU with reduced batch sizes.
- `git` and `curl` on your PATH.

This tutorial does **not** assume root. Everything installs into a venv
managed by uv.

---

## 1. Install uv

`uv` is a fast Python package manager and Python installer. viberl uses
it to lock dependencies and provision a reproducible environment. If
you already have uv (`uv --version` works) skip to step 2.

### 1a. Install uv itself

Run:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Expected output ends with:

```
everything's installed!
```

### 1b. Add uv to your PATH

The installer puts uv at `~/.local/bin/uv`. Either source the env file
it printed, or add it to your shell rc:

```bash
source $HOME/.local/bin/env          # this shell only
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc   # persistent (zsh)
```

Verify:

```bash
uv --version
```

Expected output like `uv 0.11.7 (...)`.

---

## 2. Clone viberl

```bash
git clone <your-viberl-url> viberl
cd viberl
```

All commands from here on run inside the `viberl/` directory.

---

## 3. Install dependencies with uv

### 3a. Minimal install (CPU only — for the five-minute smoke test)

```bash
uv sync
```

What this does:
- Reads `pyproject.toml` and the committed `uv.lock`.
- Creates a virtual environment at `.venv/` using Python 3.12 (downloads
  it automatically if not present).
- Installs core dependencies: pydantic, torch (CPU), transformers,
  datasets, typer, rich, pyyaml, httpx, numpy, pytest.

This takes 30–120 seconds the first time. Subsequent `uv sync` calls
are near-instant.

Verify:

```bash
uv run python -c "import viberl; print(viberl.__version__)"
```

Expected output: `0.0.1`.

### 3b. GPU install (for GSM8K / BFCL on real hardware)

On a GPU node, add the `vllm` extra:

```bash
uv sync --extra vllm
```

This pulls in vLLM. First install takes 2–5 minutes because vLLM is big.

Optional extras:

```bash
uv sync --extra vllm --extra wandb --extra dev
```

- `wandb` — Weights & Biases logging (off by default; see below).
- `dev` — pytest, ruff for development.

---

## 4. Five-minute CPU smoke test

This runs the full viberl pipeline against a mock inference server on
CPU. It confirms install correctness without needing a GPU.

```bash
uv run viberl train examples/minimal_mock/config.yaml
```

Expected output (takes under a minute):

```
[viberl] metrics → runs/minimal_mock/metrics.jsonl
[viberl] step=0 | buffer/size=4.000 | buffer/mean_reward=0.475
[viberl] step=1 | buffer/size=8.000 | buffer/mean_reward=0.550
...
[viberl] step=4 | buffer/size=20.000 | buffer/mean_reward=0.505
```

### 4a. Inspect the metrics output

```bash
head -1 runs/minimal_mock/metrics.jsonl | python -m json.tool
```

You should see a JSON object with keys like `step`, `timestamp`,
`policy_loss`, `mean_ratio`, `buffer/size`, `buffer/mean_staleness`,
`train/effective_lr`, etc.

### 4b. If the smoke test fails

- **`ModuleNotFoundError: No module named 'viberl'`** → `uv sync` did
  not finish; rerun it and watch for errors.
- **Hangs at "metrics →"** → most likely an async deadlock; report in
  [experiences.md](../experiences.md) with the full stack trace from
  `Ctrl-C`.
- **Pydantic validation error** → your pyproject or `.venv` got out of
  sync; run `rm -rf .venv && uv sync` to rebuild.

If the smoke test passes you have a correctly wired install. Stop here
if you just wanted to verify the pipeline; the real training steps
need a GPU.

---

## 5. GSM8K training (single-node GPU)

Assumptions from here on:
- You are on a CUDA-capable node.
- You've run `uv sync --extra vllm`.
- You have at least 24 GB of GPU memory free. On a single 24 GB card
  this still works but will be slow; on an 8×H100 node, the bundled
  config uses 2 GPUs for vLLM and 1 GPU for training (the other 5 are
  idle — see `docs/8-gpu-setup.md` for why).

### 5a. Configure which GPUs to use (optional)

If the node is shared or you want to pin specific devices:

```bash
export CUDA_VISIBLE_DEVICES=0,1   # vLLM TP=2 will use GPU 0 and 1
```

You can put this in your shell session or prefix each command.

### 5b. Launch the training run

```bash
uv run viberl train examples/gsm8k/config.yaml
```

What happens:
1. viberl parses `examples/gsm8k/config.yaml`.
2. Loads `Qwen/Qwen2.5-0.5B-Instruct` via transformers on the training
   GPU. First run downloads the model (~1 GB); later runs hit the HF
   cache at `~/.cache/huggingface`.
3. Starts vLLM with TP=2 for inference.
4. Loads the GSM8K dataset via the `datasets` library (~10 MB).
5. Begins training: 200 steps, 64 rollouts per step.

Expected early output (first 30-60 seconds are vLLM startup):

```
[viberl] metrics → runs/gsm8k_qwen25_05b/metrics.jsonl
...vllm loading logs...
[viberl] step=0 | policy_loss=... | buffer/size=64.000 | buffer/mean_reward=0.02
```

### 5c. Watch progress in another terminal

```bash
tail -f runs/gsm8k_qwen25_05b/metrics.jsonl
```

Or, for a live plot in your browser, enable wandb in the config:

```yaml
# examples/gsm8k/config.yaml
observability:
  wandb_enabled: true
  wandb_project: "viberl-gsm8k"
```

And make sure you've logged in:

```bash
uv run wandb login
```

### 5d. What to look for in the metrics

- `buffer/mean_reward` should trend upward over many steps. For GSM8K
  with a 0.5B model, expect it to start near 0.00–0.05 and climb to
  0.15–0.30 after 200 steps. It will not saturate to 1.0 in Phase 0.5
  because the weight-sync cost is non-trivial and we train at low LR.
- `policy_loss` oscillates around 0 — the sign alone is not meaningful.
- `mean_ratio` should stay near 1.0 (±0.5) — large drift means staleness
  is eating the signal.
- `buffer/p95_staleness` should be bounded by `max_staleness_steps`
  (set to 4 in the default config).

### 5e. Common GSM8K problems

These are real likely failure modes. Before guessing, check whether
your symptom appears in [experiences.md](../experiences.md) — someone
may have already written it up.

- **`CUDA out of memory` at vLLM startup** → drop
  `inference.gpu_memory_utilization` from 0.80 to 0.70, or set
  `inference.tensor_parallel_size: 1` if you're on a single GPU.
- **`could not locate the underlying model inside the vLLM engine`** →
  you are on a vLLM version with a different internal path. Read the
  error; it lists the chains it tried. Open
  `src/viberl/inference/vllm_server.py`, find `_locate_vllm_model`, add
  a chain that matches your `pip show vllm` version. Log the fix in
  `experiences.md`.
- **Model download is slow** → `export HF_HUB_ENABLE_HF_TRANSFER=1` for
  a faster downloader; or pre-download once and set `HF_HOME` to a
  path with fast disk.
- **`tokenizer.pad_token_id is None`** → the config hardcodes 0 as the
  fallback, which works for Qwen2.5. For other models, some have no
  pad token; the config at `training` may need adjusting.
- **Training loss is NaN after step 1** → likely the model is loading
  in fp32 but the config says bf16. Verify your GPU supports bf16
  (Ampere and later) and that `model.dtype: "bfloat16"`.

---

## 6. BFCL training (multi-turn tool calling)

Same setup as GSM8K. Only the run command changes:

```bash
uv run viberl train examples/bfcl/config.yaml
```

### 6a. What's different about BFCL

- Each episode is a **multi-turn** conversation with tool calls.
- The agent function (`examples/bfcl/run.py`) runs a loop of up to 4
  turns, calling `calculator` or `search` tools before producing a
  final answer.
- Scoring: +1.0 for correct answer, −0.1 per tool call beyond the
  expected count (clipped at 0).
- Rollouts are slower than GSM8K because of multiple LLM calls per
  episode. Expect 30–60 s per training step.

### 6b. What to look for

- `rollouts_accepted / rollouts_attempted` should be close to 1.0. If
  it drops meaningfully, episodes are failing — check the logs (stderr
  of the training command) for Python tracebacks.
- `buffer/mean_reward` trends upward over time. Early reward (~0.10)
  comes from lucky guesses; real gains come from the agent learning
  when to stop calling tools.

### 6c. BFCL-specific problems

- **`reply.tool_calls` is always empty** → the model's tool-call format
  does not match viberl's regex parser in
  `src/viberl/agent/interceptor.py:_parse_tool_calls`. Qwen2.5-Instruct
  emits tool calls in a specific format; you may need to adapt the
  regex or switch to structured-output generation. This is a known
  area where the Phase 0.5 best-effort parser will need iteration on
  real hardware — log findings in `experiences.md`.
- **Tool returns `NO RESULT` every time** → the agent's query strings
  don't match the canned keys in the BFCL task. BFCL's `search` is
  intentionally tiny; real models should learn to include the task's
  keywords in their queries.

---

## 7. Inspecting / resuming runs

### 7a. Browse a finished run

```bash
ls runs/                                # list all runs
cat runs/gsm8k_qwen25_05b/metrics.jsonl | jq '.["buffer/mean_reward"]' | tail -30
```

### 7b. Resume from a checkpoint

Not implemented in Phase 0.5. The config has `save_every_n_steps` but
`FSDP2Backend.save_checkpoint` writes only state_dict + optimizer to
one file; there is no `load_checkpoint` path yet. Phase-1 work.

---

## 8. Running the tests

```bash
uv run pytest
```

Expected output: `89 passed` in a few seconds. All tests run on CPU.
A change that breaks any test is worth investigating (see AGENTS.md
for the "don't work around tests" rule).

---

## 9. Development loop (editing viberl itself)

If you're modifying viberl:

```bash
# install dev extras
uv sync --extra dev --extra vllm

# make an edit

# run the affected tests
uv run pytest tests/test_losses.py -x

# run everything
uv run pytest

# lint and format
uv run ruff check .
uv run ruff format .
```

See [AGENTS.md](../AGENTS.md) and [adding-env.md](adding-env.md) /
[adding-algorithm.md](adding-algorithm.md) / [adding-backend.md](adding-backend.md)
for recipes.

---

## 10. When you hit a new problem

The rule is in the opening paragraph of [experiences.md](../experiences.md):
**don't guess**. If you hit a symptom that is not covered here or there,
figure out the actual root cause (read the stack trace, inspect the
config, check the vllm version), then add a new entry to
`experiences.md`. The next person — possibly another AI agent — will
thank you.
