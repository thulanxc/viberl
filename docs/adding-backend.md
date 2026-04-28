# Adding a training backend / inference engine / weight-sync strategy

Three different extension points, each with a Protocol, each a small change.

## Adding a new training backend

The Protocol is `viberl.training.backend.TrainingBackend`. Existing
implementations: `MockTrainingBackend` (CPU, no model) and `FSDP2Backend`
(real PyTorch + HF transformers).

### Step 1 — implement the Protocol

Create `src/viberl/training/<name>.py`. Every method is `async`:

```python
from viberl.core.types import StepBatch
from viberl.inference.base import WeightBundle
from viberl.training.backend import LossOutput, TrainingBackend


class MyBackend:

    @property
    def current_version(self) -> str:
        return f"my-step-{self._step_count}"

    async def forward_backward(self, batch: StepBatch) -> LossOutput: ...

    async def step_optimizer(self) -> float: ...

    async def get_current_weights(self) -> WeightBundle: ...

    async def save_checkpoint(self, path: str) -> None: ...

    async def shutdown(self) -> None: ...


# Optional but recommended: runtime conformance check
_: type[TrainingBackend] = MyBackend
```

### Step 2 — add to the config Literal

In `src/viberl/core/config.py`, extend `TrainingBackendName`:

```python
# Before
TrainingBackendName = Literal["fsdp2", "mock"]
# After
TrainingBackendName = Literal["fsdp2", "mock", "my"]
```

### Step 3 — dispatch in the factory

In `src/viberl/trainer.py`, the function `_make_training_backend` has an
if/elif chain. Add your case:

```python
if backend == "my":
    from viberl.training.my_backend import MyBackend
    return MyBackend(...)
```

Lazy-import where relevant: if your backend needs a heavy optional
dependency (Megatron, JAX, …), do the import inside the branch so users
of other backends don't pay for it.

### Step 4 — tests

Add `tests/test_training_<name>.py`. At minimum:

- Construct the backend with minimal config.
- Run one `forward_backward` + `step_optimizer` with a tiny `StepBatch`.
- Assert `current_version` advances monotonically.

Protocol conformance is already checked by the `_: type[TrainingBackend]`
line in the impl file.

## Adding a new inference engine

The Protocol is `viberl.inference.base.InferenceServer`. Existing:
`MockInferenceServer`, `VLLMServer`.

Same four-step pattern:

### Step 1 — implement the Protocol

Create `src/viberl/inference/<name>_server.py`. Remember that all
methods are `async`. Wrap sync library calls in `asyncio.to_thread`.

### Step 2 — extend the Literal

In `src/viberl/core/config.py`:
```python
InferenceEngineName = Literal["vllm", "mock", "<name>"]
```

### Step 3 — dispatch in `_make_inference_server`

In `src/viberl/trainer.py`, add a branch:
```python
if engine == "<name>":
    from viberl.inference.<name>_server import MyServer
    return MyServer(...)
```

### Step 4 — tests

`tests/test_inference_<name>.py`. At minimum:

- `generate_with_metadata` returns GenerationResults satisfying the
  invariant `len(response_ids) == len(logprobs)`.
- `swap_weights` updates `current_version`.

For servers that need a real inference library, mark the test
`@pytest.mark.gpu` (or similar) so CPU-only CI doesn't try to run it.

## Adding a new weight-sync strategy

The Protocol is `viberl.inference.weight_sync.WeightSync`. Existing:
`MockSync`, `CUDAIPCSync`, `BucketedNCCLSync`.

### Step 1 — implement the Protocol

In `src/viberl/inference/weight_sync.py` (same file, no need for a new one
— these classes are tiny):

```python
class MyStrategy:
    mode: WeightSyncMode = "my_mode"

    async def apply(self, server: object, bundle: WeightBundle) -> None:
        if bundle.mode != "my_mode":
            raise InferenceServerError(...)
        # dispatch to server method, e.g.
        method = getattr(server, "_apply_my_weights", None)
        if method is None:
            raise InferenceServerError(
                f"{type(server).__name__} does not implement _apply_my_weights"
            )
        await method(bundle.my_payload)
        # stamp version
        set_version = getattr(server, "set_version", None)
        if set_version is not None:
            set_version(bundle.version)
```

### Step 2 — extend the Literal

In `src/viberl/core/config.py`:
```python
WeightSyncMode = Literal["cuda_ipc", "bucketed_nccl", "mock", "my_mode"]
```

### Step 3 — add the WeightBundle field

If your strategy needs a new transport-specific field, add it to
`WeightBundle` in `src/viberl/inference/base.py` with a clear comment.
Every existing server will silently ignore it (the field defaults to
None), which is the right behavior.

### Step 4 — update the factory

In `weight_sync.py`, extend `make_weight_sync`:
```python
if mode == "my_mode":
    return MyStrategy()
```

### Step 5 — tests

`tests/test_weight_sync.py`. Test:

- Your strategy's `mode` attribute matches the literal.
- `apply` rejects bundles with other modes.
- `apply` dispatches to the right server method.
- `apply` updates the server version when it succeeds.

## The universal rule

Each of these extension points is a Protocol, a Literal, and a factory
branch. Nothing else changes. If your addition needs to touch code
outside `src/viberl/<subsystem>/<yourname>.py`, `src/viberl/core/config.py`,
and `src/viberl/trainer.py` (or `inference/weight_sync.py`), that's a
smell — likely the abstraction needs widening and we should talk about
it before merging.
