"""
viberl.inference.weight_sync — weight-transfer strategies.

A WeightSync moves updated model weights from the training backend into the
live inference server after each policy update. The choice of strategy is
config-driven (``InferenceConfig.weight_sync``) and controls the tradeoff
between transfer latency, memory, and topology requirements.

Supported modes (see ``viberl.core.config.WeightSyncMode`` for the Literal):

- **mock**: no-op; records the version on the server. Used by tests and the
  ``minimal_mock`` example.
- **colocated_state_dict** (Phase 0.5 default): same-process state-dict
  handoff. Training backend hands the inference server a CPU or GPU tensor
  dict; server loads via its internal ``load_weights`` API. Zero IPC, no
  NCCL; cost is dominated by ``load_weights`` iteration (~1-3s for a 0.5B
  model on H100).
- **lora_adapter_only**: transfer only LoRA adapter tensors (usually 1-50 MB
  vs gigabytes for a full state dict). 100-1000× faster than
  ``colocated_state_dict`` when LoRA-only training.
- **cuda_ipc** (Phase 1, stub): same-node cross-process GPU-to-GPU via CUDA
  IPC handles. Raises a clear error if the target server doesn't implement
  the IPC hook.
- **bucketed_nccl** (Phase 1, stub): NCCL broadcast in ~1GB buckets for
  cross-node deployments. Same stub shape as cuda_ipc.

Every strategy does the same three-step dance:

    1. Check bundle.mode matches the expected mode for this sync.
    2. Call a server-side hook with the bundle's payload field
       (e.g. ``server._apply_colocated_state_dict(bundle.state_dict)``).
    3. Call ``server.set_version(bundle.version)`` so subsequent
       ``GenerationResult.model_version`` stamps carry the new version.

The dispatcher below keeps the per-mode differences in one data table rather
than in five near-duplicate classes. Adding a new mode is ONE row in
``_DISPATCH`` + (if needed) a new server-side hook.

Invariants:
  - Every ``apply`` records ``bundle.version`` on the server.
  - ``apply`` is idempotent for the same bundle.

Used by: inference.vllm_server, inference.sglang_server, inference.mock_server.
Uses: core.config (for WeightSyncMode), core.errors, inference.base.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from viberl.core.config import WeightSyncMode
from viberl.core.errors import InferenceServerError
from viberl.inference.base import WeightBundle


# ---------------------------------------------------------------------------
# Per-mode dispatch table
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _ModeSpec:
    """How a single WeightSyncMode dispatches onto a server.

    - hook_method: name of the async method on the server that consumes the
      payload. None means the mode has no payload-consuming hook (the `mock`
      mode only needs set_version).
    - payload_field: name of the WeightBundle field that carries the data.
      None for the `mock` mode. The WeightBundle validator already ensures
      this field is populated for modes that declare one; we re-check here
      for a clearer error if a caller bypasses the model validator.
    - pass_version: whether the hook takes (payload, version) or just
      (payload). Only `lora_adapter_only` needs the version (so the server
      can track which adapter is active).
    """
    hook_method: str | None
    payload_field: str | None
    pass_version: bool = False


_DISPATCH: dict[WeightSyncMode, _ModeSpec] = {
    "mock":                 _ModeSpec(hook_method=None,                            payload_field=None),
    "colocated_state_dict": _ModeSpec(hook_method="_apply_colocated_state_dict",   payload_field="state_dict"),
    "lora_adapter_only":    _ModeSpec(hook_method="_apply_lora_adapter",           payload_field="state_dict", pass_version=True),
    "cuda_ipc":             _ModeSpec(hook_method="_apply_cuda_ipc_weights",       payload_field="cuda_ipc_handles"),
    "bucketed_nccl":        _ModeSpec(hook_method="_apply_nccl_weights",           payload_field="nccl_endpoint"),
}


# ---------------------------------------------------------------------------
# Protocol + single implementation
# ---------------------------------------------------------------------------

@runtime_checkable
class WeightSync(Protocol):
    """The contract for weight-transfer strategies. See module docstring."""

    mode: WeightSyncMode

    async def apply(self, server: object, bundle: WeightBundle) -> None:
        """Move bundle's weights into ``server``'s live model.

        Raises ``InferenceServerError`` if ``bundle.mode != self.mode``, the
        bundle is missing the payload the mode requires, or the server does
        not implement the required hook method.
        """
        ...


class _WeightSyncDispatch:
    """One class per mode — same code, different ``mode`` attribute.

    Concrete instances are constructed via ``make_weight_sync(mode)``. The
    class is private because callers should always go through the factory;
    the public name is the ``WeightSync`` Protocol above.
    """

    def __init__(self, mode: WeightSyncMode) -> None:
        if mode not in _DISPATCH:
            raise InferenceServerError(
                f"_WeightSyncDispatch: unknown mode {mode!r}. "
                f"Supported modes: {sorted(_DISPATCH)}."
            )
        self.mode: WeightSyncMode = mode
        self._spec = _DISPATCH[mode]

    async def apply(self, server: object, bundle: WeightBundle) -> None:
        if bundle.mode != self.mode:
            raise InferenceServerError(
                f"{self.mode}: got bundle.mode={bundle.mode!r}. To use a "
                f"different transport, change InferenceConfig.weight_sync "
                f"(see viberl.core.config.WeightSyncMode)."
            )

        # Payload hook (if this mode has one). Modes without a hook (mock)
        # only need the version stamp below.
        if self._spec.hook_method is not None:
            assert self._spec.payload_field is not None, (
                "dispatch spec: hook_method without payload_field"
            )
            payload = getattr(bundle, self._spec.payload_field)
            if not payload:
                raise InferenceServerError(
                    f"{self.mode}: bundle.{self._spec.payload_field} is empty. "
                    f"See viberl.inference.base.WeightBundle docstring for the "
                    f"per-mode payload mapping."
                )
            hook = getattr(server, self._spec.hook_method, None)
            if hook is None:
                raise InferenceServerError(
                    f"{self.mode}: server {type(server).__name__} does not "
                    f"implement {self._spec.hook_method}. Add the method or "
                    f"switch to a different weight_sync mode."
                )
            if self._spec.pass_version:
                await hook(payload, bundle.version)
            else:
                await hook(payload)

        # Version stamp is universal — every viberl server exposes set_version.
        set_version = getattr(server, "set_version", None)
        if set_version is None:
            raise InferenceServerError(
                f"{self.mode}: server {type(server).__name__} does not expose "
                f"set_version(str). Every InferenceServer that receives weight "
                f"updates must implement it so subsequent GenerationResults "
                f"can stamp the new version into Step.model_version."
            )
        set_version(bundle.version)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_weight_sync(mode: WeightSyncMode) -> WeightSync:
    """Return the WeightSync strategy for the given mode.

    Example:
        >>> sync = make_weight_sync("mock")
        >>> sync.mode
        'mock'
    """
    if mode not in _DISPATCH:
        raise InferenceServerError(
            f"make_weight_sync: unknown mode={mode!r}. "
            f"Supported modes: {sorted(_DISPATCH)}. "
            f"To add one, extend _DISPATCH in viberl.inference.weight_sync."
        )
    return _WeightSyncDispatch(mode)
