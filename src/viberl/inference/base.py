"""
viberl.inference.base — the InferenceServer Protocol.

Every concrete rollout engine (vLLM, SGLang, Tinker, remote OpenAI) implements
this Protocol. Swapping engines is a config-only change; no other file imports
a specific engine class.

Key contract:
    generate_with_metadata — generate responses with full provenance:
        token ids, per-token logprobs, MoE routing decisions (when available),
        sampling truncation hashes (when available).
    swap_weights — update the serving weights; mode determines transport.
    load_lora_adapter — swap only LoRA adapters (cheap, <1ms on same node).
    abort_request / resume_from_prefix — partial rollout for long trajectories.

Used by: agent.interceptor, trainer, inference.vllm_server, inference.sglang_server.
Uses: core.types, core.config.
"""
from __future__ import annotations

from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from viberl.core.config import WeightSyncMode
from viberl.core.types import SamplingMask, ToolDef

# ---------------------------------------------------------------------------
# Value types passed across the Protocol boundary
# ---------------------------------------------------------------------------

class SamplingParams(BaseModel):
    """What the caller asks the server to do for one or more prompts."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = -1
    stop: list[str] = Field(default_factory=list)
    # Tool-aware generation (server decides whether to honor). None = no tools.
    tools: list[ToolDef] | None = None
    # Per-call seed for reproducible sampling. None means "use the
    # engine's default RNG state". Useful for CI determinism and for
    # making GRPO group members reproducible (slime seeds each sample
    # in a group with a deterministic per-sample value).
    seed: int | None = None
    # Phase 3: force the same expert-routing decisions as during training (replay).
    force_routing_decisions: list[list[int]] | None = None
    # Phase 3: force the same sampling mask (top-p/k kept set) as training.
    force_sampling_mask: SamplingMask | None = None


class GenerationResult(BaseModel):
    """One completion. Mirrors what goes into a Step.

    Fields are lined up with Step so the interceptor can build a Step from this
    result plus a few extras (reward, metadata).

    Invariant G1 (enforced by validator): len(logprobs) == len(response_ids),
    and — when provided — len(routing_decisions) == len(response_ids). The
    same shape invariant that Step enforces (S1, S3), caught at the engine
    boundary so a buggy server fails fast rather than corrupting a Step.

    model_version: the weight version that PRODUCED these tokens, captured
    at generation entry. Callers MUST use this (not ``server.current_version``)
    when stamping Step.model_version — otherwise a concurrent weight swap
    between the generation call and the Step build can mislabel the tokens.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    response_ids: list[int]
    logprobs: list[float]
    finish_reason: Literal["stop", "length", "tool_calls", "aborted"] = "stop"
    # Weight version that produced these tokens. Servers capture this at
    # entry to generate_with_metadata so it cannot be torn by a concurrent
    # weight swap. Defaults to "unknown" so test doubles are not forced to
    # maintain a version state.
    model_version: str = "unknown"
    # Optional full provenance
    routing_decisions: list[list[int]] | None = None
    sampling_mask: SamplingMask | None = None
    # Unique id so the caller can abort or resume partial rollouts
    request_id: str
    # Free-form extras the engine wants to surface (latency, cache hit, …)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_shapes(self) -> "GenerationResult":
        n = len(self.response_ids)
        if len(self.logprobs) != n:
            raise ValueError(
                f"GenerationResult invariant G1 violated: "
                f"len(logprobs)={len(self.logprobs)} must equal "
                f"len(response_ids)={n}. Your InferenceServer returned "
                f"mismatched arrays; this is almost always a version-compat "
                f"bug in the server's logprob extraction. See vllm_server.py "
                f"_extract_emitted_logprobs / sglang_server.py _extract_sglang_output."
            )
        if self.routing_decisions is not None and len(self.routing_decisions) != n:
            raise ValueError(
                f"GenerationResult: len(routing_decisions)={len(self.routing_decisions)} "
                f"must equal len(response_ids)={n}. Routing decisions are per-token."
            )
        return self


class WeightBundle(BaseModel):
    """Opaque handle to weights being transferred.

    Exactly one payload field is meaningful for a given mode; the others
    are None. Concrete WeightSync strategies know which to read and will
    raise InferenceServerError with a clear hint if the wrong combination
    is passed.

    Fields:
    - `mode`: picks the transport / the reader.
    - `version`: string id stamped onto subsequent Step.model_version.
    - `state_dict`: for mode="colocated_state_dict" or "lora_adapter_only".
      A dict[str, torch.Tensor] in HF state_dict naming. Lives in the
      training process's memory; the inference server loads it directly
      via vLLM's model.load_weights. Tensors can be CPU or GPU; vLLM
      copies as needed.
    - `cuda_ipc_handles`: Phase-2 cross-process IPC; Phase 1 stubs raise.
    - `nccl_endpoint`: Phase-2 multi-node NCCL; Phase 1 stubs raise.
    """
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    mode: WeightSyncMode
    version: str = Field(min_length=1)  # empty version corrupts buffer's _version_idx
    # Exactly one of these is meaningful for a given mode; see validator.
    state_dict: Any = None                          # colocated_state_dict / lora_adapter_only
    cuda_ipc_handles: dict[str, Any] | None = None  # Phase 2: cross-process CUDA IPC
    nccl_endpoint: dict[str, Any] | None = None     # Phase 2: multi-node NCCL

    @model_validator(mode="after")
    def _check_payload_matches_mode(self) -> "WeightBundle":
        """Require the payload field appropriate for the declared mode.

        This catches the common bug of "mode says X, but payload was set for Y"
        at bundle construction time, not at the point where the WeightSync
        strategy tries to read an empty field.
        """
        required: dict[str, str | None] = {
            "mock":                     None,
            "colocated_state_dict":     "state_dict",
            "lora_adapter_only":        "state_dict",
            "cuda_ipc":                 "cuda_ipc_handles",
            "bucketed_nccl":            "nccl_endpoint",
        }
        expected = required.get(self.mode)
        if expected is None:
            return self  # modes like "mock" don't carry a payload
        val = getattr(self, expected, None)
        if not val:
            raise ValueError(
                f"WeightBundle(mode={self.mode!r}) requires field "
                f"`{expected}` to be set and non-empty. See WeightBundle "
                f"docstring for the per-mode payload mapping."
            )
        return self


class LoRAAdapter(BaseModel):
    """LoRA-only adapter bundle for <1ms hot-swap."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(min_length=1)
    adapter_path: str = Field(min_length=1)
    rank: int = Field(gt=0)
    alpha: int = Field(gt=0)
    target_modules: list[str]


class PartialRollout(BaseModel):
    """**Engine-level** partial-generation state returned from ``InferenceServer.abort_request``.

    Scope: the inference engine only. Contains just what the engine needs to
    resume token generation (input ids, emitted ids + logprobs, an opaque
    KV-cache handle).

    **Do not confuse with** ``viberl.rollout.continuation.PartialRolloutState``,
    which wraps this engine-level state with trajectory/env context
    (trajectory_id, env_name, tools, remaining_max_tokens, …) and is what
    the scheduler stashes in the buffer. The scheduler converts an engine
    PartialRollout into a scheduler PartialRolloutState on abort.

    Phase 1 feature — engines return None from abort_request today.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str
    input_ids: list[int]
    emitted_ids: list[int]
    emitted_logprobs: list[float]
    kv_cache_handle: dict[str, Any] | None = None
    old_model_version: str


# ---------------------------------------------------------------------------
# The Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class InferenceServer(Protocol):
    """The contract every rollout engine implements. All methods are async.

    A concrete server can add private methods, but callers only touch these.

    Invariants enforced on returned GenerationResult:
        - len(response_ids) == len(logprobs)
        - finish_reason is one of the Literal values
        - request_id is unique within one server instance's lifetime

    Attributes:
        current_version: the version id of the weights currently being served.
            Stamped onto every generated Step.model_version. Changes when
            ``swap_weights`` or ``load_lora_adapter`` is called. Readers
            (interceptor, scheduler) access this via ``getattr(server,
            "current_version", "unknown")`` to stay robust against minimal
            test doubles, but every real server MUST implement it.
    """

    current_version: str

    async def generate_with_metadata(
        self,
        prompts: list[list[int]],
        sampling: SamplingParams,
    ) -> list[GenerationResult]:
        """Generate one completion per prompt. Returns results in input order."""
        ...

    async def swap_weights(self, weights: WeightBundle) -> None:
        """Replace serving weights. Implementation chooses transport per weights.mode.

        The server records `weights.version` as the active model_version; all
        subsequent generations stamp this version into their Step provenance.
        """
        ...

    async def load_lora_adapter(self, adapter: LoRAAdapter) -> None:
        """Hot-swap a LoRA adapter (Phase 1). No effect on base weights."""
        ...

    async def abort_request(self, request_id: str) -> PartialRollout | None:
        """Cancel a single in-flight generation.

        Returns a PartialRollout if the engine supports resume-from-prefix
        (Phase 1), else None. Callers MUST tolerate None and treat the
        abort as a full retry.
        """
        ...

    async def resume_from_prefix(
        self,
        partial: PartialRollout,
        new_model_version: str,
    ) -> GenerationResult:
        """Continue generation after a weight swap, using saved KV cache + prefix."""
        ...

    async def shutdown(self) -> None:
        """Release GPU memory and any child processes. Idempotent."""
        ...
