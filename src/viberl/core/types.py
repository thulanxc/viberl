"""
viberl.core.types — canonical data model for agentic RL.

The three-tier hierarchy:
    Episode — one task instance. Contains one Trajectory (single-agent)
              or many (multi-agent with a DAG — Phase 2).
        Trajectory — one agent's run through the environment: a sequence of Steps.
            Step — one model-generation + environment-feedback unit.

Every Step carries full provenance:
    - response_ids     — token ids emitted by the policy
    - logprobs         — per-token logprobs under the policy that produced them
    - model_version    — identifier for the weights used (required for IS)
    - routing_decisions (optional, MoE) — per-token expert choices; used
                         to detect train/infer routing divergence
    - sampling_mask    (optional)       — per-token top-p/top-k kept-set
                         hash; used to replay the truncation during training
    - tool_calls                        — structured tool-call records
    - reward                            — scalar; token_rewards optional

Invariants (enforced by `validate_step` and re-checked in TrajectoryBuffer.push):
    S1. len(logprobs) == len(response_ids)
    S2. if token_rewards is not None: len(token_rewards) == len(response_ids)
    S3. if routing_decisions is not None: len(routing_decisions) == len(response_ids)
    S4. model_version is a non-empty string
    S5. reward is finite

Used by: core.buffer, agent.sdk, training.losses, trainer, inference.base, env.base.
Uses: pydantic v2.
"""
from __future__ import annotations

import uuid
from math import isfinite
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from viberl.core.errors import SchemaError

# ---------------------------------------------------------------------------
# Tool calls
# ---------------------------------------------------------------------------

class ToolDef(BaseModel):
    """A declarative tool definition, handed to the agent at rollout time.

    Mirrors OpenAI's function-tool schema so we can pass it through to
    vLLM/SGLang tool-aware generation unchanged.

    Example:
        ToolDef(
            name="calculator",
            description="Evaluate a Python arithmetic expression.",
            parameters={"type": "object", "properties": {"expr": {"type": "string"}}},
        )

    For Python-function-defined tools, prefer ``ToolDef.from_function`` —
    it pulls description from the docstring and parameters from type
    hints, so you don't repeat yourself.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_function(
        cls,
        fn: Any,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> ToolDef:
        """Build a ToolDef from a Python function's signature + docstring.

        Reads ``inspect.signature(fn)`` for the parameter list +
        types and ``fn.__doc__`` for the description. Type → JSONSchema
        mapping covers the common scalars (str, int, float, bool) and
        falls back to ``"string"`` for unknown annotations.

        Resolves PEP 563 stringified annotations via
        ``typing.get_type_hints`` so functions defined in modules using
        ``from __future__ import annotations`` work correctly.

        Example:
            def calculator(expr: str) -> str:
                '''Evaluate a Python arithmetic expression.'''
                return str(eval(expr))

            tool = ToolDef.from_function(calculator)
            # tool.name = "calculator"
            # tool.description = "Evaluate a Python arithmetic expression."
            # tool.parameters = {
            #   "type": "object",
            #   "properties": {"expr": {"type": "string"}},
            #   "required": ["expr"],
            # }
        """
        import inspect
        import typing

        sig = inspect.signature(fn)
        try:
            resolved_hints = typing.get_type_hints(fn)
        except Exception:  # noqa: BLE001 — fall back to raw annotations
            resolved_hints = {}
        properties: dict[str, dict[str, Any]] = {}
        required: list[str] = []
        for pname, p in sig.parameters.items():
            if pname == "self":
                continue
            annot = resolved_hints.get(pname, p.annotation)
            if annot is inspect.Parameter.empty:
                annot = str
            properties[pname] = _annotation_to_json_schema(annot)
            if p.default is inspect.Parameter.empty:
                required.append(pname)
        params: dict[str, Any] = {
            "type": "object",
            "properties": properties,
        }
        if required:
            params["required"] = required
        if description is None:
            description = (fn.__doc__ or "").strip().splitlines()[0] if fn.__doc__ else ""
        return cls(
            name=name or fn.__name__,
            description=description,
            parameters=params,
        )


_SCALAR_JSON_TYPE = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    type(None): "null",
}


def _annotation_to_json_schema(annot: Any) -> dict[str, Any]:
    """Map a Python type annotation to a JSON-Schema property dict.

    Handles the common cases the OpenAI tool schema expects:
        str / int / float / bool      → {"type": "string" / "integer" / ...}
        list[X] / List[X]             → {"type": "array", "items": <recurse on X>}
        dict[str, X] / Dict[str, X]   → {"type": "object", "additionalProperties": <recurse>}
        Optional[X] / X | None        → recurse on X (drops None branch)
        Literal["a", "b"]             → {"type": "string", "enum": ["a", "b"]}
        anything else                 → {"type": "string"} (best-effort fallback)

    The previous implementation used a flat dict lookup that returned
    "string" for every generic type. A function declared
    ``def search(query: list[str]) -> str`` was advertised to the model
    as taking a string, but the function expected a list — silent
    contract mismatch.
    """
    import typing

    if annot in _SCALAR_JSON_TYPE:
        return {"type": _SCALAR_JSON_TYPE[annot]}

    origin = typing.get_origin(annot)
    args = typing.get_args(annot)

    # Optional[X] / X | None: drop None and recurse on the remaining type.
    if origin is typing.Union or (origin is not None and origin.__name__ == "UnionType"):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _annotation_to_json_schema(non_none[0])
        # Multiple non-None branches: emit as anyOf.
        return {"anyOf": [_annotation_to_json_schema(a) for a in non_none]}

    if origin in (list, tuple, set, frozenset):
        item_t = args[0] if args else str
        return {"type": "array", "items": _annotation_to_json_schema(item_t)}

    if origin is dict:
        # JSON-Schema only describes object value types when keys are strings;
        # the value type comes from args[1] when present.
        val_t = args[1] if len(args) > 1 else str
        return {
            "type": "object",
            "additionalProperties": _annotation_to_json_schema(val_t),
        }

    if origin is typing.Literal:
        # Literal["a", "b"] → enum of strings (most common). Mixed-type
        # Literals fall back to bare enum without a type tag.
        types = {type(v) for v in args}
        if types == {str}:
            return {"type": "string", "enum": list(args)}
        if types == {int}:
            return {"type": "integer", "enum": list(args)}
        return {"enum": list(args)}

    # Unknown generic: best-effort string. Documented as the fallback.
    return {"type": "string"}


class ToolCall(BaseModel):
    """A tool call emitted by the model and (usually) its result.

    `result` is None when the call was recorded but not yet executed
    (e.g. during generation); it is populated once the tool has run.

    `id` is the unique identifier the assistant message will reference
    in the corresponding ``tool_call_id`` slot of the follow-up tool
    message. Default-generated as a short hex string when the parser
    constructs the call. Real OpenAI / HF chat templates require
    matching ``tool_call_id`` between the assistant's tool-call entry
    and the subsequent tool-result message; without one, multi-turn
    tool envs that hand history back to the model produce malformed
    prompts (this is the bug surfaced in examples/bfcl/run.py).

    Mutability contract: ``frozen=False`` is intentional — the
    caller mutates ``result`` and ``error`` AFTER the parser builds the
    call but BEFORE the wrapping ``Step`` is finalized. The only window
    in which mutation is permitted is **before the ToolCall is embedded
    in a frozen Step**. Once the Step is constructed (which happens in
    InterceptingLLM.chat), the ToolCall is effectively read-only — any
    further mutation is a bug. We do not enforce this at runtime
    because it would require a hand-off step the user has to remember;
    instead, document it loudly and rely on the convention that result-
    setting always happens in the agent loop (e.g. examples/bfcl/run.py).
    """
    model_config = ConfigDict(frozen=False, extra="forbid")  # result set post-generation

    name: str
    arguments: dict[str, Any]
    result: str | None = None
    error: str | None = None
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])


# ---------------------------------------------------------------------------
# Environment return
# ---------------------------------------------------------------------------

class EnvReturn(BaseModel):
    """What Environment.step returns after an action.

    `observation` is the next state as a string (the model's next prompt
    will be built from it). `info` is free-form metadata — never used by
    training logic, only logged.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    observation: str
    reward: float
    done: bool
    info: dict[str, Any] = Field(default_factory=dict)

    @field_validator("reward")
    @classmethod
    def _reward_finite(cls, v: float) -> float:
        if not isfinite(v):
            raise SchemaError(f"EnvReturn.reward must be finite, got {v!r}.")
        return v


# ---------------------------------------------------------------------------
# Sampling + routing provenance (Phase 2+ detection of train/infer mismatch)
# ---------------------------------------------------------------------------

class SamplingMask(BaseModel):
    """Records how the inference server truncated the vocab at each token.

    Training can replay the same truncation for a correct importance ratio.

    - method: "top_p" | "top_k" | "none"
    - params: e.g. {"p": 0.9} or {"k": 50}
    - per_token_kept_hashes: 64-bit xxhash of the kept vocab set
      for each generated token. Used to detect divergence from training-time
      softmax. None means "not recorded (trust method+params)".

    Status: ``per_token_kept_hashes`` is **experimental / Phase-3** — no
    inference server currently populates it, and no training code consumes
    it. The field is reserved for the future train/infer SamplingMask
    replay feature; until then, leaving it ``None`` is the only valid use.
    Same applies to ``Step.routing_decisions`` (MoE expert choices). Both
    fields are kept in the public API so downstream code can opt in
    without a breaking schema change later.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    method: Literal["top_p", "top_k", "none"]
    params: dict[str, float] = Field(default_factory=dict)
    per_token_kept_hashes: tuple[int, ...] | None = None


# ---------------------------------------------------------------------------
# Step / Trajectory / Episode
# ---------------------------------------------------------------------------

class Step(BaseModel):
    """One generation + env-feedback unit. See module docstring for invariants.

    Partial rollouts (generation interrupted by a weight swap) are
    represented as `viberl.rollout.continuation.PartialRolloutState` held
    separately in the TrajectoryBuffer's partial slot, NOT as a Step with
    a special flag. A Step always represents a fully-emitted generation.

    Example:
        Step(
            prompt_ids=[1, 2, 3],
            response_ids=[4, 5, 6],
            logprobs=[-0.1, -0.2, -0.3],
            model_version="policy-step-42",
            reward=1.0,
        )
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    # Required (S1–S5).
    # ``response_ids`` is required to be non-empty: a Step with zero
    # generated tokens has nothing for the loss to score against and
    # nothing for advantage estimation to weight, so it should never
    # enter a training batch. ``fsdp2._pad_batch`` already raises when
    # one slips through; rejecting at Step-construction surfaces the
    # bug at the producer (env, interceptor) instead of inside the
    # training backend.
    prompt_ids: list[int]
    response_ids: list[int] = Field(min_length=1)
    logprobs: list[float]
    model_version: str = Field(min_length=1)
    reward: float

    # Optional agentic fields
    tool_calls: list[ToolCall] = Field(default_factory=list)

    # Optional per-token reward (supersedes `reward` if set — length must match response_ids)
    token_rewards: list[float] | None = None

    # Optional full provenance (used by Phase 3 train/infer mismatch detection)
    routing_decisions: list[list[int]] | None = None  # [token_idx][expert_idx]
    sampling_mask: SamplingMask | None = None

    # Free-form metadata (never read by training logic — observability only)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_invariants(self) -> Step:
        n = len(self.response_ids)
        if len(self.logprobs) != n:
            raise SchemaError(
                f"Step invariant S1 violated: len(logprobs)={len(self.logprobs)} "
                f"must equal len(response_ids)={n}. Your inference server's "
                f"generate_with_metadata must return one logprob per response token. "
                f"See src/viberl/inference/base.py."
            )
        if self.token_rewards is not None and len(self.token_rewards) != n:
            raise SchemaError(
                f"Step invariant S2 violated: len(token_rewards)={len(self.token_rewards)} "
                f"must equal len(response_ids)={n}. If you only have a scalar reward, "
                f"leave token_rewards as None."
            )
        if self.routing_decisions is not None and len(self.routing_decisions) != n:
            raise SchemaError(
                f"Step invariant S3 violated: len(routing_decisions)={len(self.routing_decisions)} "
                f"must equal len(response_ids)={n}. Routing decisions are per-token."
            )
        if not isfinite(self.reward):
            raise SchemaError(f"Step invariant S5 violated: reward must be finite, got {self.reward!r}.")
        # S6: every per-token logprob and (optional) token_reward must
        # be finite. NaN/inf at this layer poisons every downstream loss
        # path (advantage normalization, ratio.exp(), KL estimators) and
        # is hard to trace back to the producer when caught at the loss
        # call site instead. The S5 reward check is already here; do
        # the same for the per-token series.
        for i, lp in enumerate(self.logprobs):
            if not isfinite(lp):
                raise SchemaError(
                    f"Step invariant S6 violated: logprobs[{i}]={lp!r} is not finite. "
                    f"Inference engine returned NaN/inf — this typically indicates "
                    f"an underflow during softmax for a sampled token outside the "
                    f"top-k logprobs window."
                )
        if self.token_rewards is not None:
            for i, r in enumerate(self.token_rewards):
                if not isfinite(r):
                    raise SchemaError(
                        f"Step invariant S6 violated: token_rewards[{i}]={r!r} is not finite."
                    )
        return self


class Trajectory(BaseModel):
    """One agent's run through an environment — a sequence of Steps.

    `steps` is ordered by turn (step 0 is the first action).
    `env_name` and `agent_name` enable grouping / filtering in the buffer.

    ``id`` is required to be a non-empty string. The buffer does NOT
    deduplicate by id — pushing the same id twice will store both copies
    (each with its own staleness). Callers that need at-most-once semantics
    must filter upstream. Document this so a future bug doesn't surprise
    the user.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    steps: list[Step]
    env_name: str = Field(min_length=1)
    agent_name: str = "default"
    # Reason the trajectory ended. Aligned with the strings rllm and
    # SkyRL use so dashboards / mixers across frameworks compare cleanly:
    #   "completed"          — env returned done=True; normal end.
    #   "max_turns"          — multi-turn loop hit AgentMeta.max_turns.
    #   "context_overflow"   — prompt+response would exceed max_model_len.
    #   "stuck_in_loop"      — repeated identical tool call detected.
    #   "bad_output"         — model output unparseable / format-checker fail.
    #   "tool_error"         — tool execution raised + couldn't recover.
    #   "aborted"            — engine aborted (incl. content filter).
    #   "unknown"            — default when caller didn't classify.
    # Loss-side code uses this to opt out of training on broken
    # trajectories (don't teach the policy "produce broken output → 0").
    finish_reason: Literal[
        "completed", "max_turns", "context_overflow",
        "stuck_in_loop", "bad_output", "tool_error", "aborted", "unknown",
    ] = "unknown"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def total_reward(self) -> float:
        """Sum of scalar rewards across steps. Used by buffer metrics."""
        return sum(s.reward for s in self.steps)

    @property
    def num_turns(self) -> int:
        return len(self.steps)


class Episode(BaseModel):
    """One task instance. Holds one trajectory (single-agent) or many (multi-agent).

    For Phase 0/1: always has exactly one trajectory.
    For Phase 2+: multi-agent episodes carry a DAG describing agent dependencies.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    # ``min_length=1`` matches Trajectory.id — an empty Episode id is
    # never meaningful and would silently produce confusing log lines
    # / file names if it leaked downstream.
    id: str = Field(min_length=1)
    trajectories: list[Trajectory]
    # dag: Optional["EpisodeDAG"] = None  # Phase 2: see viberl.orchestrator.dag
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _has_trajectory(self) -> Episode:
        if not self.trajectories:
            raise SchemaError(
                "Episode must contain at least one Trajectory. "
                "If you meant an empty rollout, construct an Episode with a single "
                "empty Trajectory (steps=[]) instead."
            )
        return self


# ---------------------------------------------------------------------------
# Training batch (dataclass-compatible view over many Steps)
# ---------------------------------------------------------------------------

class StepBatch(BaseModel):
    """A batched view over Steps, ready for loss computation.

    All fields are parallel lists of the same outer length (batch size).
    Inner lists can be ragged — the loss function pads as needed.

    This is the contract between TrajectoryBuffer.sample() and
    training.losses.unified_pg_loss().

    Invariant SB1 (enforced by validator): every list-typed field has the
    same outer length (the batch size), with one escape — `model_versions`
    may be `[]` (treated as "not provided"). If non-empty it must match.
    Mismatched lengths silently corrupt advantage alignment and loss
    computation; fail fast here.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_ids: list[list[int]]
    response_ids: list[list[int]]
    old_logprobs: list[list[float]]   # logprobs the loss uses as π_old
    rewards: list[float]              # one per step; token-level handled separately
    token_rewards: list[list[float]] | None = None
    advantages: list[float] | None = None  # pre-computed by advantage estimator
    model_versions: list[str] = Field(default_factory=list)
    group_ids: list[str] | None = None     # for GRPO grouping (e.g. shared prompt id)
    # When ``recompute_old_logprobs=True`` the trainer overwrites
    # ``old_logprobs`` with the training-side recompute. We preserve the
    # ORIGINAL inference-engine logprobs here so drift metrics
    # (token_mult_prob_error, train_infer_kl) can compare them and the
    # loss can optionally use either as π_old. None when no recompute
    # has been done — old_logprobs alone holds the inference values.
    infer_logprobs: list[list[float]] | None = None
    # Authoritative version → chronological-index map produced by the
    # buffer that built this batch. Populated by ``TrajectoryBuffer.sample``.
    # Without it, the trainer would have to reconstruct an order from the
    # batch's own version strings, which over- or under-counts staleness
    # whenever the batch's first-seen-version order differs from the
    # actual update order — a footgun the loop calling OPSM stepped on
    # before this field existed. None means "buffer didn't supply one"
    # and the caller falls back to a local approximation.
    version_index: dict[str, int] | None = None

    @model_validator(mode="after")
    def _check_parallel_lengths(self) -> "StepBatch":
        n = len(self.response_ids)
        checks = {
            "prompt_ids": len(self.prompt_ids),
            "old_logprobs": len(self.old_logprobs),
            "rewards": len(self.rewards),
        }
        # `model_versions` defaults to `[]` (Field(default_factory=list)), so
        # it's never None. An empty list is legal when model_versions were
        # not provided; but if non-empty it MUST match response_ids length.
        if len(self.model_versions) > 0:
            checks["model_versions"] = len(self.model_versions)
        if self.token_rewards is not None:
            checks["token_rewards"] = len(self.token_rewards)
        if self.advantages is not None:
            checks["advantages"] = len(self.advantages)
        if self.group_ids is not None:
            checks["group_ids"] = len(self.group_ids)
        if self.infer_logprobs is not None:
            checks["infer_logprobs"] = len(self.infer_logprobs)
        for field_name, length in checks.items():
            if length != n:
                raise SchemaError(
                    f"StepBatch invariant SB1 violated: field {field_name!r} has "
                    f"length {length} but response_ids has length {n}. All "
                    f"parallel-list fields of a StepBatch must have identical "
                    f"outer length."
                )
        # Inner-length checks (SB2): per-row token-level fields must
        # match the row's response length. Outer-only checks let
        # ``StepBatch(response_ids=[[2,3]], old_logprobs=[[-0.1]])``
        # construct successfully even though the row's logprobs and
        # response have different lengths — which then silently
        # corrupts loss alignment downstream.
        for i, resp_ids in enumerate(self.response_ids):
            resp_len = len(resp_ids)
            if len(self.old_logprobs[i]) != resp_len:
                raise SchemaError(
                    f"StepBatch invariant SB2 violated: row {i} has "
                    f"len(response_ids)={resp_len} but "
                    f"len(old_logprobs)={len(self.old_logprobs[i])}. "
                    f"Per-token fields must match their row's "
                    f"response length."
                )
            if self.token_rewards is not None and len(self.token_rewards[i]) != resp_len:
                raise SchemaError(
                    f"StepBatch SB2: row {i} token_rewards length "
                    f"{len(self.token_rewards[i])} != response_ids length {resp_len}."
                )
            if self.infer_logprobs is not None and len(self.infer_logprobs[i]) != resp_len:
                raise SchemaError(
                    f"StepBatch SB2: row {i} infer_logprobs length "
                    f"{len(self.infer_logprobs[i])} != response_ids length {resp_len}."
                )
        return self

    @property
    def size(self) -> int:
        """Number of samples (B). Equivalent to len(batch.response_ids)."""
        return len(self.response_ids)


# ---------------------------------------------------------------------------
# Helpers used by the buffer and trainer
# ---------------------------------------------------------------------------

def validate_step(step: Step) -> None:
    """Re-run Step invariants. Called by TrajectoryBuffer.push as a defense in depth.

    Pydantic already checks at construction, but buffer accepts pre-built Steps
    from possibly-untrusted sources (deserialized from disk, received over RPC).
    """
    # Construct again — Pydantic re-validates. Cheap enough.
    Step.model_validate(step.model_dump())
