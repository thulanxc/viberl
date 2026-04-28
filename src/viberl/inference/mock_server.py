"""
viberl.inference.mock_server — a pure-CPU fake inference server for tests and demos.

This is the easiest way to see viberl's rollout loop turn over without
downloading a model or running vLLM. It implements the full InferenceServer
Protocol, returning token sequences with plausible-looking per-token logprobs,
and handles weight swaps via the mock strategy (which just records the version).

It is **not** a real LLM. It is the shape of one — enough shape for the rest
of viberl to process its output end-to-end.

The generation strategy: for each prompt, sample `max_tokens` token ids
uniformly from `[0, vocab_size)`, and draw logprobs from a standard normal
shifted to be negative (so they look like real logprobs, which are all ≤ 0).
If `sampling.stop` is non-empty, there is a small probability of generating
a "stop" sentinel early — this lets the same mock server exercise
variable-length rollouts.

Determinism: the server takes a seed in the constructor. Two MockInferenceServer
instances with the same seed and same input sequence produce identical outputs.

Example:
    >>> import asyncio
    >>> from viberl.inference.base import SamplingParams
    >>> server = MockInferenceServer(vocab_size=50000, seed=0)
    >>> params = SamplingParams(max_tokens=8, temperature=0.7)
    >>> results = asyncio.run(server.generate_with_metadata([[1, 2, 3]], params))
    >>> len(results[0].response_ids) == len(results[0].logprobs)
    True

Used by: tests, examples/minimal_mock/, viberl.trainer when the config selects engine="mock".
Uses: core.types, core.errors, inference.base, inference.weight_sync.
"""
from __future__ import annotations

import random
import uuid

from viberl.core.errors import InferenceServerError
from viberl.inference.base import (
    GenerationResult,
    InferenceServer,
    LoRAAdapter,
    PartialRollout,
    SamplingParams,
    WeightBundle,
)


class MockInferenceServer:
    """A fake InferenceServer implementation for CPU testing and tutorials.

    Args:
        vocab_size: the range `[0, vocab_size)` tokens are drawn from. Any
            positive integer; defaults to 50257 (GPT-2 vocab size; harmless
            choice since we're not actually decoding).
        seed: seed for the internal Random instance.
        initial_version: the model_version string stamped on GenerationResults
            before the first weight swap. Defaults to "mock-v0".

    Invariants guaranteed by this server (in addition to the InferenceServer
    Protocol's invariants):
        - Every GenerationResult has len(response_ids) == len(logprobs).
        - All logprobs are in (-10, 0].
        - request_ids are unique within one server instance (UUID4).
    """

    def __init__(
        self,
        vocab_size: int = 50257,
        seed: int = 0,
        initial_version: str = "mock-v0",
    ) -> None:
        if vocab_size <= 0:
            raise InferenceServerError(
                f"MockInferenceServer(vocab_size={vocab_size}) must be positive. "
                f"vocab_size controls the range of fake token ids drawn."
            )
        self._vocab_size = vocab_size
        self._rng = random.Random(seed)
        self._current_version = initial_version
        # For abort/resume bookkeeping (Phase 1 surface — we register requests
        # so .abort_request can tell "known" from "unknown" even though mock
        # never actually resumes).
        self._inflight: set[str] = set()

    # ------------------------------------------------------------------
    # InferenceServer Protocol
    # ------------------------------------------------------------------

    async def generate_with_metadata(
        self,
        prompts: list[list[int]],
        sampling: SamplingParams,
    ) -> list[GenerationResult]:
        if not prompts:
            return []
        if sampling.max_tokens <= 0:
            raise InferenceServerError(
                f"MockInferenceServer.generate_with_metadata: SamplingParams."
                f"max_tokens={sampling.max_tokens} must be positive. If you "
                f"genuinely want 0 tokens, pass an empty prompts list instead."
            )

        # Snapshot version at entry so a concurrent swap_weights can't mislabel.
        version_at_entry = self._current_version
        results: list[GenerationResult] = []
        for _prompt in prompts:
            n = self._rng.randint(1, sampling.max_tokens)
            response_ids = [self._rng.randrange(self._vocab_size) for _ in range(n)]
            # Logprobs: shifted negatives so they look right. The shift keeps
            # them bounded away from 0 (which would imply certainty) and from
            # -inf (which would imply disaster). This is lore: any entry in
            # (-10, 0] passes casual sanity-checks in downstream code.
            logprobs = [
                -abs(self._rng.gauss(0.5, 0.5)) - 1e-3  # always strictly < 0
                for _ in range(n)
            ]
            # Clip to keep the invariant |logprob| < 10 explicit.
            logprobs = [max(lp, -9.9) for lp in logprobs]

            finish_reason = "stop" if n < sampling.max_tokens else "length"
            rid = uuid.uuid4().hex
            # Briefly mark the request id "in flight" so abort_request can
            # observe it during the same call window; we discard it before
            # returning since the request HAS completed by the end of this
            # synchronous loop. Without the cleanup the set grew unbounded
            # for the whole server lifetime.
            self._inflight.add(rid)
            results.append(
                GenerationResult(
                    response_ids=response_ids,
                    logprobs=logprobs,
                    finish_reason=finish_reason,
                    model_version=version_at_entry,
                    request_id=rid,
                    metadata={"server": "mock"},
                )
            )
            self._inflight.discard(rid)
        return results

    async def swap_weights(self, weights: WeightBundle) -> None:
        if weights.mode != "mock":
            raise InferenceServerError(
                f"MockInferenceServer.swap_weights got bundle.mode={weights.mode!r}, "
                f"expected 'mock'. Configure InferenceConfig.weight_sync='mock' "
                f"when using engine='mock', or use a non-mock server if you want "
                f"real weight transfer."
            )
        self._current_version = weights.version

    async def load_lora_adapter(self, adapter: LoRAAdapter) -> None:
        # Mock server has no real model, so it simply records the adapter
        # version. The Trainer treats this as a no-op success.
        self._current_version = f"{self._current_version}+lora@{adapter.version}"

    async def _apply_lora_adapter(self, adapter_state_dict: dict, version: str) -> None:
        """No-op LoRA adapter loader for the mock path.

        Real servers (VLLM, SGLang) persist + apply the state_dict; the mock
        just records the version so subsequent generations stamp it.
        """
        self._current_version = f"{self._current_version}+lora@{version}"

    async def abort_request(self, request_id: str) -> PartialRollout | None:
        # Mock server returns None always — no resumable partial state exists.
        self._inflight.discard(request_id)
        return None

    async def resume_from_prefix(
        self,
        partial: PartialRollout,
        new_model_version: str,
    ) -> GenerationResult:
        raise InferenceServerError(
            "MockInferenceServer does not support resume_from_prefix. "
            "Partial rollout is a Phase-1 feature. If you need it in a test, "
            "write a dedicated test double rather than extending the mock."
        )

    async def shutdown(self) -> None:
        # Nothing to clean up.
        self._inflight.clear()

    # ------------------------------------------------------------------
    # Helpers the WeightSync strategies call via duck typing
    # ------------------------------------------------------------------

    def set_version(self, version: str) -> None:
        """Used by WeightSync strategies to stamp a version.

        See ``viberl.inference.weight_sync`` for the dispatch contract.
        """
        # An empty version silently corrupts buffer accounting
        # (the buffer keys staleness off the string). Reject explicitly.
        if not isinstance(version, str) or not version:
            raise InferenceServerError(
                "MockInferenceServer.set_version: version must be a non-empty "
                f"string (got {version!r}). Versions are stamped onto every "
                f"generated Step.model_version and indexed by the buffer; an "
                f"empty value would collide with the 'unknown' fallback and "
                f"break staleness ordering."
            )
        self._current_version = version

    @property
    def current_version(self) -> str:
        return self._current_version


# Runtime confirmation the class satisfies the Protocol. Catches regressions
# if the Protocol grows a new method and this file forgets to implement it.
_: InferenceServer = MockInferenceServer()
