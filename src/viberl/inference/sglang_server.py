"""
viberl.inference.sglang_server — SGLang-backed InferenceServer.

SGLang is an alternative to vLLM with a radix-tree prefix cache that often
wins on multi-turn agentic workloads where many episodes share prompts.

**Status (Phase 1)**: this file implements the generation path and
`swap_weights` via `colocated_state_dict` (for small models) and
`lora_adapter_only` (for LoRA runs). Cross-process weight sync
(`cuda_ipc`, `bucketed_nccl`) raises with a clear error — same as VLLMServer.
Abort/resume is a stub at present; SGLang has an `abort` API but the
safe resume semantics differ from vLLM and deserve their own testing pass.

Dependency: `sglang` is an optional extra (`pip install -e ".[sglang]"`).
Imports are lazy so non-SGLang users don't pay for it.

Used by: trainer when InferenceConfig.engine == "sglang".
Uses: core.config, core.errors, inference.base, inference.weight_sync.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any

logger = logging.getLogger(__name__)

from viberl.core.config import InferenceConfig
from viberl.core.errors import InferenceServerError
from viberl.inference.base import (
    GenerationResult,
    InferenceServer,
    LoRAAdapter,
    PartialRollout,
    SamplingParams,
    WeightBundle,
)
from viberl.inference.weight_sync import make_weight_sync


def _require_sglang():
    """Import sglang lazily; raise a teaching error if not installed."""
    try:
        import sglang  # type: ignore[import-untyped]
        return sglang
    except ImportError as exc:
        raise InferenceServerError(
            "sglang is not installed. Install the sglang extra:\n\n"
            "    pip install -e \".[sglang]\"\n\n"
            "sglang is an optional dependency; set "
            "InferenceConfig.engine='mock' for CPU tests or 'vllm' if "
            "you prefer the vLLM path."
        ) from exc


class SGLangServer:
    """InferenceServer backed by SGLang's Engine.

    Construction takes the HF model name + an InferenceConfig. The SGLang
    engine loads the model, which (for 0.5B-7B models) takes 20-60 s and
    a modest amount of GPU memory.

    The generation path uses `engine.async_generate` and requests per-token
    logprobs via `return_logprob=True`. Logprob extraction is SGLang-version-
    dependent; we try two known paths and raise a clear error if neither
    works (same defensive approach as vllm_server.py).

    Example:
        config = InferenceConfig(engine="sglang", weight_sync="colocated_state_dict")
        server = SGLangServer(model_name="Qwen/Qwen2.5-0.5B-Instruct", config=config)
        # ... use via the InferenceServer Protocol methods ...
        await server.shutdown()
    """

    def __init__(
        self,
        model_name: str,
        config: InferenceConfig,
        initial_version: str = "sglang-v0",
        model_dtype: str = "bfloat16",
    ) -> None:
        sglang = _require_sglang()
        self._config = config
        self._model_name = model_name
        self._current_version = initial_version
        self._weight_sync = make_weight_sync(config.weight_sync)
        self._sglang_module = sglang

        # SGLang's Engine is the analogue of vLLM's LLM. dtype, tp size,
        # and memory fraction are the important knobs. ``enable_memory_
        # saver=True`` lets us call ``release_memory_occupation`` /
        # ``resume_memory_occupation`` around weight swaps — SGLang's
        # equivalent of vLLM sleep_mode. Without it, colocated
        # training+inference runs OOM on the swap when the model is 7B+.
        engine_kwargs: dict[str, Any] = {
            "model_path": model_name,
            "tp_size": config.tensor_parallel_size,
            "mem_fraction_static": config.gpu_memory_utilization,
            "context_length": config.max_model_len,
            "enable_torch_compile": False,
            # Match training dtype so train/infer logprobs aren't off
            # by a precision conversion.
            "dtype": model_dtype,
            # SGLang supports automatic radix tree prefix caching; leave it on.
        }
        if getattr(config, "enable_sleep_mode", True):
            # SGLang calls this enable_memory_saver. Same purpose as vLLM
            # sleep_mode — releases KV cache during weight swaps.
            engine_kwargs["enable_memory_saver"] = True
        self._memory_saver_enabled = bool(engine_kwargs.get("enable_memory_saver", False))
        self._engine = sglang.Engine(**engine_kwargs)

        # Reader-writer concurrency around the SGLang engine. Same shape
        # as VLLMServer: many concurrent generates allowed; swap_weights
        # is exclusive and drains in-flight generates first. Without this,
        # ``update_weights_from_tensor`` can race ``engine.generate`` and
        # produce silently corrupted logits or CUDA errors.
        # Single Condition rather than (count_lock, writer_lock): the
        # two-lock variant held the count lock across an awaited writer
        # acquire, which serialized all incoming readers behind one
        # waiter when a writer was active. Mirrors the VLLMServer fix.
        self._rwlock = asyncio.Condition()
        self._reader_count = 0
        self._writer_active = False
        # See VLLMServer.__init__ for the writer-starvation rationale —
        # readers must block while a writer is queued, not just while
        # one is active.
        self._writer_waiting = 0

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

        # Snapshot version at entry so a concurrent swap_weights can't mislabel.
        version_at_entry = self._current_version

        # SGLang's async API accepts input_ids directly when we pass them.
        sampling_params: dict[str, Any] = {
            "max_new_tokens": sampling.max_tokens,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k if sampling.top_k > 0 else -1,
            "stop": list(sampling.stop) if sampling.stop else None,
        }
        if sampling.seed is not None:
            sampling_params["seed"] = sampling.seed

        async def _gen_one(ids: list[int]) -> dict[str, Any]:
            return await asyncio.to_thread(
                self._engine.generate,
                input_ids=ids,
                sampling_params=sampling_params,
                return_logprob=True,
            )

        # Reader path — see SGLangServer.__init__ for the lock contract.
        await self._reader_acquire()
        try:
            raw_outputs = await asyncio.gather(*[_gen_one(ids) for ids in prompts])
        finally:
            await self._reader_release()
        results: list[GenerationResult] = []
        for out in raw_outputs:
            response_ids, logprobs = _extract_sglang_output(out)
            if len(response_ids) != len(logprobs):
                raise InferenceServerError(
                    f"SGLangServer: got {len(response_ids)} response_ids but "
                    f"{len(logprobs)} logprobs. This mismatches Step invariant "
                    f"S1. Likely a SGLang version difference — check the "
                    f"output shape and update _extract_sglang_output. "
                    f"Log findings in experiences.md."
                )
            finish_reason = _normalize_sglang_finish(
                out.get("meta_info", {}).get("finish_reason", "stop"),
            )
            results.append(
                GenerationResult(
                    response_ids=response_ids,
                    logprobs=logprobs,
                    finish_reason=finish_reason,
                    model_version=version_at_entry,
                    request_id=uuid.uuid4().hex,
                    metadata={"sglang_meta": str(out.get("meta_info", {}))[:200]},
                )
            )
        return results

    # ---- reader-writer concurrency helpers (mirrors VLLMServer) ------
    async def _reader_acquire(self) -> None:
        """Wait for any active or queued writer, then register as a reader."""
        async with self._rwlock:
            while self._writer_active or self._writer_waiting > 0:
                await self._rwlock.wait()
            self._reader_count += 1

    async def _reader_release(self) -> None:
        async with self._rwlock:
            self._reader_count -= 1
            if self._reader_count == 0:
                self._rwlock.notify_all()

    async def _writer_acquire(self) -> None:
        async with self._rwlock:
            self._writer_waiting += 1
            try:
                while self._writer_active or self._reader_count > 0:
                    await self._rwlock.wait()
                self._writer_active = True
            finally:
                self._writer_waiting -= 1

    async def _writer_release(self) -> None:
        async with self._rwlock:
            self._writer_active = False
            self._rwlock.notify_all()

    async def swap_weights(self, weights: WeightBundle) -> None:
        # Writer: exclude all readers. Without this, concurrent generate
        # + update_weights_from_tensor races inside the SGLang engine
        # produce undefined behaviour (we've seen NaN logprobs).
        await self._writer_acquire()
        try:
            # Release KV cache before reload when memory_saver is on, so
            # 7B+ colocated runs don't OOM on the swap. Mirrors the vLLM
            # sleep/wake_up pattern.
            if self._memory_saver_enabled:
                try:
                    await asyncio.to_thread(self._engine.release_memory_occupation)
                except Exception as exc:  # noqa: BLE001 — release is best-effort
                    logger.warning(
                        "SGLangServer.swap_weights: release_memory_occupation "
                        "failed: %r — continuing without KV release. May OOM "
                        "on the weight load that follows.", exc,
                    )
            try:
                await self._weight_sync.apply(self, weights)
                # Flush the radix-tree prefix cache after weight load.
                # Otherwise stale KV blocks tied to the old weights can
                # match a fresh prefix and produce silently wrong tokens
                # (sgl-project/sglang#15246, #12099). flush_cache is
                # idempotent and cheap.
                # flush_cache occasionally returns 503 / non-200 when
                # there are pending requests. Retry with a small sleep
                # — slime's pattern (60 retries × 1s) is the upper bound;
                # we use 5 retries × 0.5s because viberl holds the
                # writer-lock and there shouldn't be many in-flight
                # requests left.
                flushed = False
                last_exc: Exception | None = None
                for attempt in range(5):
                    try:
                        await asyncio.to_thread(self._engine.flush_cache)
                        flushed = True
                        break
                    except Exception as exc:  # noqa: BLE001
                        last_exc = exc
                        if attempt < 4:
                            await asyncio.sleep(0.5)
                if not flushed:
                    # Continuing past flush_cache failure leaves the
                    # radix tree holding KV blocks indexed under the
                    # OLD weights — a fresh prompt that prefix-matches
                    # picks up stale logprobs (sgl-project/sglang
                    # #15246, #12099). That is a silent correctness
                    # regression, NOT a degraded mode worth limping on.
                    # Raise so the run fails fast and the caller can
                    # restart with a longer retry budget or pinned
                    # SGLang version.
                    raise InferenceServerError(
                        "SGLangServer.swap_weights: flush_cache failed after 5 "
                        f"retries (last: {last_exc!r}). The radix-tree prefix "
                        "cache holds entries stamped under the old weights; "
                        "subsequent generates would silently use stale "
                        "logprobs. Re-launch the run; if this recurs, raise "
                        "the retry count or pin a known-good SGLang version."
                    ) from last_exc
            finally:
                if self._memory_saver_enabled:
                    try:
                        await asyncio.to_thread(self._engine.resume_memory_occupation)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "SGLangServer.swap_weights: resume_memory_occupation "
                            "failed: %r — KV cache is in a released state, "
                            "subsequent generates will fail until restored.", exc,
                        )
        finally:
            await self._writer_release()

    async def load_lora_adapter(self, adapter: LoRAAdapter) -> None:
        raise InferenceServerError(
            "SGLangServer.load_lora_adapter: SGLang's LoRA load API "
            "requires the adapter as a file path or HF repo; wrap your "
            "LoRA extract + temp-file-write before calling this method. "
            "Phase 2 will ship a clean wrapper; for now, use "
            "weight_sync='colocated_state_dict' for LoRA runs on SGLang."
        )

    async def abort_request(self, request_id: str) -> PartialRollout | None:
        # SGLang has an abort endpoint, but PartialRollout production needs
        # KV cache handle extraction that's Phase 2 work.
        return None

    async def resume_from_prefix(
        self,
        partial: PartialRollout,
        new_model_version: str,
    ) -> GenerationResult:
        raise InferenceServerError(
            "SGLangServer.resume_from_prefix is Phase 2 work. Use the "
            "fresh-request code path via generate_with_metadata with "
            "the concatenated prompt (the rollout.scheduler does this)."
        )

    async def shutdown(self) -> None:
        if self._engine is not None:
            try:
                self._engine.shutdown()
            except Exception:
                pass
            self._engine = None  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # WeightSync hooks
    # ------------------------------------------------------------------

    def set_version(self, version: str) -> None:
        self._current_version = version

    @property
    def current_version(self) -> str:
        return self._current_version

    async def _apply_colocated_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load full state_dict into SGLang's model in-process.

        Same-process assumption as VLLMServer. SGLang exposes
        `update_weights_from_tensor(named_tensors: list[(name, tensor)])`
        in v0.4+; if not available, raise with a clear hint.
        """
        if not hasattr(self._engine, "update_weights_from_tensor"):
            raise InferenceServerError(
                "SGLangServer._apply_colocated_state_dict: your sglang "
                "version does not expose `update_weights_from_tensor`. "
                "Upgrade to sglang>=0.4 or use weight_sync='mock' for "
                "smoke-testing."
            )
        items = list(state_dict.items())
        await asyncio.to_thread(self._engine.update_weights_from_tensor, items)

    async def _apply_lora_adapter(self, adapter_state_dict: dict[str, Any], version: str) -> None:
        raise InferenceServerError(
            "SGLangServer._apply_lora_adapter is Phase 2. Current SGLang "
            "LoRA integration expects a filesystem path; the required "
            "temp-file plumbing will land with the LoRA training backend."
        )

    async def _apply_cuda_ipc_weights(self, handles: dict[str, Any]) -> None:
        raise InferenceServerError(
            "SGLangServer._apply_cuda_ipc_weights is Phase 2 (cross-process)."
        )

    async def _apply_nccl_weights(self, endpoint: dict[str, Any]) -> None:
        raise InferenceServerError(
            "SGLangServer._apply_nccl_weights is Phase 2 (multi-node)."
        )


# -------------------- helpers ---------------------------------------

def _extract_sglang_output(out: dict[str, Any]) -> tuple[list[int], list[float]]:
    """Pull response_ids + per-token logprobs from an SGLang async_generate result.

    SGLang versions differ in where these live:
      - recent (0.4+): `out["output_ids"]` + `out["meta_info"]["output_token_logprobs"]`
      - older:         `out["token_ids"]` + `out["meta_info"]["logprobs"]`

    Each entry in the logprob list is a tuple ``(logprob, token_id,
    decoded_str)``. We keep the logprob and **verify the entry's
    token_id matches the response_ids stream at the same position**.
    Without that check, an SGLang API drift (extra/missing entries,
    re-ordered output, padded EOS) silently feeds wrong logprobs into
    every IS ratio downstream — a much harder bug to spot than a
    length mismatch.
    """
    response_ids: list[int] = list(out.get("output_ids") or out.get("token_ids") or [])
    meta = out.get("meta_info", {})
    raw_lp = meta.get("output_token_logprobs") or meta.get("logprobs") or []
    logprobs: list[float] = []
    for i, entry in enumerate(raw_lp):
        entry_token_id: int | None = None
        lp_val: float | None = None
        if isinstance(entry, (list, tuple)) and len(entry) > 0:
            lp_val = float(entry[0])
            if len(entry) > 1 and isinstance(entry[1], int):
                entry_token_id = entry[1]
        elif isinstance(entry, (int, float)):
            lp_val = float(entry)
        elif isinstance(entry, dict):
            # SGLang ≥ 0.4.6 returns {"logprob": ..., "token_id": ...}
            # under certain --enable-output-logprobs configs.
            lp = entry.get("logprob")
            if isinstance(lp, (int, float)):
                lp_val = float(lp)
            tid = entry.get("token_id")
            if isinstance(tid, int):
                entry_token_id = tid
        if lp_val is None:
            continue
        # Verify token_id alignment when the entry exposes one. We
        # tolerate the legacy 1-tuple / scalar shapes that don't carry
        # token_id (best we can do is check length downstream).
        if (
            entry_token_id is not None
            and i < len(response_ids)
            and entry_token_id != response_ids[i]
        ):
            from viberl.core.errors import InferenceServerError
            raise InferenceServerError(
                f"SGLangServer: logprob entry at position {i} has "
                f"token_id={entry_token_id} but response_ids[{i}]="
                f"{response_ids[i]}. SGLang returned mis-aligned "
                f"logprobs/output_ids; using them would silently corrupt "
                f"IS ratio + KL. Check SGLang version against the parser."
            )
        logprobs.append(lp_val)
    return response_ids, logprobs


def _normalize_sglang_finish(reason: Any) -> str:
    r = str(reason).lower()
    if "length" in r:
        return "length"
    if "stop" in r:
        return "stop"
    if "abort" in r:
        return "aborted"
    if "tool" in r:
        return "tool_calls"
    return "stop"


_: type[InferenceServer] = SGLangServer  # type: ignore[assignment,misc]
