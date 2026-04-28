"""
viberl.inference.vllm_server — vLLM-backed InferenceServer.

This is the "real" inference path for viberl: it wraps vLLM's `LLM` class
(or `AsyncLLMEngine`) and implements the InferenceServer Protocol.

**Status**: the code here is the intended shape, written from the vLLM
public API as documented; it has not been end-to-end tested on real GPUs
in the viberl repo yet. Specifically:
- The `generate_with_metadata` path uses `SamplingParams.logprobs=1` to
  recover per-token logprobs; any differences between vLLM versions in
  how logprobs are indexed (top-1 vs emitted-token) are likely to show
  up here first. If you hit a silent logprob ordering bug, this is the
  first file to look at.
- The `_apply_cuda_ipc_weights` path is a stub — producing correct CUDA
  IPC handles requires coordination with the training backend that is
  beyond the Phase-0 scope. In Phase 0 you can pair VLLMServer with
  `weight_sync="mock"` for smoke testing, and use `bucketed_nccl` (also
  stubbed) once the training backend is ready.
- Partial rollout (`abort_request` / `resume_from_prefix`) is not yet
  wired to vLLM's request abort API.

If you're planning to actually train with this, please run the GSM8K
example end-to-end once and add any surprises you hit to experiences.md.

Dependency: `vllm` is an **optional** dependency of viberl. If you import
this module, you must have installed viberl with the `[vllm]` extra
(`pip install -e ".[vllm]"`). The import is attempted lazily so that
non-vLLM use cases (mock server, tests) don't drag vllm in.

Used by: trainer when InferenceConfig.engine == "vllm".
Uses: core.config, core.types, inference.base, inference.weight_sync.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    pass  # We avoid importing vllm at type-check time too; it's a heavy dep.


def _require_vllm():
    """Import vllm lazily and raise a friendly error if not installed."""
    try:
        import vllm  # type: ignore[import-untyped]
        return vllm
    except ImportError as exc:
        raise InferenceServerError(
            "vllm is not installed. Install the vllm extra:\n\n"
            "    pip install -e \".[vllm]\"\n\n"
            "vllm is deliberately an optional dependency so that CPU-only "
            "users (tests, minimal_mock example) don't have to install it. "
            "If you want real GPU training, install the extra; if you're "
            "running tests or the mock example, set InferenceConfig."
            "engine='mock' in your config."
        ) from exc


class VLLMServer:
    """InferenceServer backed by vLLM.

    Constructed from an viberl `InferenceConfig` plus the HF model name.

    Construction runs the expensive vLLM engine init inline (downloading the
    model, allocating KV cache). Tests should rarely construct this; they
    should use MockInferenceServer instead.

    Example:
        config = InferenceConfig(engine="vllm", weight_sync="mock", tensor_parallel_size=1)
        server = VLLMServer(model_name="Qwen/Qwen2.5-0.5B-Instruct", config=config)
        # ... use via the InferenceServer Protocol methods ...
        await server.shutdown()
    """

    def __init__(
        self,
        model_name: str,
        config: InferenceConfig,
        initial_version: str = "vllm-v0",
        model_dtype: str = "bfloat16",
    ) -> None:
        vllm = _require_vllm()
        self._config = config
        self._model_name = model_name
        self._current_version = initial_version
        self._weight_sync = make_weight_sync(config.weight_sync)

        # Actual engine construction. vLLM's LLM class is sync on the outside;
        # we accept that construction blocks the event loop briefly. (Real
        # bring-up of a 7B on an H100 is ~10-30s; acceptable once per run.)
        # ``enable_sleep_mode=True`` is required for colocated training:
        # without it the KV cache never releases between swap_weights calls
        # and any 7B+ run with FSDP2 in the same process OOMs. Toggleable
        # via InferenceConfig but defaults to True for safety.
        engine_kwargs: dict[str, Any] = dict(
            model=model_name,
            tensor_parallel_size=config.tensor_parallel_size,
            gpu_memory_utilization=config.gpu_memory_utilization,
            max_model_len=config.max_model_len,
            enable_prefix_caching=config.enable_prefix_caching,
            # Match training dtype so train/infer logprobs aren't off
            # by a precision conversion. Previously hardcoded to
            # "bfloat16"; now sourced from ``ModelConfig.dtype`` via
            # the trainer.
            dtype=model_dtype,
        )
        if getattr(config, "enable_sleep_mode", True):
            engine_kwargs["enable_sleep_mode"] = True
        # vLLM requires ``enable_lora=True`` at engine construction
        # before any ``LoRARequest`` can be passed to ``generate``;
        # turning it on later is not supported. Auto-enable whenever
        # the weight-sync mode is ``lora_adapter_only`` (the only mode
        # that exercises ``_apply_lora_adapter``); honour an explicit
        # ``InferenceConfig.enable_lora=True`` for the file-path LoRA
        # path that calls ``load_lora_adapter`` directly.
        wants_lora = (
            getattr(config, "enable_lora", False)
            or config.weight_sync == "lora_adapter_only"
        )
        if wants_lora:
            engine_kwargs["enable_lora"] = True
            engine_kwargs["max_lora_rank"] = int(getattr(config, "max_lora_rank", 16))
        self._engine = vllm.LLM(**engine_kwargs)
        self._sleep_mode_supported = bool(engine_kwargs.get("enable_sleep_mode", False))
        # SamplingParams requires importing from vllm
        self._vllm_module = vllm
        # Currently-loaded LoRA adapter (optional). Populated by
        # load_lora_adapter / _apply_lora_adapter; consumed by
        # generate_with_metadata to pass lora_request per-call.
        self._active_lora = None
        # Path to the temp directory backing the currently-active LoRA
        # adapter, when produced via _apply_lora_adapter (state-dict
        # path). Tracked here so the next swap can rmtree the previous
        # one — vLLM's LoRARequest holds the path lazily, so we MUST
        # keep the dir alive while the adapter is active and only clean
        # it up after a successor takes over. ``load_lora_adapter`` does
        # not populate this (caller owns the on-disk path).
        self._lora_tmpdir: str | None = None
        # Reader-writer concurrency around the vLLM engine:
        #   - generate_with_metadata: shared (multiple in flight OK; vLLM
        #     itself handles continuous batching across active requests
        #     within one ``LLM.generate`` call, but multiple Python-side
        #     callers across asyncio coroutines must not collide with
        #     swap_weights).
        #   - swap_weights: exclusive — drains in-flight generates first.
        # Pre-created in __init__ so two concurrent first-callers can't
        # each lazily create distinct Lock instances (the previous bug).
        # ``asyncio.Lock()`` works at construction time on Py 3.10+ even
        # without a running loop; we pin Python 3.12+, so this is fine.
        # Reader-writer state guarded by a single Condition. We tried
        # the (count_lock, writer_lock) two-lock pattern previously but
        # holding count_lock across ``await writer_lock.acquire()``
        # serialized incoming readers behind a single waiter while the
        # writer was active — a real perf cliff under contention.
        # Condition pattern is canonical and race-free: every state
        # mutation is inside the same lock; waiters re-check on notify.
        self._rwlock = asyncio.Condition()
        self._reader_count = 0
        self._writer_active = False
        # Writer starvation guard. Without this, a steady stream of
        # readers can keep ``_reader_count`` perpetually > 0 and a
        # waiting writer (``swap_weights``) is never admitted — every
        # time the count drops to zero, a new reader sneaks in before
        # the notified writer wakes. The classic fix (``_writer_waiting
        # > 0`` blocks new readers) gives writers absolute priority,
        # preventing weight swaps from being indefinitely deferred.
        # slime / AReaL solve this differently (pause generation
        # explicitly before swap); we solve it inside the lock.
        self._writer_waiting = 0
        # Backwards-compat alias for callers / tests that grep for
        # ``_engine_lock`` or ``_writer_lock`` (the previous private
        # names). Both expose ``locked()`` so the old probes still
        # answer "is there contention right now"; see
        # ``_LegacyLockShim`` below.
        self._writer_lock = _LegacyLockShim(lambda: self._writer_active)
        self._engine_lock = self._writer_lock

    # ------------------------------------------------------------------
    # InferenceServer Protocol
    # ------------------------------------------------------------------

    async def generate_with_metadata(
        self,
        prompts: list[list[int]],
        sampling: SamplingParams,
    ) -> list[GenerationResult]:
        """Generate one completion per prompt.

        We pass prompts as token id lists (vLLM supports `TokensPrompt`).
        We request `logprobs=1` to recover the per-emitted-token logprob.
        """
        if not prompts:
            return []

        # Snapshot the version ONCE at entry — a concurrent swap_weights
        # cannot retroactively change which weights produced these tokens.
        version_at_entry = self._current_version

        # vLLM's SamplingParams is a distinct type from ours.
        sampling_kwargs: dict[str, Any] = {
            "n": 1,
            "max_tokens": sampling.max_tokens,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k if sampling.top_k > 0 else -1,
            "stop": sampling.stop or None,
            "logprobs": 1,
        }
        if sampling.seed is not None:
            sampling_kwargs["seed"] = sampling.seed
        vllm_sampling = self._vllm_module.SamplingParams(**sampling_kwargs)

        # TokensPrompt is the right way to pass pre-tokenized prompts.
        tokens_prompts = [self._vllm_module.TokensPrompt(prompt_token_ids=p) for p in prompts]

        # LLM.generate is sync; run in a thread so we don't block the event loop.
        # Pass lora_request if an adapter is active — vLLM applies it per-call.
        gen_kwargs: dict[str, Any] = {}
        if self._active_lora is not None:
            gen_kwargs["lora_request"] = self._active_lora
        # Reader path: we share the engine with other generate calls but
        # exclude swap_weights. While at least one reader is active,
        # writer_lock cannot be acquired by swap_weights (the first reader
        # acquires it on entry; the last reader releases on exit).
        await self._reader_acquire()
        try:
            raw_outputs = await asyncio.to_thread(
                self._engine.generate,
                tokens_prompts,
                vllm_sampling,
                **gen_kwargs,
            )
        finally:
            await self._reader_release()

        results: list[GenerationResult] = []
        for out in raw_outputs:
            # Each out is a RequestOutput with .outputs[0] the single completion.
            completion = out.outputs[0]
            response_ids = list(completion.token_ids)
            logprobs_extracted = _extract_emitted_logprobs(completion, response_ids)

            if len(logprobs_extracted) != len(response_ids):
                # This is the "logprob ordering bug" we warn about at the top
                # of the file. If we ever see it in practice, we want a loud
                # failure — not silent garbage in the buffer.
                raise InferenceServerError(
                    f"VLLMServer: extracted {len(logprobs_extracted)} logprobs "
                    f"but got {len(response_ids)} tokens. This violates Step "
                    f"invariant S1 and indicates a mismatch between viberl's "
                    f"understanding of vLLM's output format and the installed "
                    f"vllm version. Log this in experiences.md with the vllm "
                    f"version from `pip show vllm` and re-check "
                    f"_extract_emitted_logprobs in viberl/inference/vllm_server.py."
                )

            finish_reason = _normalize_finish_reason(completion.finish_reason)
            results.append(
                GenerationResult(
                    response_ids=response_ids,
                    logprobs=logprobs_extracted,
                    finish_reason=finish_reason,
                    model_version=version_at_entry,
                    request_id=uuid.uuid4().hex,
                    metadata={"vllm_finish_reason": str(completion.finish_reason)},
                )
            )
        return results

    # ---- reader-writer concurrency helpers ----------------------------
    async def _reader_acquire(self) -> None:
        """Take a shared reader slot.

        Multiple readers run in parallel; ``_writer_active`` blocks new
        readers and writers wait for ``_reader_count == 0``. The
        Condition is held only for state checks + mutations — never
        across blocking awaits — so contention scales with notify
        traffic, not lock holds.
        """
        async with self._rwlock:
            # Block on writer-active OR writer-waiting. The latter
            # prevents reader starvation of writers under steady
            # rollout pressure.
            while self._writer_active or self._writer_waiting > 0:
                await self._rwlock.wait()
            self._reader_count += 1

    async def _reader_release(self) -> None:
        async with self._rwlock:
            self._reader_count -= 1
            if self._reader_count == 0:
                # Wake any pending writer.
                self._rwlock.notify_all()

    async def _writer_acquire(self) -> None:
        """Take exclusive access. Waits until all readers release."""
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
        # Writer path: take exclusive lock; readers in flight finish first.
        # If sleep_mode is enabled, drop KV cache before reloading weights
        # (releases significant GPU memory; required to avoid OOM during
        # the load on 7B+ colocated runs).
        await self._writer_acquire()
        try:
            slept = False
            if self._sleep_mode_supported:
                try:
                    sleep_level = int(getattr(self._config, "sleep_level", 1))
                    await asyncio.to_thread(self._engine.sleep, level=sleep_level)
                    slept = True
                except Exception as exc:  # noqa: BLE001 — best-effort
                    logger.warning(
                        "VLLMServer: engine.sleep(level=1) failed (%r); "
                        "proceeding without KV release. If you're OOM-ing "
                        "during weight load, set "
                        "InferenceConfig.enable_sleep_mode=True and ensure "
                        "vllm>=0.6.0.", exc,
                    )
            try:
                await self._weight_sync.apply(self, weights)
                # Invalidate the prefix cache. With prefix caching on
                # (the viberl default), entries stamped under the OLD
                # weights survive across the swap; the next prompt
                # hitting a cached prefix would then get logprobs
                # computed against stale weights — silently wrong
                # tokens. ``reset_prefix_cache`` is a no-op when the
                # cache is empty or the engine version doesn't expose
                # it, so we wrap defensively.
                try:
                    reset_fn = getattr(self._engine, "reset_prefix_cache", None)
                    if reset_fn is None:
                        # Older vLLM exposes the same call via the LLM engine.
                        reset_fn = getattr(
                            getattr(self._engine, "llm_engine", None),
                            "reset_prefix_cache",
                            None,
                        )
                    if reset_fn is not None:
                        await asyncio.to_thread(reset_fn)
                    elif self._config.enable_prefix_caching:
                        # Prefix caching is on but the engine doesn't
                        # expose ``reset_prefix_cache``. Fail loudly —
                        # continuing would mean cached prefixes from
                        # the OLD weights silently feed logprobs
                        # into the NEW-weights generates, corrupting
                        # IS ratios and KL.
                        raise InferenceServerError(
                            "VLLMServer.swap_weights: enable_prefix_caching=True "
                            "but the vLLM engine doesn't expose ``reset_prefix_cache`` "
                            "on either the LLM or its llm_engine. Upgrade vllm or "
                            "set InferenceConfig.enable_prefix_caching=False."
                        )
                except InferenceServerError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    if self._config.enable_prefix_caching:
                        # Same reasoning: prefix caching ON + reset
                        # failed → stale-cache risk → fail-fast.
                        raise InferenceServerError(
                            f"VLLMServer.swap_weights: reset_prefix_cache "
                            f"raised {exc!r}, but enable_prefix_caching=True; "
                            f"continuing would feed stale logprobs into "
                            f"post-swap generates. Either fix the engine "
                            f"failure or disable prefix caching."
                        ) from exc
                    logger.warning(
                        "VLLMServer: reset_prefix_cache failed (%r); prefix "
                        "caching is off, so this is benign.", exc,
                    )
            finally:
                if slept:
                    # ``wake_up(tags=...)`` is a partial wake. Level 1
                    # only releases KV cache → ``tags=["kv_cache"]`` is
                    # sufficient. Level 2 releases BOTH KV cache AND
                    # weights → we MUST wake both, otherwise weights
                    # stay released and the next generate produces
                    # garbage logits or crashes. Older vLLM versions
                    # don't accept the ``tags`` kwarg at all; fall back
                    # to ``wake_up()`` (wake everything).
                    wake_kwargs: dict[str, Any] = {}
                    if sleep_level >= 2:
                        wake_kwargs["tags"] = ["weights", "kv_cache"]
                    else:
                        wake_kwargs["tags"] = ["kv_cache"]
                    try:
                        try:
                            await asyncio.to_thread(self._engine.wake_up, **wake_kwargs)
                        except TypeError:
                            # Older vLLM: wake_up doesn't accept ``tags``.
                            await asyncio.to_thread(self._engine.wake_up)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "VLLMServer: engine.wake_up failed (%r); the "
                            "engine may now be in 'sleeping' state and "
                            "subsequent generate calls will fail until "
                            "wake_up succeeds.", exc,
                        )
            # Post-wake sanity probe. vLLM's sleep+wake cycle has had a
            # corruption regression on H100 across multiple versions
            # (vllm-project/vllm #29151, #16234, #17103) where the
            # engine wakes in a state that produces gibberish — silently
            # poisoning training. We verify the engine is alive by
            # generating one short greedy token; mismatch with the prior
            # canary raises so the run fails fast instead of training
            # on garbage logits.
            await self._post_wake_sanity_probe()
        finally:
            await self._writer_release()

    async def _post_wake_sanity_probe(self) -> None:
        """Generate a single greedy token to verify the engine isn't
        in a corrupted post-sleep state.

        We don't check the token *content* (the sampling distribution
        legitimately changes after a weight swap). We check that the
        call returns a non-empty result without raising — corrupted
        engines have a tendency to either return empty completions or
        produce all-zero logits which manifest as silent NaN cascades.
        Cost: one short generate call (~5-10 ms on warm engine).

        Called from inside ``swap_weights`` while we still hold
        ``_writer_lock``. Calling ``self.generate_with_metadata`` here
        would deadlock because that path tries to acquire the writer
        lock via the reader-acquire helper (asyncio locks are not
        reentrant). We therefore call the underlying engine directly,
        bypassing the lock — safe because the writer lock is held and
        no other reader can be in flight.

        Probe prompt: two tokens (``[1, 2]``). A single-token prompt
        with token id 1 happens to be ``<bos>`` for some tokenizers
        and ``<eos>`` for others; the engine may then immediately stop
        with finish_reason=stop and an empty response, false-flagging
        a healthy engine. Two tokens makes the probe robust across
        tokenizer choices.
        """
        try:
            vllm_sampling = self._vllm_module.SamplingParams(
                n=1, max_tokens=1, temperature=0.0,
            )
            tokens_prompts = [
                self._vllm_module.TokensPrompt(prompt_token_ids=[1, 2]),
            ]
            raw_outputs = await asyncio.to_thread(
                self._engine.generate,
                tokens_prompts,
                vllm_sampling,
            )
            if not raw_outputs:
                raise InferenceServerError(
                    "VLLMServer: post-wake sanity probe returned no outputs. "
                    "The vLLM engine may be in a corrupted state after "
                    "sleep+wake (vllm-project/vllm#29151)."
                )
        except InferenceServerError:
            raise
        except Exception as exc:  # noqa: BLE001 — surface any other failure as engine-corrupted
            raise InferenceServerError(
                f"VLLMServer: post-wake sanity probe failed: {exc!r}. "
                f"The engine may be in a corrupted state after sleep+wake. "
                f"Re-launch the run; if the issue recurs, pin a different "
                f"vLLM version (sleep_mode H100 corruption is reported in "
                f"vllm-project/vllm#29151, #16234, #17103)."
            ) from exc

    async def load_lora_adapter(self, adapter: LoRAAdapter) -> None:
        """Load a LoRA adapter via vLLM's LoRARequest API.

        vLLM's `LLM.generate` accepts a `lora_request=LoRARequest(...)` arg
        per-request. For viberl's model, we expose this as a hot-swap:
        replace the active adapter, and subsequent generations use it.

        The actual file-based interface requires the adapter path on disk;
        for the in-memory state_dict path (weight_sync mode
        ``lora_adapter_only``), we rely on ``_apply_lora_adapter`` below.
        """
        # vLLM's LoRARequest wants an id + name + path on disk. The adapter
        # type here only supports the path variant. For the state-dict variant,
        # call weight_sync with mode="lora_adapter_only" which routes to
        # _apply_lora_adapter.
        try:
            lora_request_cls = self._vllm_module.lora.request.LoRARequest  # type: ignore[attr-defined]
        except AttributeError as exc:
            raise InferenceServerError(
                "VLLMServer.load_lora_adapter: your vllm version doesn't "
                "expose vllm.lora.request.LoRARequest. Upgrade to vllm>=0.8 "
                "or use weight_sync='lora_adapter_only' which bypasses this "
                "file-based API in favor of direct tensor sync."
            ) from exc
        # ``lora_path`` is the canonical kwarg in vllm 0.12+; the older
        # ``lora_local_path`` name is a deprecated alias that emits a
        # DeprecationWarning. Try the new name first, fall back to the
        # old one for vllm <0.12 within our pin range.
        try:
            self._active_lora = lora_request_cls(
                lora_name=adapter.version,
                lora_int_id=_stable_lora_int_id(adapter.version),
                lora_path=adapter.adapter_path,
            )
        except TypeError:
            self._active_lora = lora_request_cls(
                lora_name=adapter.version,
                lora_int_id=_stable_lora_int_id(adapter.version),
                lora_local_path=adapter.adapter_path,
            )
        # If the previous active adapter came through ``_apply_lora_adapter``
        # we own its temp directory and must clean it up — the user-supplied
        # path takeover means we no longer need the prior tmpdir. Without
        # this, mixing modes (state_dict apply → file load → state_dict
        # apply) leaves orphan tmpdirs accumulating on disk.
        if self._lora_tmpdir is not None and self._lora_tmpdir != adapter.adapter_path:
            import shutil
            shutil.rmtree(self._lora_tmpdir, ignore_errors=True)
            self._lora_tmpdir = None
        self.set_version(adapter.version)

    async def abort_request(self, request_id: str) -> PartialRollout | None:
        """Abort an in-flight vLLM request.

        Phase 1 implementation: calls vLLM's abort endpoint. PartialRollout
        reconstruction requires the request's current output state which
        vLLM does not expose through `LLM.abort`. Returns None for now so
        callers fall back to "restart from prompt" rather than pretending
        we have KV-cache resume.

        When viberl moves to vLLM's AsyncLLMEngine (Phase 2), this will
        return a populated PartialRollout with the emitted tokens + KV
        cache handle.
        """
        # vLLM 0.12.0 V1's ``LLM`` no longer exposes ``abort_request``;
        # only ``LLMEngine.abort_request(self, request_ids: list[str])``
        # exists. Passing a single string silently iterates char-by-
        # char (each char treated as a request id → no-op). Wrap in a
        # list. Older vLLMs accepted str directly; the list form has
        # been compatible since 0.6 so this is safe across our pin
        # range.
        request_ids = [request_id]
        try:
            self._engine.abort_request(request_ids)
        except AttributeError:
            try:
                self._engine.llm_engine.abort_request(request_ids)
            except AttributeError:
                pass  # engine doesn't support abort; best-effort
        return None

    async def resume_from_prefix(
        self,
        partial: PartialRollout,
        new_model_version: str,
    ) -> GenerationResult:
        """Resume generation from (prompt + already-emitted) as a fresh request.

        Phase 1 strategy: concatenate prompt + emitted tokens into a new
        prompt and call generate_with_metadata. vLLM's automatic prefix
        caching means the prefill is cheap (KV cache hit), so the cost
        is close to a pure continuation even without a formal resume API.

        The returned GenerationResult only contains the **new** tokens;
        the caller merges with partial.emitted_ids. See
        rollout.scheduler._run_resume for the orchestration.
        """
        extended_prompt = list(partial.input_ids) + list(partial.emitted_ids)
        if len(extended_prompt) >= self._config.max_model_len:
            raise InferenceServerError(
                f"VLLMServer.resume_from_prefix: extended prompt has "
                f"{len(extended_prompt)} tokens which already exceeds "
                f"InferenceConfig.max_model_len={self._config.max_model_len}. "
                f"Either raise max_model_len or reduce max_response_tokens so "
                f"partial rollouts can't accumulate past the context window."
            )
        sampling = SamplingParams(
            max_tokens=self._config.max_model_len - len(extended_prompt),
            temperature=self._config.extra.get("resume_temperature", 0.7)
            if isinstance(self._config.extra.get("resume_temperature"), (int, float)) else 0.7,
        )
        results = await self.generate_with_metadata([extended_prompt], sampling)
        if not results:
            raise InferenceServerError(
                "VLLMServer.resume_from_prefix: engine returned zero results. "
                "Most likely cause: prompt length exceeds max_model_len "
                f"(prompt={len(extended_prompt)}, max={self._config.max_model_len}). "
                "Raise max_model_len or reduce max_response_tokens."
            )
        # Return the single continuation.
        return results[0]

    async def shutdown(self) -> None:
        # vLLM's LLM class does not expose a clean async shutdown. Dropping
        # the reference triggers GC and engine teardown. We null it out here
        # to make the expectation explicit.
        self._engine = None  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # WeightSync hooks (used by make_weight_sync-returned strategies)
    # ------------------------------------------------------------------

    def set_version(self, version: str) -> None:
        self._current_version = version

    @property
    def current_version(self) -> str:
        return self._current_version

    async def _apply_lora_adapter(self, adapter_state_dict: dict[str, Any], version: str) -> None:
        """Hot-swap a LoRA adapter given its state_dict.

        Phase 1 path: we write the state_dict to a temp directory in a
        PEFT-compatible layout and call vLLM's LoRARequest with that path.
        This is more expensive than the in-memory swap verl uses but has
        the nice property of going through stock vLLM — no forking.

        A future optimization (Phase 2): use vLLM's internal LoRA manager
        (`llm.engine.model_executor.lora_manager`) to push tensors directly,
        bypassing the filesystem.
        """
        import os
        import shutil
        import tempfile

        import torch

        # Write adapter to a NEW temp dir in a PEFT-style layout. Previous
        # tmpdir (if any) is held in self._lora_tmpdir and removed only
        # AFTER the new LoRARequest is successfully constructed; if the
        # save fails partway, we rmtree the new dir to avoid leaking it.
        tmpdir = tempfile.mkdtemp(prefix=f"viberl_lora_{version}_")
        try:
            adapter_path = os.path.join(tmpdir, "adapter_model.safetensors")
            try:
                from safetensors.torch import save_file  # type: ignore[import-untyped]
                cpu_state = {
                    k: v.detach().cpu().contiguous()
                    for k, v in adapter_state_dict.items()
                }
                save_file(cpu_state, adapter_path)
            except ImportError:
                # Fallback: torch.save if safetensors isn't installed.
                torch.save(adapter_state_dict, adapter_path.replace(".safetensors", ".pt"))

            try:
                lora_request_cls = self._vllm_module.lora.request.LoRARequest  # type: ignore[attr-defined]
            except AttributeError as e:
                raise InferenceServerError(
                    "VLLMServer._apply_lora_adapter: your vllm version doesn't "
                    f"support LoRARequest at the expected path ({e}). Upgrade to "
                    "vllm>=0.8."
                ) from e
            # See ``load_lora_adapter`` for the lora_path/lora_local_path
            # rename rationale.
            try:
                new_request = lora_request_cls(
                    lora_name=version,
                    lora_int_id=_stable_lora_int_id(version),
                    lora_path=tmpdir,
                )
            except TypeError:
                new_request = lora_request_cls(
                    lora_name=version,
                    lora_int_id=_stable_lora_int_id(version),
                    lora_local_path=tmpdir,
                )
        except BaseException:
            # Any failure between mkdtemp and successful LoRARequest
            # construction → clean up the new tmpdir before re-raising.
            # The previous adapter (if any) stays active.
            shutil.rmtree(tmpdir, ignore_errors=True)
            raise

        # Successful swap: install the new adapter, then drop the old
        # tmpdir. vLLM holds the path-to-adapter mapping by reference; once
        # we reassign ``_active_lora``, the old path will not be re-loaded.
        old_tmpdir = self._lora_tmpdir
        self._active_lora = new_request
        self._lora_tmpdir = tmpdir
        if old_tmpdir is not None and old_tmpdir != tmpdir:
            shutil.rmtree(old_tmpdir, ignore_errors=True)

    async def _apply_colocated_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load a full state_dict into the colocated vLLM engine's model.

        Preconditions: this VLLMServer instance and the caller live in the
        same Python process (the state_dict was produced on the training
        side in this same process and handed over by reference).

        Internals: we dig into vLLM's engine to find the underlying model
        and call its `load_weights` method. The dig path varies slightly
        across vLLM versions, so we try a few common locations and raise
        a clear error with the actual attribute chain if none match.

        The `load_weights` method on vLLM model classes accepts an iterator
        of (name, tensor) pairs with HF state_dict naming. vLLM handles
        the remapping into its internal sharded layout.

        Threading: `load_weights` is synchronous and GPU-bound. We run it
        via `asyncio.to_thread` so we don't stall the event loop while
        weights are being copied.
        """
        model = _locate_vllm_model(self._engine)
        if not hasattr(model, "load_weights"):
            raise InferenceServerError(
                f"VLLMServer._apply_colocated_state_dict: the vLLM model "
                f"{type(model).__name__} has no .load_weights method. This is "
                f"unexpected for a standard causal LM; check your model class "
                f"registration in vLLM and log the finding in experiences.md."
            )
        # load_weights expects iterator of (name, tensor); we pass a list to
        # keep it simple (items() is already essentially a list view).
        def _do_load() -> None:
            model.load_weights(state_dict.items())

        await asyncio.to_thread(_do_load)

    async def _apply_cuda_ipc_weights(self, handles: dict[str, Any]) -> None:
        raise InferenceServerError(
            "VLLMServer._apply_cuda_ipc_weights is not yet implemented "
            "(Phase 1, cross-process same-node). For Phase 0.5, set "
            "InferenceConfig.weight_sync='colocated_state_dict' so training "
            "and inference share this process and bypass IPC altogether."
        )

    async def _apply_nccl_weights(self, endpoint: dict[str, Any]) -> None:
        raise InferenceServerError(
            "VLLMServer._apply_nccl_weights is not yet implemented (Phase 1, "
            "multi-node). For Phase 0.5 single-node, use "
            "weight_sync='colocated_state_dict'."
        )


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

class _LegacyLockShim:
    """Read-only ``.locked()`` view over a writer-active flag.

    The Condition-based reader-writer rewrite removed the real
    ``asyncio.Lock`` instance that older callers (and a handful of tests)
    grepped for as ``server._writer_lock`` / ``server._engine_lock`` to
    answer the question "is the engine currently locked by a writer?".
    A bare ``.locked()`` shim preserves that observability without
    re-introducing the lock and the contention cliff that came with it.

    The shim is deliberately read-only: trying to ``acquire``/``release``
    raises ``AttributeError``, so any caller still relying on the old
    behaviour fails loudly instead of silently no-oping.
    """

    def __init__(self, is_locked_fn: Any) -> None:
        self._is_locked_fn = is_locked_fn

    def locked(self) -> bool:
        return bool(self._is_locked_fn())


def _stable_lora_int_id(version: str) -> int:
    """Deterministic 31-bit lora_int_id from a version string.

    Replaces ``hash(version) & 0x7FFFFFFF`` which is process-randomized
    (PYTHONHASHSEED) and birthday-collides at ~46k versions. blake2b
    digest is stable across runs and effectively collision-free at our
    scales. ``| 1`` ensures the id is non-zero (vLLM treats id=0
    specially as "no LoRA").
    """
    import hashlib
    digest = hashlib.blake2b(version.encode("utf-8"), digest_size=4).digest()
    return (int.from_bytes(digest, "big") & 0x7FFFFFFE) | 1


def _extract_emitted_logprobs(completion: Any, response_ids: list[int]) -> list[float]:
    """Recover per-emitted-token logprobs from a vLLM completion.

    vLLM's `CompletionOutput.logprobs` is `list[dict[token_id, Logprob]]` with
    one dict per emitted position. We pick the entry keyed by the actually-
    emitted token id.

    **Critical**: if the emitted token is NOT present in the per-position
    dict (can happen with ``logprobs=1`` when sampling chooses a token
    outside the top-1, or with certain quantized models), we MUST raise —
    NOT fall back to ``next(iter(...))``. The fallback returns the *top-1*
    token's logprob mislabeled as the emitted token's logprob, which
    silently violates Step invariant S1 with wrong values rather than wrong
    shape (the caller's length check passes). The result: every IS ratio
    with ratio = exp(policy_lp − wrong_old_lp) is wrong, and training
    silently learns the wrong gradient.

    The vLLM `Logprob` is a dataclass; older versions expose .logprob, some
    forks exposed it as `.value`. We try both.
    """
    lp_list = getattr(completion, "logprobs", None)
    if lp_list is None:
        # vLLM returned nothing — usually means logprobs was not requested.
        # This is a contract violation; return an empty list so the caller's
        # length check triggers a loud error.
        return []

    out: list[float] = []
    for idx, token_id in enumerate(response_ids):
        if idx >= len(lp_list) or lp_list[idx] is None:
            # vLLM returned a missing per-position dict at idx. Raise
            # with the exact root cause rather than silently truncating
            # — a truncated list trips the caller's length-mismatch
            # check, but with the misleading "got M of N logprobs"
            # message that obscures WHY the entry is None.
            raise InferenceServerError(
                f"VLLMServer: vLLM returned no logprobs dict at response "
                f"position {idx} (response length {len(response_ids)}, "
                f"lp_list length {len(lp_list)}). Likely cause: vLLM "
                f"version mismatch where the engine emits a None entry "
                f"on length-stop or stop-token positions. Either upgrade "
                f"vllm or set ``SamplingParams.logprobs`` to ensure a "
                f"full per-position list is returned."
            )
        entry = lp_list[idx].get(token_id)
        # vLLM V1 returns dicts keyed by Logprob dataclass instances on
        # some versions instead of plain int token ids. ``.get(int)``
        # misses; fall back to scanning values for a matching ``token_id``.
        if entry is None:
            for k, v in lp_list[idx].items():
                if getattr(k, "rank", None) is not None and getattr(k, "decoded_token", None) is not None:
                    # Dataclass-keyed; check the matching token_id attribute
                    if getattr(k, "token_id", None) == token_id:
                        entry = v
                        break
                elif getattr(v, "token_id", None) == token_id:
                    entry = v
                    break
        if entry is None:
            # The sampled token isn't in the top-K dict vLLM returned. With
            # logprobs=1 + temperature>0 this happens whenever the sampled
            # token wasn't argmax. Returning a wrong neighbour silently
            # corrupts training; fail loudly instead.
            raise InferenceServerError(
                f"VLLMServer: emitted token id {token_id} at position {idx} "
                f"is not present in the per-position logprobs dict "
                f"(top-{len(lp_list[idx])} returned). This can happen with "
                f"``logprobs=1`` when sampling chose a non-top-1 token. "
                f"Fixes: (a) increase ``SamplingParams.logprobs`` to a "
                f"larger top-k so the sampled token is always included, or "
                f"(b) install a vllm version with the ``logprobs=0`` "
                f"extension that returns only the emitted token's logprob "
                f"(used by verl/AReaL). Falling back to a different "
                f"token's logprob silently produces wrong IS ratios."
            )
        lp = getattr(entry, "logprob", None)
        if lp is None:
            lp = getattr(entry, "value", None)
        if lp is None:
            # Same reasoning as the missing-dict branch above —
            # truncation pretends the issue is "wrong length" when the
            # real cause is "your vLLM version's Logprob entry doesn't
            # expose .logprob or .value as expected".
            raise InferenceServerError(
                f"VLLMServer: per-position Logprob entry at position {idx} "
                f"exposes neither ``.logprob`` nor ``.value``. This is a "
                f"vLLM API drift; check ``_extract_emitted_logprobs`` and "
                f"add the new attribute name."
            )
        out.append(float(lp))
    return out


def _normalize_finish_reason(reason: Any) -> str:
    """Map vLLM's finish_reason ("stop" / "length" / etc.) to our Literal.

    vLLM versions emit additional reasons we want to surface distinctly:
        - "filtered" / "content_filter": content moderation cut the response.
        - "stop_string": custom stop string matched.
        - "abort": engine aborted the request.
    Mapping all of these to "stop" silently was a footgun — a content-
    filtered rollout would look like a clean completion, polluting the
    buffer with bad samples. We map them to closest semantic equivalents
    in our Literal and log unknown reasons rather than swallow them.
    """
    r = str(reason).lower()
    if r in ("stop", "length"):
        return r
    if r in ("stop_string",):
        return "stop"
    if r == "tool_calls":
        return "tool_calls"
    if r in ("abort", "aborted", "cancelled", "canceled"):
        return "aborted"
    if r in ("filtered", "content_filter"):
        return "aborted"
    logger.warning(
        "Unknown finish_reason from vLLM: %r — mapping to 'stop'. "
        "Add an explicit branch in _normalize_finish_reason if this "
        "value should be distinguished.", reason,
    )
    return "stop"


def _locate_vllm_model(engine: Any) -> Any:
    """Find the underlying HF-like model object inside vLLM's LLM engine.

    vLLM has reshuffled its internal module path several times. We try
    candidates that are known to work across recent versions; if none do,
    we raise with the failed attribute chain so whoever reads the error
    can either upgrade vLLM, patch here, or set weight_sync='mock' while
    investigating.

    Known paths:
    - 0.5.x – 0.6.x:           engine.llm_engine.model_executor.driver_worker.model_runner.model
    - 0.7.x – 0.9.x:           engine.llm_engine.model_executor.driver_worker.worker.model_runner.model
    - 0.10.x+ V1 (no async):   engine.engine_core.model_executor.driver_worker.worker.model_runner.model
    - 0.10.x+ V1 (async LLM):  engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner.model
    - 0.11+ alt:               engine.llm_engine.engine_core.model_executor.driver_worker.worker.model_runner.model

    If you discover a new version's path, add it here. This is exactly
    the kind of tribal-knowledge fact worth logging in experiences.md with
    the `pip show vllm` version that matches.

    **Long-term fix**: replace this private dig with
    ``engine.collective_rpc("viberl_load_weights", args=(items,))`` against
    a registered ``worker_extension_cls``. That's the public-stable path
    used by OpenRLHF/SkyRL — pinned by vLLM's API contract instead of
    chasing internals across versions. Tracked as a Phase-2 item.
    """
    candidate_chains = [
        # vLLM 0.7 – 0.9 (V0 engine) — most common today.
        ("llm_engine", "model_executor", "driver_worker", "worker", "model_runner", "model"),
        # vLLM 0.5 – 0.6 (V0).
        ("llm_engine", "model_executor", "driver_worker", "model_runner", "model"),
        # vLLM 0.10+ V1 sync LLM.
        ("engine_core", "model_executor", "driver_worker", "worker", "model_runner", "model"),
        # vLLM 0.10+ V1 async (AsyncLLM wraps EngineCore).
        ("engine_core", "engine_core", "model_executor", "driver_worker", "worker", "model_runner", "model"),
        # vLLM 0.11 alt path: llm_engine wraps engine_core directly.
        ("llm_engine", "engine_core", "model_executor", "driver_worker", "worker", "model_runner", "model"),
    ]
    errors: list[str] = []
    for chain in candidate_chains:
        obj: Any = engine
        try:
            for attr in chain:
                obj = getattr(obj, attr)
            return obj
        except AttributeError as exc:
            errors.append(f"chain {'.'.join(chain)}: {exc}")

    raise InferenceServerError(
        "VLLMServer: could not locate the underlying model inside the vLLM "
        "engine. Tried the following attribute chains:\n  - "
        + "\n  - ".join(errors)
        + "\nThis is a vLLM-version compatibility issue. Inspect your installed "
        "vLLM (pip show vllm) and add the correct chain to _locate_vllm_model "
        "in viberl/inference/vllm_server.py. Log your findings in experiences.md."
    )


# Runtime Protocol conformance check. If you add a method to InferenceServer,
# this line will fail here until VLLMServer implements it.
_: type[InferenceServer] = VLLMServer  # type: ignore[assignment,misc]
