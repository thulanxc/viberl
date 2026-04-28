"""
viberl.agent.interceptor — InterceptingLLM: the client the @agent function talks to.

During rollout, the Trainer builds an InterceptingLLM for each episode and
passes it as the `llm` argument to the user's @agent-decorated function.
Every `llm.chat(...)` call:

1. Tokenizes the prompt (prefers an injected HF tokenizer; falls back to a
   dead-simple character-based tokenizer for CPU mock demos).
2. Calls `inference_server.generate_with_metadata(...)` (async, awaited
   from a synchronous context via the event loop the Trainer supplied).
3. Detokenizes the result back to a string.
4. Extracts tool calls from the detokenized text when the user provided
   `tools=...`.
5. **Appends a Step** to the interceptor's recorded-steps list, with full
   provenance from the GenerationResult (token ids, logprobs, model_version).

The Trainer calls `interceptor.finish(reward, env_name)` after the env
scores the episode. This assembles the recorded Steps into a Trajectory
and fills in the scalar reward.

Design decisions worth flagging:
- `llm.chat` is **sync**. User code does not have to be async. Internally
  we block on `asyncio.run_coroutine_threadsafe(coro, self._loop).result()`,
  where `self._loop` is the Trainer's main loop and the user function runs
  in a worker thread (via `asyncio.to_thread` in the Trainer).
- `llm.chat` accepts either a raw string prompt or a list of chat messages.
  The string form is convenient for single-turn envs; the list form is
  required for multi-turn tool use.
- Tool call extraction is best-effort: we look for a JSON block after any
  end-of-turn token. Production-quality tool-call parsing is engine- and
  model-specific and belongs in a future iteration.

Used by: trainer (creates per-episode), @agent functions (receive it as `llm`).
Uses: asyncio, json, re, viberl.core.types, viberl.inference.base.
"""
from __future__ import annotations

import asyncio
import json
import re
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

from viberl.core.errors import InferenceServerError
from viberl.core.types import Step, ToolCall, ToolDef, Trajectory
from viberl.inference.base import GenerationResult, InferenceServer, SamplingParams


@dataclass
class ChatResponse:
    """Return value of `llm.chat(...)`.

    `content` is the plain text the model produced (may be empty when the
    reply was entirely tool calls).
    `tool_calls` is a possibly-empty list of parsed ToolCall objects.
    `finish_reason` is the server's reported finish reason.
    """
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"


class Tokenizer:
    """Minimal tokenizer interface the interceptor uses.

    Two implementations ship:
    - `HFTokenizer` wraps a Hugging Face AutoTokenizer.
    - `SimpleMockTokenizer` maps strings to integer lists via UTF-8
      bytes, suitable for pure-CPU demo / test where no real model is loaded.

    Methods:
        encode(text)                — encode a plain string. Real models
            applied chat formatting upstream; if you have messages, use
            ``encode_messages`` instead so the chat template is applied.
        encode_messages(messages, ...) — encode an OpenAI-style message
            list with the model's chat template + add_generation_prompt.
            Real Hugging Face tokenizers route this through
            ``apply_chat_template``; the mock tokenizer falls back to
            naive flattening (good enough for CPU demos, not real
            training).
        decode(ids, *, skip_special=True) — detokenize for display.
            Pass ``skip_special=False`` when the result will be parsed
            for tool-call markers; HF tokenizers strip them otherwise.
    """

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[ToolDef] | None = None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        # Default fallback: flatten messages naively then encode. Real
        # subclasses override to use apply_chat_template.
        return self.encode(_messages_to_text(messages))

    def decode(self, ids: list[int], *, skip_special: bool = True) -> str:
        raise NotImplementedError


class HFTokenizer(Tokenizer):
    """Wraps an already-loaded `AutoTokenizer`.

    ``encode_messages`` routes through ``apply_chat_template`` so the
    model sees its native chat format (BOS, role tokens, system-prompt
    boilerplate, ...). A naive flattening would produce a prompt
    distribution the model never saw during pre-training; combined with
    ``add_special_tokens=False`` it would also drop BOS entirely.

    ``decode`` accepts ``skip_special=False`` so callers that
    parse tool-call delimiters (``<tool_call>...</tool_call>``) see them.
    The default remains ``skip_special=True`` for human-readable content.
    """

    def __init__(self, hf_tokenizer: Any) -> None:
        self._tk = hf_tokenizer

    def encode(self, text: str) -> list[int]:
        # Default for raw-string inputs preserves the prior behavior. If
        # you want BOS handling, pass messages instead and use
        # ``encode_messages``.
        return self._tk.encode(text, add_special_tokens=False)

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[ToolDef] | None = None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        # Tools are passed through HF's apply_chat_template; the
        # template is responsible for serializing them into the prompt.
        # Not all model templates accept tools — fall back gracefully
        # when they don't. The fallback still uses apply_chat_template
        # WITHOUT tools, which is strictly better than naive flattening.
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": add_generation_prompt,
        }
        if tools is not None:
            try:
                kwargs["tools"] = [t.model_dump() for t in tools]
            except Exception:  # noqa: BLE001 — tools may not be Pydantic models
                kwargs["tools"] = list(tools)
        try:
            ids = self._tk.apply_chat_template(messages, **kwargs)
        except (TypeError, ValueError):
            # The model's template doesn't accept ``tools`` (older HF
            # templates), or the message shape is unsupported. Retry
            # without tools — the prompt itself will still carry the
            # tool descriptions if the user serialized them into the
            # system message.
            kwargs.pop("tools", None)
            try:
                ids = self._tk.apply_chat_template(messages, **kwargs)
            except Exception as exc:  # noqa: BLE001 — last-resort fallback
                # Genuinely no chat template (rare for instruct models).
                # Naive flatten + encode, but ``add_special_tokens=True``
                # so the model still sees BOS. Log so silent regressions
                # are diagnosable (reviewer-suggested warning).
                import logging as _lg
                _lg.getLogger(__name__).warning(
                    "HFTokenizer.encode_messages: apply_chat_template failed "
                    "twice (with and without tools). Falling back to naive "
                    "flatten + add_special_tokens=True. The model will see a "
                    "non-canonical prompt — most instruct models expect a "
                    "real chat template. Last error: %r",
                    exc,
                )
                return self._tk.encode(_messages_to_text(messages), add_special_tokens=True)
        # apply_chat_template can return either list[int] or a torch
        # tensor depending on tokenizer version; coerce.
        if hasattr(ids, "tolist"):
            return list(ids.tolist())
        return list(ids)

    def decode(self, ids: list[int], *, skip_special: bool = True) -> str:
        return self._tk.decode(ids, skip_special_tokens=skip_special)


class SimpleMockTokenizer(Tokenizer):
    """Byte-level tokenizer. Zero deps, full UTF-8 round-trip.

    Encodes the UTF-8 byte stream (256 ids), not Unicode
    codepoints. Round-trip is exact for any string; previously surrogate
    codepoints (0xD800..0xDFFF) were dropped by ``chr``, corrupting
    text like emoji modifiers or zero-width joiners.

    Only suitable for MockInferenceServer rollouts where no real model
    interpretation is happening.
    """

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[ToolDef] | None = None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        # No chat template; flatten and encode. The mock model can't
        # interpret structure anyway, so this fidelity loss is fine.
        return self.encode(_messages_to_text(messages))

    def decode(self, ids: list[int], *, skip_special: bool = True) -> str:
        # Clamp each id into a byte (0..255). MockInferenceServer
        # generates random ids in [0, vocab_size), so most won't fit a
        # byte; ``replace`` instead of strict decode keeps the result a
        # valid string and never raises.
        clamped = bytes((max(0, min(int(i), 255)) for i in ids))
        return clamped.decode("utf-8", errors="replace")


class InterceptingLLM:
    """The `llm` argument passed into @agent functions.

    Construction is cheap; one InterceptingLLM is created per rollout episode.
    The heavy objects (inference server, tokenizer, event loop) are passed in.

    Args:
        server: the InferenceServer this interceptor dispatches to.
        tokenizer: the tokenizer used to encode prompts and decode responses.
        loop: the asyncio event loop the inference server runs on. `llm.chat`
            is sync on the outside; internally it blocks on
            `run_coroutine_threadsafe(..., loop).result()`.
        default_sampling: default SamplingParams; per-call overrides are
            layered on top.
    """

    def __init__(
        self,
        server: InferenceServer,
        tokenizer: Tokenizer,
        loop: asyncio.AbstractEventLoop,
        default_sampling: SamplingParams,
        chat_timeout_seconds: float = 300.0,
        max_model_len: int | None = None,
    ) -> None:
        self._server = server
        self._tokenizer = tokenizer
        self._loop = loop
        self._default_sampling = default_sampling
        self._steps: list[Step] = []
        self._trajectory_id = uuid.uuid4().hex
        # Guard against a hung inference server. 300 s is a deliberately
        # generous default: long-form generations on contention-heavy GPUs
        # occasionally take minutes. If chat() exceeds this, we raise an
        # InferenceServerError so the rollout fails loudly (and shows up in
        # scheduler/failed) rather than hanging a training run forever.
        self._chat_timeout_seconds = chat_timeout_seconds
        # Optional pre-flight check — if the prompt + max_tokens
        # would exceed the engine's max_model_len, raise BEFORE the
        # request goes to vLLM (which errors out with an opaque
        # "request length exceeds max_model_len" stack trace). When None,
        # we trust the engine's own check.
        self._max_model_len = max_model_len

    # ------------------------------------------------------------------
    # User-facing API — sync for user convenience
    # ------------------------------------------------------------------

    def chat(
        self,
        prompt: str | list[dict[str, Any]],
        tools: list[ToolDef] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> ChatResponse:
        """Generate one response. Records a Step as a side effect.

        `prompt` may be a plain string (treated as a user turn) or a list
        of chat-message dicts (OpenAI-style: `{"role": ..., "content": ...}`
        plus optional `tool_calls` / `name`).

        The returned ChatResponse's tool_calls field contains parsed tool
        calls if the generation emitted any recognizable JSON.
        """
        prompt_ids = _encode_prompt(self._tokenizer, prompt, tools)

        # Empty prompt would otherwise reach the engine and
        # produce an opaque error (vLLM: "Got 0 input tokens"). Catch
        # here with a typed message that names the likely cause.
        if not prompt_ids:
            raise InferenceServerError(
                "InterceptingLLM.chat: prompt encoded to 0 tokens. Common "
                "causes: empty messages list, an all-empty content field, "
                "or a tokenizer chat template that drops everything when "
                "messages is empty. Pass a non-empty prompt before calling "
                "chat()."
            )

        max_tok = max_tokens if max_tokens is not None else self._default_sampling.max_tokens
        # Check max_model_len before dispatch. When the
        # interceptor is constructed with max_model_len, we know how
        # much room the engine actually has; raise loudly with the
        # numbers in the message.
        if self._max_model_len is not None:
            if len(prompt_ids) + max_tok > self._max_model_len:
                raise InferenceServerError(
                    f"InterceptingLLM.chat: prompt_len={len(prompt_ids)} + "
                    f"max_tokens={max_tok} = {len(prompt_ids) + max_tok} "
                    f"exceeds inference.max_model_len={self._max_model_len}. "
                    f"Either shorten the prompt (truncate history), reduce "
                    f"max_tokens, or raise InferenceConfig.max_model_len."
                )

        sampling = SamplingParams(
            max_tokens=max_tok,
            temperature=temperature if temperature is not None else self._default_sampling.temperature,
            top_p=top_p if top_p is not None else self._default_sampling.top_p,
            top_k=self._default_sampling.top_k,
            stop=list(self._default_sampling.stop),
            tools=tools,
        )

        result = self._call_server([prompt_ids], sampling)[0]

        # Decode WITHOUT skipping special tokens for tool-call
        # parsing — many models emit ``<tool_call>...</tool_call>``
        # delimiters as special tokens and ``skip_special=True`` would
        # erase them before the regex sees them. We then decode AGAIN
        # with skip_special=True for the human-readable content.
        parsed_tool_calls: list[ToolCall] = []
        if tools:
            response_for_parse = self._tokenizer.decode(result.response_ids, skip_special=False)
            parsed_tool_calls = _parse_tool_calls(response_for_parse)
        response_text = self._tokenizer.decode(result.response_ids, skip_special=True)
        content_only = _strip_tool_call_json(response_text) if parsed_tool_calls else response_text

        # viberl-owned metadata keys MUST take precedence; engine
        # metadata is namespaced under ``engine_metadata`` so a server
        # that happens to emit a ``finish_reason`` key in its metadata
        # dict cannot shadow the GenerationResult's authoritative one.
        engine_meta = dict(result.metadata) if result.metadata else {}
        step = Step(
            prompt_ids=prompt_ids,
            response_ids=result.response_ids,
            logprobs=result.logprobs,
            model_version=result.model_version,
            reward=0.0,  # filled in by .finish() later
            tool_calls=parsed_tool_calls,
            metadata={
                "server_request_id": result.request_id,
                "finish_reason": result.finish_reason,
                "engine_metadata": engine_meta,
            },
        )
        self._steps.append(step)

        return ChatResponse(
            content=content_only,
            tool_calls=parsed_tool_calls,
            finish_reason=result.finish_reason,
        )

    # ------------------------------------------------------------------
    # Trainer-facing API
    # ------------------------------------------------------------------

    def finish(self, reward: float, env_name: str, agent_name: str = "default") -> Trajectory:
        """Wrap the recorded Steps into a Trajectory with the terminal reward.

        The terminal reward is **broadcast to every Step** in the
        trajectory (γ=1 / Monte-Carlo return). The previous behavior
        wrote the reward to the last Step only, which combined with
        per-Step advantage computation in the trainer made every
        non-final step a singleton zero-advantage sample — i.e. the
        "did I call the right tool with the right args" signal was
        lost in multi-turn rollouts (BFCL etc.).

        γ=1 is the simplest correct credit assignment for sparse
        terminal rewards; it matches verl's PPO-without-value default
        and slime's GRPO trajectory-level reward propagation. A
        per-token / discounted variant (Phase 2) can override via
        ``Step.token_rewards`` or by replacing this method.
        """
        if not self._steps:
            return Trajectory(
                id=self._trajectory_id,
                steps=[],
                env_name=env_name,
                agent_name=agent_name,
            )
        # Rebuild every Step with the trajectory's terminal reward.
        # ``model_copy(update=...)`` is the Pydantic-frozen idiom; the
        # buffer's deep-copy + revalidate path catches any invariant
        # violations downstream.
        final_steps = [s.model_copy(update={"reward": reward}) for s in self._steps]
        return Trajectory(
            id=self._trajectory_id,
            steps=final_steps,
            env_name=env_name,
            agent_name=agent_name,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _call_server(
        self,
        prompts: list[list[int]],
        sampling: SamplingParams,
    ) -> list[GenerationResult]:
        """Block the current (worker) thread until the async call completes.

        Preconditions:
        - `self._loop` is running in a different thread than the caller.
        - Calling this from the same thread as the event loop would deadlock;
          the caller (Trainer) is responsible for not doing that. The check
          below raises a clear error if it happens anyway.
        """
        if threading.current_thread() is threading.main_thread():
            # This is approximate but catches the common case of running the
            # InterceptingLLM directly from a script without a Trainer.
            # The Trainer always runs the agent fn in a worker thread.
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            if running_loop is self._loop:
                raise InferenceServerError(
                    "InterceptingLLM.chat was called from the same thread as "
                    "the inference server's event loop. This would deadlock. "
                    "The Trainer is supposed to run your @agent function in a "
                    "worker thread (via asyncio.to_thread); if you are calling "
                    "chat() directly from a script, construct the server and "
                    "interceptor with their own event loop and invoke chat() "
                    "from a different thread."
                )

        coro = self._server.generate_with_metadata(prompts, sampling)
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=self._chat_timeout_seconds)
        except TimeoutError as exc:
            # future.cancel() propagates to the underlying asyncio Task via
            # the _chain_future done callback (call_soon_threadsafe(source.cancel)).
            # The Task itself will stop at its next await point, but the
            # inference engine's in-flight request typically continues to
            # completion because we don't know its request_id yet. For
            # engines that support it, a future improvement is to stream the
            # request_id back early and call server.abort_request here.
            future.cancel()
            raise InferenceServerError(
                f"InterceptingLLM.chat timed out after "
                f"{self._chat_timeout_seconds:.0f} seconds while waiting for "
                f"the inference server. This usually means the server is hung "
                f"(NCCL/CUDA deadlock, vLLM worker crash, or a slow tool "
                f"blocking the same event loop). Increase chat_timeout_seconds "
                f"if your generations legitimately take longer, or investigate "
                f"the server with pyspy / gdb."
            ) from exc


# ---------------------------------------------------------------------------
# Plain helpers
# ---------------------------------------------------------------------------

def _encode_prompt(
    tokenizer: Tokenizer,
    prompt: str | list[dict[str, Any]],
    tools: list[ToolDef] | None,
) -> list[int]:
    """Choose the right encode entry point for the given prompt shape.

    When ``prompt`` is a chat-message list, route through
    ``encode_messages`` (which uses ``apply_chat_template`` for HF). This
    is what real models actually expect — naive ``encode(_messages_to_text)``
    omits BOS, role tokens, and the model's chat boilerplate.

    The string path stays for back-compat / single-turn envs.
    """
    if isinstance(prompt, str):
        return tokenizer.encode(prompt)
    return tokenizer.encode_messages(prompt, tools=tools, add_generation_prompt=True)


def _messages_to_text(prompt: str | list[dict[str, Any]]) -> str:
    """Flatten a prompt (string or chat-message list) into a plain text prompt.

    This is deliberately model-agnostic: we do not apply any chat template
    (which would require loading the model's tokenizer config). Real models
    driven by viberl should either:
    - call `llm.chat` with a plain string that the @agent function built
      using its own chat template, or
    - pass messages and accept that this default flattening is naive.

    The naive flattening is:
        system:
          <content>
        user:
          <content>
        assistant:
          <content>

    Good enough for the mock CPU path. Real training should upgrade.
    """
    if isinstance(prompt, str):
        return prompt
    parts: list[str] = []
    for msg in prompt:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if content:
            parts.append(f"{role}:\n{content}")
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            parts.append(f"{role}_tool_calls:\n{json.dumps(tool_calls, ensure_ascii=False)}")
    return "\n\n".join(parts)


# Prefer the explicit ``<tool_call>...</tool_call>`` delimiter
# (Qwen, Hermes, NousResearch all use this — the model is trained to emit
# it). Inside the delimiter, the payload is JSON. Falling back to a regex
# over arbitrary text was fragile because nested objects in ``arguments``
# (e.g., nested dicts, arrays) escaped ``[^{}]*``.
_TOOL_CALL_DELIM = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>",
    re.DOTALL,
)


def _parse_tool_calls(text: str) -> list[ToolCall]:
    """Extract tool calls from generated text.

    Two-stage parser:
      1. Find every ``<tool_call>...</tool_call>`` block. Inside, expect a
         JSON object with ``name`` (str) and ``arguments`` (dict).
      2. If the model emits a bare JSON object without delimiters
         (older recipes), fall back to depth-counted brace matching to
         locate balanced ``{...}`` blocks and parse those whose top-
         level shape matches a tool-call.

    The depth-counted fallback handles nested arguments (which the old
    ``[^{}]*`` regex could not). Both stages skip blocks whose JSON
    fails to decode.

    Real production-quality tool calling uses structured outputs at the
    engine level (vLLM grammar / Outlines); this remains the text-based
    fallback when the engine path isn't wired.
    """
    calls: list[ToolCall] = []
    delim_hits = list(_TOOL_CALL_DELIM.finditer(text))
    if delim_hits:
        for m in delim_hits:
            payload = m.group(1).strip()
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            tc = _maybe_build_tool_call(obj)
            if tc is not None:
                calls.append(tc)
        return calls

    # Fallback: depth-counted brace match. Stricter than the old regex —
    # we require the parsed object to have exactly the tool-call shape
    # (``name`` + ``arguments``) so prose JSON like ``{"answer": 42}``
    # doesn't get misidentified.
    for blob in _iter_balanced_braces(text):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        tc = _maybe_build_tool_call(obj)
        if tc is not None:
            calls.append(tc)
    return calls


def _maybe_build_tool_call(obj: Any) -> ToolCall | None:
    """Return a ToolCall if ``obj`` matches a recognised tool-call shape.

    Accepts three forms in the wild:
      1. Flat: ``{"name": "...", "arguments": {...}}`` (or ``"parameters"``).
      2. OpenAI tool wrapper:
         ``{"type": "function", "function": {"name": "...", "arguments": "..."}}``.
         The OpenAI / HF transformers convention serialises arguments
         as a JSON STRING; we parse it back to a dict.
      3. OpenAI tool wrapper with already-parsed arguments dict.
    """
    if not isinstance(obj, dict):
        return None
    # OpenAI wrapper: unwrap ``{"function": {...}}``.
    if obj.get("type") == "function" and isinstance(obj.get("function"), dict):
        obj = obj["function"]
    name = obj.get("name")
    args = obj.get("arguments", obj.get("parameters", {}))
    # Arguments may arrive as a JSON-encoded string (OpenAI convention).
    if isinstance(args, str):
        import json
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(name, str) or not isinstance(args, dict):
        return None
    return ToolCall(name=name, arguments=args)


def _iter_balanced_braces(text: str):
    """Yield every top-level balanced ``{...}`` substring in ``text``.

    Uses depth counting that ignores braces inside JSON strings (so a
    string like ``"value": "}"`` does not prematurely close the block).
    Does NOT validate JSON — the caller does that with json.loads.
    """
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        in_string = False
        escape = False
        start = i
        for j in range(i, n):
            ch = text[j]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    yield text[start : j + 1]
                    i = j + 1
                    break
        else:
            # No matching brace; skip the unbalanced opener and stop.
            return


def _strip_tool_call_json(text: str) -> str:
    """Remove the tool-call portion of the response, leaving only prose.

    Strategy mirrors ``_parse_tool_calls``:
      1. If ``<tool_call>...</tool_call>`` delimiters are present, strip
         only those (keeps other JSON in prose intact).
      2. Otherwise — bare-JSON fallback path — strip every balanced
         ``{...}`` block whose top-level shape matches a tool-call
         (``name`` + ``arguments``). This keeps the parsed-call set and
         the stripped-text set aligned: every call we extracted is
         removed from the visible content; every JSON we left in is
         genuinely prose.
    """
    if _TOOL_CALL_DELIM.search(text):
        return _TOOL_CALL_DELIM.sub("", text).strip()
    # Bare-JSON path: identify each tool-call-shaped block and remove
    # it. We do this by scanning balanced braces and reusing the same
    # shape check ``_maybe_build_tool_call`` performs.
    pieces: list[str] = []
    cursor = 0
    for blob in _iter_balanced_braces(text):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if _maybe_build_tool_call(obj) is None:
            continue
        # Find this blob in the text starting from cursor; remove it.
        idx = text.find(blob, cursor)
        if idx < 0:
            continue
        pieces.append(text[cursor:idx])
        cursor = idx + len(blob)
    pieces.append(text[cursor:])
    return "".join(pieces).strip()
