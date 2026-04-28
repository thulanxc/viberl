"""
viberl.training.megatron_utils.hf_convert — HF ↔ Megatron weight conversion.

Two directions:

1. **HF → Megatron (load)**: at training-start, copy the HF safetensors
   into the freshly-built Megatron ``GPTModel``. Done via ``mbridge``'s
   ``bridge.load_hf_weights(model, hf_path)`` — the third-party package
   already has tested converters for Qwen2 / Qwen3 / Llama / Mistral /
   DeepSeek. No reason to hand-roll.

2. **Megatron → HF (refit)**: at every weight-sync, gather TP-sharded
   parameters and emit them with HF naming for vLLM's ``load_weights``.
   ``mbridge`` exposes ``bridge.export_weights(model)`` for this; we
   wrap it so the result is a dict suitable for ``InferenceServer.
   swap_weights`` (matching the ``colocated_state_dict`` shape).

For pad-removal of the embedding / output_layer (vocab is padded to a
multiple of TP × 128 inside Megatron), we trim back to the HF
vocab_size after gather. Both slime and AReaL do this; if you skip it,
the vLLM side gets extra rows that don't correspond to real tokens
and the lm_head output is mis-aligned.

Used by: viberl.training.megatron.MegatronBackend.
Uses: torch, mbridge (lazy), megatron_utils.parallel.
"""
from __future__ import annotations

import logging
from collections.abc import Generator
from typing import Any

import torch

from viberl.core.errors import BackendError

logger = logging.getLogger(__name__)


def require_mbridge():
    """Lazy-import mbridge with a clear install hint on failure."""
    try:
        import mbridge  # type: ignore[import-untyped]
        return mbridge
    except ImportError as exc:
        raise BackendError(
            "mbridge is not installed. Install the megatron extra:\n\n"
            "    pip install -e \".[megatron]\"\n\n"
            "mbridge is the third-party HF↔Megatron weight bridge that "
            "viberl uses to avoid hand-rolling per-architecture weight "
            "conversion tables. verl and AReaL default to the same package."
        ) from exc


def build_bridge(model_name_or_path: str, dtype: torch.dtype) -> Any:
    """Construct an ``mbridge.AutoBridge`` for an HF model name or path.

    Returns a Bridge instance that the caller uses for both model
    construction (``bridge.get_model(...)``) and weight transfer
    (``bridge.load_hf_weights(...)`` / ``bridge.export_weights(...)``).
    """
    mbridge = require_mbridge()
    bridge = mbridge.AutoBridge.from_pretrained(model_name_or_path, dtype=dtype)
    logger.info(
        "build_bridge: mbridge bridge created for %s (dtype=%s).",
        model_name_or_path, dtype,
    )
    return bridge


def load_hf_weights_into_megatron(
    bridge: Any,
    megatron_model: Any,
    hf_path: str,
) -> None:
    """Stream HF safetensors into a constructed Megatron ``GPTModel``.

    Thin wrapper so the call site has a clear name. ``bridge.load_hf_weights``
    handles per-layer naming, GQA reshape, GLU pack, and TP shard slicing.

    Raises ``BackendError`` (not ImportError) when bridge is misconfigured —
    surfacing the friendlier hint than mbridge's stack trace.
    """
    try:
        bridge.load_hf_weights(megatron_model, hf_path)
    except Exception as exc:  # noqa: BLE001 — wrap whatever mbridge throws
        raise BackendError(
            f"load_hf_weights_into_megatron failed: {exc!r}. "
            f"Common causes: (a) mbridge version doesn't support this "
            f"model architecture (check `mbridge.AutoBridge.from_pretrained` "
            f"output), (b) the safetensors at {hf_path!r} are partially "
            f"downloaded, (c) the Megatron model was built with mismatching "
            f"tp/pp/cp sizes vs. the bridge's expectation."
        ) from exc


def export_megatron_to_hf(
    bridge: Any,
    megatron_model: Any,
    hf_vocab_size: int | None = None,
) -> dict[str, torch.Tensor]:
    """Materialize the Megatron model's weights as an HF-named dict.

    Returns a ``{hf_name: tensor}`` dict suitable for vLLM's
    ``model.load_weights(state_dict.items())``.

    The bridge handles:
        - TP all-gather (parameter is gathered across the TP group
          before yield).
        - GLU rechunk (``linear_fc1`` → ``[gate, up]``).
        - QKV split (``linear_qkv`` → ``q_proj`` / ``k_proj`` / ``v_proj``).
        - GQA-aware reshape.

    We do post-gather:
        - Embedding / output_layer pad-removal (Megatron pads vocab to
          ``round_up(hf_vocab, TP * 128)``; bridge's exporter sees the
          padded shape on some versions).

    NOTE on memory: this builds the FULL HF state dict on rank 0 (or
    on every rank, depending on the bridge implementation). For 7B
    that's ~14 GB at bf16 — OK on a 24 GB card. For 70B you want a
    streaming generator instead; the streaming path is Phase 2.
    """
    out: dict[str, torch.Tensor] = {}
    for name, tensor in _iter_export(bridge, megatron_model):
        if hf_vocab_size is not None and _is_vocab_param(name):
            tensor = _trim_vocab_padding(tensor, hf_vocab_size)
        out[name] = tensor.detach().contiguous()
    logger.info("export_megatron_to_hf: produced %d parameters.", len(out))
    return out


def _iter_export(bridge: Any, megatron_model: Any) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Iterate ``(hf_name, tensor)`` from the bridge.

    mbridge has used two API names across versions: ``export_weights``
    in newer releases, ``export_hf_weights`` in older ones (matching
    Megatron-Bridge's name). Try both before failing.
    """
    fn = (
        getattr(bridge, "export_weights", None)
        or getattr(bridge, "export_hf_weights", None)
    )
    if fn is None:
        raise BackendError(
            "mbridge bridge exposes neither ``export_weights`` nor "
            "``export_hf_weights``. Update the mbridge version or check "
            "the API surface."
        )
    yield from fn(megatron_model)


def _is_vocab_param(name: str) -> bool:
    """Whether a parameter name refers to the embedding or output projection.

    These are the only two layers whose vocab dim is padded by Megatron
    and need trimming on export.
    """
    return name.endswith("embed_tokens.weight") or name.endswith("lm_head.weight")


def _trim_vocab_padding(tensor: torch.Tensor, hf_vocab_size: int) -> torch.Tensor:
    """Slice the vocab dim back to the HF-declared size.

    Megatron pads to a multiple of ``TP * 128`` (sometimes ``* 64``)
    so per-rank shards stay aligned. The padding tokens are zeroed at
    init but participate in softmax as ``-inf`` rows; passing them
    through to vLLM produces visible zeros at indices ≥ vocab_size,
    which the inference engine treats as valid tokens (rare-but-real
    sampling artifact).
    """
    if tensor.shape[0] <= hf_vocab_size:
        return tensor
    return tensor[:hf_vocab_size].contiguous()
