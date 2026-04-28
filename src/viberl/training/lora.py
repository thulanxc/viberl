"""
viberl.training.lora — LoRA training support via PEFT.

Two responsibilities:

1. **Apply LoRA** to an HF model: `apply_lora_to_model(model, config)`
   wraps the base model in a PEFT LoraModel so that only the adapter
   tensors have gradients.

2. **Extract the adapter** for weight sync: `extract_lora_state_dict(model)`
   returns a dict of just the LoRA parameters (typically 1-50 MB even for
   a 70B base), suitable for the `lora_adapter_only` weight-sync mode.

Dependency: PEFT is an optional extra (`pip install -e ".[lora]"`).
Imports are lazy so non-LoRA users don't pay for it.

Integration with FSDP2Backend:
    if training_config.lora_enabled:
        self._model = apply_lora_to_model(self._model, training_config)
    ...
    async def get_current_weights(self):
        if self._lora_enabled and weight_sync_mode == "lora_adapter_only":
            return WeightBundle(
                mode="lora_adapter_only",
                version=self.current_version,
                state_dict=extract_lora_state_dict(self._model),
            )
        # else fall through to full state_dict path

Used by: training.fsdp2 (when lora_enabled); inference.weight_sync
(``lora_adapter_only`` mode) indirectly consumes the bundle produced here.
Uses: PEFT (optional), torch.
"""
from __future__ import annotations

from typing import Any

from viberl.core.config import TrainingConfig
from viberl.core.errors import BackendError


def _require_peft() -> Any:
    try:
        import peft  # type: ignore[import-untyped]
        return peft
    except ImportError as exc:
        raise BackendError(
            "PEFT is not installed but TrainingConfig.lora_enabled=True. "
            "Install the lora extra:\n\n"
            "    pip install -e \".[lora]\"\n\n"
            "Or set TrainingConfig.lora_enabled=False to train with full "
            "parameters."
        ) from exc


def apply_lora_to_model(model: Any, config: TrainingConfig) -> Any:
    """Wrap `model` with PEFT LoRA. Returns the PeftModel.

    The returned model has `.gradient_checkpointing_enable()` and the usual
    forward semantics; PEFT wraps the base layers transparently. Only the
    adapter tensors require grad; base model is frozen.

    Target modules default (set in TrainingConfig) is `["q_proj", "k_proj",
    "v_proj", "o_proj"]` — the attention projections. For MLP-also variants,
    extend that list in the config.
    """
    peft = _require_peft()
    lora_config = peft.LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.lora_target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    return peft.get_peft_model(model, lora_config)


def extract_lora_state_dict(peft_model: Any) -> dict[str, Any]:
    """Return a state_dict containing ONLY the LoRA adapter tensors.

    Uses PEFT's `get_peft_model_state_dict` which walks the adapter modules.
    The result is suitable for the `lora_adapter_only` weight sync mode.

    Size comparison for Qwen2.5-0.5B:
        full state_dict            ~1 GB
        LoRA adapter (rank=16)     ~4 MB
        LoRA adapter (rank=64)     ~16 MB

    The sync transport ships just this small dict instead of the full model.
    """
    peft = _require_peft()
    sd = peft.get_peft_model_state_dict(peft_model)
    if not sd:
        raise BackendError(
            "extract_lora_state_dict: PEFT returned an empty state_dict. "
            "This usually means the model was not wrapped with "
            "apply_lora_to_model() — check TrainingConfig.lora_enabled "
            "and the construction order of FSDP2Backend."
        )
    return sd


def is_lora_model(model: Any) -> bool:
    """Cheap check whether the given model is a PeftModel."""
    return model.__class__.__name__.startswith("Peft")
