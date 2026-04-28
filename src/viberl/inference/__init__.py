"""
viberl.inference — rollout / generation.

The contract (`InferenceServer` Protocol) lives in `base.py`. Concrete
implementations (vLLM, SGLang) each live in their own file and all implement
the same Protocol, so they are swappable from config alone.
"""
from viberl.inference.base import (
    GenerationResult,
    InferenceServer,
    LoRAAdapter,
    PartialRollout,
    SamplingParams,
    WeightBundle,
)
from viberl.inference.mock_server import MockInferenceServer

__all__ = [
    "GenerationResult",
    "InferenceServer",
    "LoRAAdapter",
    "MockInferenceServer",
    "PartialRollout",
    "SamplingParams",
    "WeightBundle",
]
