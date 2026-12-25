"""NOVARQ neural architectures (Model A baseline, Model B memory, Model C RIM-1)."""

from novarq.architecture.factory import build_model, count_parameters, estimate_resources
from novarq.architecture.memory import AdaptiveRecurrentMemory, MemoryState
from novarq.architecture.model import IGNORE_INDEX, ModelOutput, SegmentedLanguageModel

__all__ = [
    "IGNORE_INDEX",
    "AdaptiveRecurrentMemory",
    "MemoryState",
    "ModelOutput",
    "SegmentedLanguageModel",
    "build_model",
    "count_parameters",
    "estimate_resources",
]
