"""Model construction, parameter counting and resource estimation."""

from __future__ import annotations

from dataclasses import dataclass

from novarq.architecture.model import SegmentedLanguageModel
from novarq.config import ModelConfig

ARCHITECTURE_DESCRIPTIONS = {
    "baseline": "Model A - decoder-only causal transformer, attention window = segment_len",
    "memory": "Model B - baseline + adaptive recurrent memory read after the final block",
    "rim": "Model C - NOVARQ RIM-1: memory read at a configurable depth (+ optional ACT)",
}


def build_model(cfg: ModelConfig) -> SegmentedLanguageModel:
    """Build a randomly initialised model. No pretrained weights are ever loaded here."""
    cfg.validate()
    return SegmentedLanguageModel(cfg)


def count_parameters(cfg: ModelConfig) -> int:
    """Exact parameter count (instantiates the model on CPU)."""
    return build_model(cfg).num_parameters()


@dataclass(frozen=True)
class ResourceEstimate:
    parameters: int
    weights_mb: float
    optimizer_mb: float
    activations_mb: float
    total_training_mb: float
    flops_per_token: float


def estimate_resources(
    cfg: ModelConfig, batch_size: int, segments_per_sample: int, bytes_per_param: int = 4
) -> ResourceEstimate:
    """Conservative training memory estimate (fp32 weights + grads + AdamW moments + activations).

    Activation estimate per layer per token ~ (34 * d + 5 * heads * L) bytes-units * 4 (fp32),
    following Korthikanti et al. 2022 (arXiv:2205.05198) without recomputation.
    Memory models keep activations of all segments of a sample for BPTT.
    """
    n = count_parameters(cfg)
    weights = n * bytes_per_param
    grads = n * bytes_per_param
    adam = 2 * n * 4
    tokens = batch_size * segments_per_sample * cfg.segment_len
    layers = cfg.n_layers + (cfg.adaptive_compute.max_iters if cfg.adaptive_compute.enabled else 0)
    per_tok_layer = (34 * cfg.d_model + 5 * cfg.n_heads * cfg.segment_len) * 4
    acts = tokens * layers * per_tok_layer + tokens * cfg.vocab_size * 4 * 2  # logits + grad
    mb = 1024.0**2
    flops = 6.0 * n  # forward+backward approximation (Kaplan et al. 2020)
    return ResourceEstimate(
        parameters=n,
        weights_mb=weights / mb,
        optimizer_mb=(grads + adam) / mb,
        activations_mb=acts / mb,
        total_training_mb=(weights + grads + adam + acts) / mb,
        flops_per_token=flops,
    )
