"""Typed, validated configuration objects for NOVARQ models, data and training.

All configurations are plain dataclasses that round-trip through JSON so that every
experiment can be reproduced from the file saved next to its results.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

from novarq.errors import ConfigError

CONFIG_SCHEMA_VERSION = 1

ArchitectureName = Literal["baseline", "memory", "rim"]


@dataclass(frozen=True)
class MemoryConfig:
    """Adaptive recurrent memory (see docs/04_mathematical_specification.md)."""

    num_slots: int = 16
    """Memory capacity K (number of slots)."""
    num_heads: int = 1
    """Retrieval heads. ``1`` is exactly the single-head specification."""
    read_layer: int = -1
    """Index of the block after which memory is read and fused. ``-1`` = after final block."""
    write_gate_bias: float = -1.0
    """Initial bias of the write gate. Negative values make the gate start mostly closed."""
    write_sparsity_weight: float = 0.0
    """Weight of the auxiliary loss ``mean(write_gate)`` that discourages unnecessary writes."""
    use_fusion_gate: bool = True
    """Ablation switch: if False, retrieved vectors are added without the learned gate G_s."""

    def validate(self, d_model: int, n_layers: int) -> None:
        if not 1 <= self.num_slots <= 1024:
            raise ConfigError(f"memory.num_slots must be in [1, 1024], got {self.num_slots}")
        if self.num_heads < 1 or d_model % self.num_heads != 0:
            raise ConfigError("memory.num_heads must be >= 1 and divide d_model")
        if not (self.read_layer == -1 or 0 <= self.read_layer < n_layers):
            raise ConfigError(f"memory.read_layer must be -1 or in [0, {n_layers - 1}]")
        if self.write_sparsity_weight < 0:
            raise ConfigError("memory.write_sparsity_weight must be >= 0")


@dataclass(frozen=True)
class AdaptiveComputeConfig:
    """Bounded adaptive computation over a shared refinement block (ACT-style)."""

    enabled: bool = False
    min_iters: int = 1
    max_iters: int = 4
    halt_threshold: float = 0.99
    ponder_cost: float = 0.01
    halt_bias_init: float = 1.0
    """Positive bias makes early halting the default at initialisation (stability)."""

    def validate(self) -> None:
        if not 1 <= self.min_iters <= self.max_iters <= 16:
            raise ConfigError("adaptive_compute requires 1 <= min_iters <= max_iters <= 16")
        if not 0.5 < self.halt_threshold < 1.0:
            raise ConfigError("adaptive_compute.halt_threshold must be in (0.5, 1.0)")
        if self.ponder_cost < 0:
            raise ConfigError("adaptive_compute.ponder_cost must be >= 0")


@dataclass(frozen=True)
class ModelConfig:
    architecture: ArchitectureName = "baseline"
    vocab_size: int = 8192
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512
    segment_len: int = 64
    """Tokens per segment = the attention window of every model."""
    dropout: float = 0.0
    tie_embeddings: bool = True
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    adaptive_compute: AdaptiveComputeConfig = field(default_factory=AdaptiveComputeConfig)
    model_name: str = "novarq-rim"
    model_version: str = "0.1.0"

    def validate(self) -> None:
        if self.architecture not in ("baseline", "memory", "rim"):
            raise ConfigError(f"unknown architecture {self.architecture!r}")
        if self.vocab_size < 16:
            raise ConfigError("vocab_size must be >= 16")
        if self.d_model <= 0 or self.d_model % self.n_heads != 0:
            raise ConfigError("d_model must be positive and divisible by n_heads")
        if self.n_layers < 1 or self.d_ff < 1 or self.segment_len < 2:
            raise ConfigError("n_layers, d_ff must be >= 1 and segment_len >= 2")
        if not 0.0 <= self.dropout < 1.0:
            raise ConfigError("dropout must be in [0, 1)")
        if self.architecture != "baseline":
            self.memory.validate(self.d_model, self.n_layers)
        if self.adaptive_compute.enabled and self.architecture != "rim":
            raise ConfigError("adaptive_compute is only supported by the 'rim' architecture")
        self.adaptive_compute.validate()

    @property
    def uses_memory(self) -> bool:
        return self.architecture in ("memory", "rim")


@dataclass(frozen=True)
class DataConfig:
    prepared_dir: str = "artifacts/data/tinystories_v1"
    segments_per_sample: int = 4
    layout_segment_len: int = 0
    """Segment length used to lay out synthetic tasks and sample length. ``0`` = model.segment_len.
    Lets a full-context reference model (segment_len=256) train on exactly the same samples as
    64-token-window models (layout 64 x 4)."""
    recall_fraction: float = 0.25
    reasoning_fraction: float = 0.10

    def validate(self) -> None:
        if self.segments_per_sample < 1:
            raise ConfigError("segments_per_sample must be >= 1")
        if self.layout_segment_len < 0:
            raise ConfigError("layout_segment_len must be >= 0")
        for name in ("recall_fraction", "reasoning_fraction"):
            v = getattr(self, name)
            if not 0.0 <= v < 1.0:
                raise ConfigError(f"{name} must be in [0, 1)")
        if self.recall_fraction + self.reasoning_fraction >= 1.0:
            raise ConfigError("recall_fraction + reasoning_fraction must be < 1")


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 1234
    max_steps: int = 1000
    batch_size: int = 16
    grad_accum_steps: int = 1
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup_steps: int = 50
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    explode_grad_norm: float = 1e4
    """A gradient norm above this (before clipping) is treated as a numerical failure."""
    mixed_precision: bool = False
    eval_every: int = 100
    eval_batches: int = 20
    log_every: int = 10
    checkpoint_every: int = 200
    keep_checkpoints: int = 3
    early_stopping_patience: int = 0
    """Number of evaluations without improvement before stopping. ``0`` disables."""
    device: str = "auto"
    num_threads: int = 0
    """CPU threads for torch (0 = torch default)."""
    max_wall_seconds: float = 0.0
    """Hard wall-clock budget for the run (0 = unlimited)."""

    def validate(self) -> None:
        if self.max_steps < 1 or self.batch_size < 1 or self.grad_accum_steps < 1:
            raise ConfigError("max_steps, batch_size and grad_accum_steps must be >= 1")
        if not 0 < self.min_lr <= self.lr:
            raise ConfigError("require 0 < min_lr <= lr")
        if self.warmup_steps < 0 or self.warmup_steps >= self.max_steps:
            raise ConfigError("warmup_steps must be in [0, max_steps)")
        if self.grad_clip <= 0 or self.explode_grad_norm <= self.grad_clip:
            raise ConfigError("require 0 < grad_clip < explode_grad_norm")
        if self.keep_checkpoints < 1:
            raise ConfigError("keep_checkpoints must be >= 1")
        if min(self.eval_every, self.log_every, self.checkpoint_every) < 1:
            raise ConfigError("eval_every, log_every, checkpoint_every must be >= 1")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ConfigError("device must be one of auto|cpu|cuda")


@dataclass(frozen=True)
class ExperimentConfig:
    run_name: str
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    tokenizer_dir: str = "artifacts/tokenizer/novarq-tokenizer-1"
    output_root: str = "artifacts/runs"
    parent_run: str | None = None
    notes: str = ""
    schema_version: int = CONFIG_SCHEMA_VERSION

    def validate(self) -> None:
        if not self.run_name or not all(c.isalnum() or c in "-_." for c in self.run_name):
            raise ConfigError("run_name must be non-empty and contain only [A-Za-z0-9-_.]")
        if self.schema_version != CONFIG_SCHEMA_VERSION:
            raise ConfigError(f"config schema {self.schema_version} != supported {CONFIG_SCHEMA_VERSION}")
        self.model.validate()
        self.data.validate()
        self.train.validate()
        if self.sample_tokens % self.model.segment_len and self.sample_tokens > self.model.segment_len:
            raise ConfigError("sample length must be a multiple of model.segment_len")

    @property
    def layout_segment_len(self) -> int:
        return self.data.layout_segment_len or self.model.segment_len

    @property
    def sample_tokens(self) -> int:
        return self.layout_segment_len * self.data.segments_per_sample

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")


def _build(cls: type[Any], data: dict[str, Any], where: str) -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ConfigError(f"unknown keys in {where}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key == "memory":
            kwargs[key] = _build(MemoryConfig, value, f"{where}.memory")
        elif key == "adaptive_compute":
            kwargs[key] = _build(AdaptiveComputeConfig, value, f"{where}.adaptive_compute")
        elif key == "model":
            kwargs[key] = _build(ModelConfig, value, "model")
        elif key == "data":
            kwargs[key] = _build(DataConfig, value, "data")
        elif key == "train":
            if "betas" in value:
                value = {**value, "betas": tuple(value["betas"])}
            kwargs[key] = _build(TrainConfig, value, "train")
        else:
            kwargs[key] = value
    return cls(**kwargs)


def model_config_from_dict(data: dict[str, Any]) -> ModelConfig:
    cfg: ModelConfig = _build(ModelConfig, data, "model")
    cfg.validate()
    return cfg


def experiment_config_from_dict(data: dict[str, Any]) -> ExperimentConfig:
    if "run_name" not in data:
        raise ConfigError("experiment config requires 'run_name'")
    cfg: ExperimentConfig = _build(ExperimentConfig, data, "experiment")
    cfg.validate()
    return cfg


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    try:
        data = json.loads(p.read_text())
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be an object: {p}")
    return experiment_config_from_dict(data)
