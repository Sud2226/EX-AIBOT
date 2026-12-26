"""Helpers for notebook runtimes (Kaggle, Colab, local): storage checks and hardware-fitted configs."""

from __future__ import annotations

import dataclasses
import os
import warnings
from pathlib import Path

from novarq.config import ExperimentConfig
from novarq.training.hardware import HardwareInfo, detect_hardware, fit_batch_to_memory, memory_budget_mb

PERSISTENT_CANDIDATES = (
    ("kaggle", Path("/kaggle/working")),
    ("colab-drive", Path("/content/drive/MyDrive")),
)


def detect_platform() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or Path("/content").is_dir():
        return "colab"
    return "local"


def artifacts_root(preferred: str | None = None) -> tuple[Path, bool]:
    """Return (artifact root, is_persistent). Warns loudly when storage is not persistent."""
    if preferred:
        return Path(preferred), True
    for _name, p in PERSISTENT_CANDIDATES:
        if p.is_dir() and os.access(p, os.W_OK):
            return p / "novarq_artifacts", True
    warnings.warn(
        "No persistent storage detected. Checkpoints will be LOST when this runtime stops. "
        "On Colab mount Google Drive first; on Kaggle use /kaggle/working and save a version.",
        stacklevel=2,
    )
    return Path("artifacts"), False


def fit_config_to_hardware(cfg: ExperimentConfig, info: HardwareInfo | None = None) -> ExperimentConfig:
    """Choose device, mixed precision and micro-batch (keeping the effective batch) for this machine."""
    info = info or detect_hardware()
    segments = max(1, cfg.sample_tokens // cfg.model.segment_len)
    b, a = fit_batch_to_memory(
        cfg.model, cfg.train.batch_size, cfg.train.grad_accum_steps, segments, memory_budget_mb(info)
    )
    train = dataclasses.replace(
        cfg.train,
        device=info.device,
        mixed_precision=info.device == "cuda",
        batch_size=b,
        grad_accum_steps=a,
        num_threads=0 if info.device == "cuda" else cfg.train.num_threads,
    )
    return dataclasses.replace(cfg, train=train)
