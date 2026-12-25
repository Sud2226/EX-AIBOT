"""Hardware detection and resource-aware batch configuration (CPU, CUDA; Kaggle/Colab friendly)."""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import asdict, dataclass

import torch

from novarq.architecture.factory import estimate_resources
from novarq.config import ModelConfig


@dataclass(frozen=True)
class HardwareInfo:
    device: str
    gpu_name: str | None
    gpu_memory_gb: float | None
    gpu_count: int
    cuda_version: str | None
    bf16_supported: bool
    cpu_count: int
    system_ram_gb: float | None
    disk_free_gb: float
    torch_version: str
    python_version: str
    platform: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _system_ram_gb() -> float | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        return round(pages * size / 1024**3, 2)
    except (ValueError, OSError, AttributeError):
        return None


def detect_hardware(path: str = ".") -> HardwareInfo:
    cuda = torch.cuda.is_available()
    name = mem = None
    bf16 = False
    if cuda:
        props = torch.cuda.get_device_properties(0)
        name = props.name
        mem = round(props.total_memory / 1024**3, 2)
        bf16 = bool(torch.cuda.is_bf16_supported())
    return HardwareInfo(
        device="cuda" if cuda else "cpu",
        gpu_name=name,
        gpu_memory_gb=mem,
        gpu_count=torch.cuda.device_count() if cuda else 0,
        cuda_version=torch.version.cuda if cuda else None,
        bf16_supported=bf16,
        cpu_count=os.cpu_count() or 1,
        system_ram_gb=_system_ram_gb(),
        disk_free_gb=round(shutil.disk_usage(path).free / 1024**3, 2),
        torch_version=torch.__version__,
        python_version=platform.python_version(),
        platform=platform.platform(),
    )


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    return torch.device(requested)


def fit_batch_to_memory(
    cfg: ModelConfig,
    batch_size: int,
    grad_accum: int,
    segments: int,
    budget_mb: float,
) -> tuple[int, int]:
    """Halve the micro-batch (doubling accumulation) until the estimate fits ``budget_mb``.

    The effective batch ``batch_size * grad_accum`` is preserved whenever possible.
    """
    b, a = batch_size, grad_accum
    while b > 1 and estimate_resources(cfg, b, segments).total_training_mb > budget_mb:
        b //= 2
        a *= 2
    return b, a


def memory_budget_mb(info: HardwareInfo, fraction: float = 0.7) -> float:
    if info.device == "cuda" and info.gpu_memory_gb is not None:
        return info.gpu_memory_gb * 1024 * fraction
    ram = info.system_ram_gb if info.system_ram_gb is not None else 4.0
    return ram * 1024 * 0.5 * fraction
