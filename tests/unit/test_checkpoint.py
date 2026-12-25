from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from novarq.architecture import build_model
from novarq.errors import CheckpointError
from novarq.training.checkpoint import CheckpointManager, load_checkpoint
from tests.conftest import tiny_model_config


def _payload(model: torch.nn.Module, cfg_dict: dict[str, object]) -> dict[str, object]:
    return {
        "model": model.state_dict(),
        "model_config": cfg_dict,
        "tokenizer_fingerprint": "x" * 64,
        "model_version": "0.0.1",
    }


def _cfg_dict() -> dict[str, object]:
    from dataclasses import asdict

    return asdict(tiny_model_config("rim"))


def test_save_validate_and_rotate(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path, keep=2)
    m = build_model(tiny_model_config("rim"))
    for step in (10, 20, 30):
        info = mgr.save(_payload(m, _cfg_dict()), step)
    assert info.step == 30
    assert sorted(p.name for p in tmp_path.glob("ckpt-*.pt")) == ["ckpt-00000020.pt", "ckpt-00000030.pt"]
    good = mgr.last_good()
    assert good is not None and good.step == 30
    assert not list(tmp_path.glob("*.tmp"))  # atomic writes leave no partial files


def test_corrupt_checkpoint_detected_and_skipped(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path, keep=3)
    m = build_model(tiny_model_config("rim"))
    mgr.save(_payload(m, _cfg_dict()), 10)
    mgr.save(_payload(m, _cfg_dict()), 20)
    newest = tmp_path / "ckpt-00000020.pt"
    data = bytearray(newest.read_bytes())
    data[len(data) // 2] ^= 0xFF
    newest.write_bytes(bytes(data))
    with pytest.raises(CheckpointError, match="corrupt"):
        load_checkpoint(newest)
    latest = mgr.latest_valid()
    assert latest is not None and latest.step == 10


def test_truncated_checkpoint_without_sidecar(tmp_path: Path) -> None:
    p = tmp_path / "ckpt-00000005.pt"
    p.write_bytes(b"not a torch file")
    with pytest.raises(CheckpointError):
        load_checkpoint(p)
    assert CheckpointManager(tmp_path).latest_valid() is None


def test_payload_requires_metadata(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError):
        CheckpointManager(tmp_path).save({"model": {}}, 1)


def test_checkpoint_loads_in_fresh_process(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path)
    m = build_model(tiny_model_config("memory")).eval()
    info = mgr.save(
        _payload(m, {**_cfg_dict(), "architecture": "memory", "memory": {**_cfg_dict()["memory"], "read_layer": -1}}), 1
    )  # type: ignore[dict-item]
    x = torch.arange(100).remainder(400)[None]
    with torch.no_grad():
        ref = m(x).logits.sum().item()
    code = (
        "import sys,torch;from novarq.training.checkpoint import load_checkpoint;"
        "from novarq.architecture import build_model;from novarq.config import model_config_from_dict;"
        f"d=load_checkpoint(r'{info.path}');m=build_model(model_config_from_dict(d['model_config']));"
        "m.load_state_dict(d['model']);m.eval();x=torch.arange(100).remainder(400)[None];"
        "print(repr(m(x).logits.sum().item()))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert abs(float(out.stdout.strip()) - ref) < 1e-3
