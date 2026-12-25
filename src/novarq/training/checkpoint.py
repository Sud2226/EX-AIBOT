"""Atomic, validated, rotated checkpoints with last-known-good tracking.

Guarantees
* A checkpoint file only becomes visible (renamed into place) after it is fully written + fsynced.
* Each checkpoint has a JSON sidecar with its SHA-256; files whose hash does not match are corrupt.
* A new checkpoint is validated (re-loaded into a *fresh* model, outputs compared) before it is
  recorded as last-known-good, and before any older checkpoint is deleted.
* Rotation never deletes the last-known-good checkpoint.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from novarq.architecture.factory import build_model
from novarq.config import model_config_from_dict
from novarq.errors import CheckpointError

CKPT_FORMAT_VERSION = 1
LAST_GOOD = "last_good.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


@dataclass(frozen=True)
class CheckpointInfo:
    path: Path
    step: int
    sha256: str


class CheckpointManager:
    def __init__(self, directory: str | Path, keep: int = 3) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep = max(1, keep)

    # ------------------------------------------------------------------ save
    def save(self, payload: dict[str, Any], step: int, probe: torch.Tensor | None = None) -> CheckpointInfo:
        required = {"model", "model_config", "tokenizer_fingerprint", "model_version"}
        missing = required - set(payload)
        if missing:
            raise CheckpointError(f"checkpoint payload missing keys: {sorted(missing)}")
        payload = {**payload, "format_version": CKPT_FORMAT_VERSION, "step": step}
        buf = io.BytesIO()
        torch.save(payload, buf)
        path = self.dir / f"ckpt-{step:08d}.pt"
        _atomic_write_bytes(path, buf.getvalue())
        digest = _sha256(path)
        meta = {"step": step, "sha256": digest, "file": path.name, "format_version": CKPT_FORMAT_VERSION}
        _atomic_write_bytes(path.with_suffix(".json"), json.dumps(meta, indent=2).encode())
        info = CheckpointInfo(path, step, digest)
        self.validate(info, payload["model"], probe)
        _atomic_write_bytes(self.dir / LAST_GOOD, json.dumps(meta, indent=2).encode())
        self._rotate()
        return info

    def validate(
        self, info: CheckpointInfo, reference_state: dict[str, torch.Tensor], probe: torch.Tensor | None
    ) -> None:
        """Re-load from disk into a fresh model and compare outputs with the in-memory weights."""
        loaded = load_checkpoint(info.path)
        cfg = model_config_from_dict(loaded["model_config"])
        fresh = build_model(cfg)
        fresh.load_state_dict(loaded["model"])
        if probe is None:
            probe = torch.arange(min(cfg.segment_len * 2, 32)).remainder(cfg.vocab_size)[None]
        ref = build_model(cfg)
        ref.load_state_dict({k: v.detach().cpu() for k, v in reference_state.items()})
        fresh.eval()
        ref.eval()
        with torch.no_grad():
            a = fresh(probe.cpu()).logits
            b = ref(probe.cpu()).logits
        if not torch.allclose(a, b, atol=1e-6, rtol=1e-5):
            raise CheckpointError(f"checkpoint {info.path.name} failed output validation")

    def _rotate(self) -> None:
        good = self.last_good()
        ckpts = sorted(self.dir.glob("ckpt-*.pt"))
        for p in ckpts[: -self.keep]:
            if good is not None and p == good.path:
                continue
            p.unlink(missing_ok=True)
            p.with_suffix(".json").unlink(missing_ok=True)

    # ------------------------------------------------------------------ discovery
    def verify(self, path: Path) -> CheckpointInfo | None:
        side = path.with_suffix(".json")
        if not path.is_file() or not side.is_file():
            return None
        try:
            meta = json.loads(side.read_text())
        except json.JSONDecodeError:
            return None
        if _sha256(path) != meta.get("sha256"):
            return None
        return CheckpointInfo(path, int(meta["step"]), str(meta["sha256"]))

    def last_good(self) -> CheckpointInfo | None:
        p = self.dir / LAST_GOOD
        if not p.is_file():
            return None
        try:
            meta = json.loads(p.read_text())
        except json.JSONDecodeError:
            return None
        return self.verify(self.dir / str(meta["file"]))

    def latest_valid(self) -> CheckpointInfo | None:
        """Newest checkpoint whose hash verifies (corrupt / partial files are skipped)."""
        for p in sorted(self.dir.glob("ckpt-*.pt"), reverse=True):
            info = self.verify(p)
            if info is not None:
                return info
        return None


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise CheckpointError(f"checkpoint not found: {p}")
    side = p.with_suffix(".json")
    if side.is_file():
        meta = json.loads(side.read_text())
        if _sha256(p) != meta.get("sha256"):
            raise CheckpointError(f"checkpoint {p.name} is corrupt (sha256 mismatch)")
    try:
        # weights_only=False is required for optimizer/RNG state; files are produced and hash-
        # verified by this code base and are never accepted from untrusted sources.
        data: dict[str, Any] = torch.load(p, map_location=map_location, weights_only=False)  # nosec B614
    except Exception as exc:  # torch raises many different types for corrupt archives
        raise CheckpointError(f"failed to load checkpoint {p}: {exc}") from exc
    if data.get("format_version") != CKPT_FORMAT_VERSION:
        raise CheckpointError(f"unsupported checkpoint format: {data.get('format_version')}")
    return data
