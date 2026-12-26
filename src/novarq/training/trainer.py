"""Pretraining engine: genuine next-token training from random initialisation.

Failure semantics
* NaN/Inf loss, exploding gradient norm, invalid shapes, missing data, OOM -> the run is marked
  ``failed`` with the error recorded; the last valid checkpoint is kept untouched.
* KeyboardInterrupt / wall-clock budget -> a valid checkpoint is saved and the run is marked
  ``interrupted`` (resumable). A run is ``completed`` only if every step finished.
"""

from __future__ import annotations

import contextlib
import json
import math
import resource
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from novarq.architecture.factory import build_model
from novarq.architecture.model import SegmentedLanguageModel
from novarq.config import ExperimentConfig
from novarq.data.dataset import Batch, MixedPretrainingDataset, collate
from novarq.data.prepare import load_manifest, load_split
from novarq.data.sources import sha256_file
from novarq.data.synthetic import SyntheticTaskBuilder
from novarq.errors import CheckpointError, DataError, NovarqError, NumericalInstabilityError
from novarq.registry.experiments import ExperimentRegistry
from novarq.safety.audit import AuditLog
from novarq.tokenizer import NovarqTokenizer
from novarq.training.checkpoint import (
    CheckpointManager,
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
)
from novarq.training.hardware import detect_hardware, resolve_device

VAL_SEED_OFFSET = 10_000_019


@dataclass
class TrainResult:
    run_dir: Path
    status: str
    final_step: int
    train_loss: float | None
    val_loss: float | None
    error: str | None = None


def cosine_lr(step: int, cfg: ExperimentConfig) -> float:
    t = cfg.train
    if step < t.warmup_steps:
        return t.lr * (step + 1) / t.warmup_steps
    progress = (step - t.warmup_steps) / max(1, t.max_steps - t.warmup_steps)
    return t.min_lr + 0.5 * (t.lr - t.min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Trainer:
    def __init__(
        self,
        cfg: ExperimentConfig,
        registry_path: str | Path = "artifacts/registry/experiments.sqlite",
        origin: str = "manual",
        progress: bool = False,
    ) -> None:
        cfg.validate()
        self.progress = progress
        self.cfg = cfg
        self.run_dir = Path(cfg.output_root) / cfg.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.status_path = self.run_dir / "status.json"
        self.registry = ExperimentRegistry(registry_path)
        self.audit = AuditLog(Path(registry_path).parent / "audit.jsonl")
        self.origin = origin
        if cfg.train.num_threads > 0:
            torch.set_num_threads(cfg.train.num_threads)
        self.device = resolve_device(cfg.train.device)
        self.hardware = detect_hardware(str(self.run_dir))

        self.tokenizer = NovarqTokenizer.load(cfg.tokenizer_dir)
        if self.tokenizer.vocab_size != cfg.model.vocab_size:
            raise DataError(f"tokenizer vocab {self.tokenizer.vocab_size} != model vocab {cfg.model.vocab_size}")
        self.manifest = load_manifest(cfg.data.prepared_dir)
        man_tok = self.manifest["tokenizer"]
        if not isinstance(man_tok, dict) or man_tok.get("sha256") != self.tokenizer.fingerprint:
            raise DataError("prepared data was tokenized with a different tokenizer")
        self.manifest_sha = sha256_file(Path(cfg.data.prepared_dir) / "manifest.json")

        self.n_tokens = cfg.sample_tokens
        train_tok, train_off = load_split(cfg.data.prepared_dir, "train")
        val_tok, val_off = load_split(cfg.data.prepared_dir, "val")
        L, S = cfg.layout_segment_len, cfg.data.segments_per_sample
        need_builder = cfg.data.recall_fraction > 0 or cfg.data.reasoning_fraction > 0
        train_builder = (
            SyntheticTaskBuilder(self.tokenizer, np.asarray(train_tok), L, S, "train") if need_builder else None
        )
        val_builder = SyntheticTaskBuilder(self.tokenizer, np.asarray(val_tok), L, S, "train") if need_builder else None
        t = cfg.train
        total_samples = t.max_steps * t.batch_size * t.grad_accum_steps
        self.train_ds = MixedPretrainingDataset(
            train_tok,
            train_off,
            train_builder,
            self.n_tokens,
            self.tokenizer.pad_id,
            total_samples,
            t.seed,
            cfg.data.recall_fraction,
            cfg.data.reasoning_fraction,
        )
        self.val_ds = MixedPretrainingDataset(
            val_tok,
            val_off,
            val_builder,
            self.n_tokens,
            self.tokenizer.pad_id,
            t.eval_batches * t.batch_size,
            t.seed + VAL_SEED_OFFSET,
            cfg.data.recall_fraction,
            cfg.data.reasoning_fraction,
        )

        _seed_everything(t.seed)
        self.model: SegmentedLanguageModel = build_model(cfg.model).to(self.device)
        self.param_count = self.model.num_parameters()
        decay = [p for n, p in self.model.named_parameters() if p.dim() >= 2]
        no_decay = [p for n, p in self.model.named_parameters() if p.dim() < 2]
        self.optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": t.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=t.lr,
            betas=t.betas,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda s: cosine_lr(s, cfg) / t.lr)
        self.amp_dtype: torch.dtype | None = None
        if t.mixed_precision and self.device.type == "cuda":
            self.amp_dtype = torch.bfloat16 if self.hardware.bf16_supported else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)
        self.ckpt = CheckpointManager(self.run_dir / "checkpoints", keep=t.keep_checkpoints)
        self.step = 0
        self.best_val = float("inf")
        self.evals_without_improvement = 0
        self.tokens_seen = 0
        self.wall_time = 0.0

    # ------------------------------------------------------------------ utils
    def _log(self, record: dict[str, Any]) -> None:
        record = {"ts": time.time(), **record}
        with self.metrics_path.open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
        if self.progress:
            self._print_progress(record)

    def _print_progress(self, record: dict[str, Any]) -> None:
        """One human-readable line per eval (and every 10th train log) for notebooks."""
        t, ev = self.cfg.train, record.get("event")
        step = int(record.get("step", self.step))
        if ev == "train" and step % (10 * t.log_every) != 0 and step != 1:
            return
        if ev not in ("train", "eval", "end", "early_stop"):
            return
        eta = ""
        if self.wall_time > 0 and 0 < step < t.max_steps:
            eta = f" | ETA {(t.max_steps - step) * self.wall_time / step / 60:.0f} min"
        detail = ""
        if ev == "train":
            detail = f" | loss {record['lm_loss']:.3f} | {record['tokens_per_s']:,.0f} tok/s"
        elif ev == "eval":
            detail = f" | val_loss {record['val_loss']:.3f}"
        print(f"[{self.cfg.run_name}] {ev} step {step}/{t.max_steps}{detail}{eta}", flush=True)

    def _write_status(self, status: str, error: str | None = None, extra: dict[str, Any] | None = None) -> None:
        data = {"status": status, "step": self.step, "error": error, "updated": time.time(), **(extra or {})}
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        tmp.replace(self.status_path)

    def _autocast(self) -> contextlib.AbstractContextManager[Any]:
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    def _payload(self) -> dict[str, Any]:
        return {
            "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "rng": capture_rng_state(),
            "epoch": self.step
            * self.cfg.train.batch_size
            * self.cfg.train.grad_accum_steps
            / max(1, len(self.train_ds.spans)),
            "tokens_seen": self.tokens_seen,
            "wall_time": self.wall_time,
            "best_val": self.best_val,
            "evals_without_improvement": self.evals_without_improvement,
            "experiment_config": self.cfg.to_dict(),
            "model_config": self.cfg.to_dict()["model"],
            "model_version": self.cfg.model.model_version,
            "tokenizer_fingerprint": self.tokenizer.fingerprint,
            "tokenizer_version": self.tokenizer.meta.version,
            "dataset_manifest_sha256": self.manifest_sha,
            "dataset_version": self.manifest.get("dataset_version"),
            "trained": True,
        }

    def save_checkpoint(self) -> Path:
        info = self.ckpt.save(self._payload(), self.step)
        self._log({"event": "checkpoint", "step": self.step, "path": str(info.path), "sha256": info.sha256})
        return info.path

    def resume(self) -> bool:
        """Resume from the newest checkpoint that passes hash verification. Returns True if resumed."""
        info = self.ckpt.latest_valid()
        if info is None:
            return False
        data = load_checkpoint(info.path, map_location=self.device)
        if data["tokenizer_fingerprint"] != self.tokenizer.fingerprint:
            raise CheckpointError("checkpoint tokenizer differs from configured tokenizer")
        if data["model_config"] != self.cfg.to_dict()["model"]:
            raise CheckpointError("checkpoint model config differs from the experiment config")
        self.model.load_state_dict(data["model"])
        self.optimizer.load_state_dict(data["optimizer"])
        self.scheduler.load_state_dict(data["scheduler"])
        self.scaler.load_state_dict(data["scaler"])
        restore_rng_state(data["rng"])
        self.step = int(data["step"])
        self.tokens_seen = int(data["tokens_seen"])
        self.wall_time = float(data["wall_time"])
        self.best_val = float(data["best_val"])
        self.evals_without_improvement = int(data["evals_without_improvement"])
        self._log({"event": "resumed", "step": self.step, "checkpoint": str(info.path)})
        return True

    def _loss(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        b = batch.to(self.device)
        if b.input_ids.shape != (b.input_ids.shape[0], self.n_tokens):
            raise DataError(f"invalid batch shape {tuple(b.input_ids.shape)}")
        with self._autocast():
            out = self.model(b.input_ids, labels=b.labels, valid_mask=b.valid)
        if out.loss is None or out.lm_loss is None:
            raise NumericalInstabilityError("model returned no loss")
        if not torch.isfinite(out.loss):
            raise NumericalInstabilityError(f"non-finite loss {float(out.loss.detach())} at step {self.step}")
        return out.loss, out.lm_loss, out.stats

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        self.model.eval()
        loader = DataLoader(self.val_ds, batch_size=self.cfg.train.batch_size, collate_fn=collate)
        total, count, correct = 0.0, 0, 0
        for batch in loader:
            b = batch.to(self.device)
            out = self.model(b.input_ids, valid_mask=b.valid)
            mask = b.labels != -100
            logits = out.logits.float()
            loss = torch.nn.functional.cross_entropy(logits[mask], b.labels[mask], reduction="sum")
            total += float(loss)
            count += int(mask.sum())
            correct += int((logits.argmax(-1)[mask] == b.labels[mask]).sum())
        self.model.train()
        val_loss = total / max(1, count)
        return {"val_loss": val_loss, "val_ppl": math.exp(min(val_loss, 50.0)), "val_acc": correct / max(1, count)}

    # ------------------------------------------------------------------ main loop
    def train(self, resume: bool = True) -> TrainResult:
        cfg, t = self.cfg, self.cfg.train
        self.cfg.save(self.run_dir / "config.json")
        (self.run_dir / "hardware.json").write_text(json.dumps(self.hardware.as_dict(), indent=2) + "\n")
        exp_dict = cfg.to_dict()
        self.registry.create_run(
            cfg.run_name,
            exp_dict,
            self.param_count,
            self.manifest,
            self.manifest_sha,
            json.loads((Path(cfg.tokenizer_dir) / "tokenizer_meta.json").read_text()),
            str(self.run_dir),
            self.origin,
        )
        self.audit.append("train_start", {"run": cfg.run_name, "origin": self.origin, "params": self.param_count})
        resumed = self.resume() if resume else False
        if not resumed:
            self._log({"event": "start", "params": self.param_count, "hardware": self.hardware.as_dict()})
        self._write_status("running")
        last_train_loss: float | None = None
        last_val: float | None = None
        status, error = "completed", None
        start_wall = time.time() - self.wall_time
        try:
            self.model.train()
            micro = t.batch_size
            while self.step < t.max_steps:
                step_t0 = time.time()
                self.optimizer.zero_grad(set_to_none=True)
                loss_acc, lm_acc = 0.0, 0.0
                stats: dict[str, float] = {}
                for a in range(t.grad_accum_steps):
                    base = (self.step * t.grad_accum_steps + a) * micro
                    batch = collate([self.train_ds[i] for i in range(base, base + micro)])
                    loss, lm_loss, stats = self._loss(batch)
                    self.scaler.scale(loss / t.grad_accum_steps).backward()  # type: ignore[no-untyped-call]
                    loss_acc += float(loss.detach()) / t.grad_accum_steps
                    lm_acc += float(lm_loss.detach()) / t.grad_accum_steps
                    self.tokens_seen += int(batch.valid.sum())
                self.scaler.unscale_(self.optimizer)
                gnorm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip))
                if not math.isfinite(gnorm) or gnorm > t.explode_grad_norm:
                    raise NumericalInstabilityError(f"gradient norm {gnorm} at step {self.step}")
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.step += 1
                self.wall_time = time.time() - start_wall
                last_train_loss = lm_acc
                if self.step % t.log_every == 0 or self.step == 1:
                    dt = time.time() - step_t0
                    self._log(
                        {
                            "event": "train",
                            "step": self.step,
                            "loss": loss_acc,
                            "lm_loss": lm_acc,
                            "grad_norm": gnorm,
                            "lr": self.scheduler.get_last_lr()[0],
                            "tokens_per_s": micro * t.grad_accum_steps * self.n_tokens / max(dt, 1e-9),
                            "tokens_seen": self.tokens_seen,
                            **{f"m_{k}": v for k, v in stats.items()},
                        }
                    )
                if self.step % t.eval_every == 0 or self.step == t.max_steps:
                    ev = self.evaluate()
                    last_val = ev["val_loss"]
                    self._log({"event": "eval", "step": self.step, **ev})
                    if ev["val_loss"] < self.best_val - 1e-4:
                        self.best_val = ev["val_loss"]
                        self.evals_without_improvement = 0
                    else:
                        self.evals_without_improvement += 1
                    if t.early_stopping_patience and self.evals_without_improvement >= t.early_stopping_patience:
                        self._log({"event": "early_stop", "step": self.step})
                        self.save_checkpoint()
                        status = "completed"
                        break
                if self.step % t.checkpoint_every == 0 or self.step == t.max_steps:
                    self.save_checkpoint()
                if t.max_wall_seconds and self.wall_time > t.max_wall_seconds and self.step < t.max_steps:
                    self.save_checkpoint()
                    status, error = "interrupted", "wall-clock budget exhausted (resumable)"
                    break
        except KeyboardInterrupt:
            with contextlib.suppress(NovarqError):
                self.save_checkpoint()
            status, error = "interrupted", "KeyboardInterrupt (resumable)"
        except torch.cuda.OutOfMemoryError as exc:
            status, error = "failed", f"GPU out of memory: {exc}"
        except (NovarqError, RuntimeError, ValueError) as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"
            self._log({"event": "failure", "step": self.step, "traceback": traceback.format_exc()})
        last_good = self.ckpt.last_good()
        extra = {"last_good_checkpoint": str(last_good.path) if last_good else None}
        self._write_status(status, error, extra)
        self._log({"event": "end", "status": status, "error": error, "step": self.step, **extra})
        peak = torch.cuda.max_memory_allocated() / 1024**2 if self.device.type == "cuda" else _peak_rss_mb()
        self.registry.update_run(
            cfg.run_name,
            status=status,
            failure=error,
            train_loss=last_train_loss,
            val_loss=last_val,
            val_perplexity=math.exp(min(last_val, 50)) if last_val is not None else None,
            train_steps=self.step,
            train_tokens=self.tokens_seen,
            duration_s=self.wall_time,
            peak_memory_mb=peak,
            device=self.device.type,
            gpu_type=self.hardware.gpu_name or "none (CPU)",
            estimated_cost_inr=0.0,
        )
        self.audit.append("train_end", {"run": cfg.run_name, "status": status, "step": self.step})
        return TrainResult(self.run_dir, status, self.step, last_train_loss, last_val, error)
