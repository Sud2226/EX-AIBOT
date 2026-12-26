"""Integration + fault-injection tests: tokenizer -> data -> model -> training -> checkpoint -> eval."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch

from novarq.errors import DataError
from novarq.evaluation.lab import full_evaluation
from novarq.registry.experiments import ExperimentRegistry
from novarq.training.checkpoint import load_checkpoint
from novarq.training.trainer import Trainer
from tests.conftest import tiny_experiment


def _reg(tmp_path: Path) -> Path:
    return tmp_path / "reg" / "experiments.sqlite"


@pytest.mark.parametrize("arch", ["baseline", "memory", "rim"])
def test_training_run_completes_and_learns(prepared: dict[str, Path], tmp_path: Path, arch: str) -> None:
    cfg = tiny_experiment(prepared, tmp_path, f"t-{arch}", arch, steps=30)
    res = Trainer(cfg, _reg(tmp_path)).train()
    assert res.status == "completed" and res.final_step == 30
    logs = [json.loads(line) for line in (res.run_dir / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in logs if r.get("event") == "train"]
    assert train[-1]["lm_loss"] < train[0]["lm_loss"] - 0.5  # genuinely learned something
    assert [r for r in logs if r.get("event") == "eval"]
    assert json.loads((res.run_dir / "status.json").read_text())["status"] == "completed"
    run = ExperimentRegistry(_reg(tmp_path)).get(cfg.run_name)
    assert run["status"] == "completed" and run["train_tokens"] > 0 and run["val_loss"] is not None
    ck = load_checkpoint(res.run_dir / "checkpoints" / "ckpt-00000030.pt")
    for key in (
        "model",
        "optimizer",
        "scheduler",
        "rng",
        "step",
        "epoch",
        "model_config",
        "tokenizer_fingerprint",
        "dataset_manifest_sha256",
        "model_version",
        "tokens_seen",
    ):
        assert key in ck


def test_interrupted_training_resumes_bit_exact(
    prepared: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref_cfg = tiny_experiment(prepared, tmp_path / "ref", "ref", "rim", steps=20)
    ref = Trainer(ref_cfg, _reg(tmp_path / "ref")).train()
    assert ref.status == "completed"

    cfg = tiny_experiment(prepared, tmp_path / "int", "int", "rim", steps=20)
    trainer = Trainer(cfg, _reg(tmp_path / "int"))
    original = trainer._loss
    calls = {"n": 0}

    def interrupt_after_checkpoint(batch):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 13:  # step 13: after the step-10 checkpoint
            raise KeyboardInterrupt
        return original(batch)

    monkeypatch.setattr(trainer, "_loss", interrupt_after_checkpoint)
    res = trainer.train()
    assert res.status == "interrupted"
    resumed = Trainer(cfg, _reg(tmp_path / "int")).train(resume=True)
    assert resumed.status == "completed" and resumed.final_step == 20
    a = load_checkpoint(ref.run_dir / "checkpoints" / "ckpt-00000020.pt")["model"]
    b = load_checkpoint(resumed.run_dir / "checkpoints" / "ckpt-00000020.pt")["model"]
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_nan_loss_fails_run_and_keeps_last_good(
    prepared: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tiny_experiment(prepared, tmp_path, "nan", "memory", steps=20)
    trainer = Trainer(cfg, _reg(tmp_path))
    orig_forward = trainer.model.forward
    calls = {"n": 0}

    def poisoned(*a, **k):  # type: ignore[no-untyped-def]
        out = orig_forward(*a, **k)
        calls["n"] += 1
        if calls["n"] > 14 and out.loss is not None:
            out.loss = out.loss * float("nan")
        return out

    monkeypatch.setattr(trainer.model, "forward", poisoned)
    res = trainer.train()
    assert res.status == "failed" and "non-finite loss" in (res.error or "")
    status = json.loads((res.run_dir / "status.json").read_text())
    assert status["status"] == "failed" and status["last_good_checkpoint"].endswith("ckpt-00000010.pt")
    assert ExperimentRegistry(_reg(tmp_path)).get("nan")["status"] == "failed"
    load_checkpoint(status["last_good_checkpoint"])  # still valid


def test_exploding_gradient_detected(prepared: dict[str, Path], tmp_path: Path) -> None:
    cfg = tiny_experiment(
        prepared,
        tmp_path,
        "explode",
        "baseline",
        steps=10,
        lr=1e-3,
        min_lr=1e-4,
        grad_clip=1e-6,
        explode_grad_norm=1e-5,
    )
    res = Trainer(cfg, _reg(tmp_path)).train()
    assert res.status == "failed" and "gradient norm" in (res.error or "")


def test_simulated_gpu_oom_is_recorded(
    prepared: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tiny_experiment(prepared, tmp_path, "oom", "baseline", steps=10)
    trainer = Trainer(cfg, _reg(tmp_path))

    def oom(batch):  # type: ignore[no-untyped-def]
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")

    monkeypatch.setattr(trainer, "_loss", oom)
    res = trainer.train()
    assert res.status == "failed" and "out of memory" in (res.error or "")


def test_corrupt_latest_checkpoint_resumes_from_previous(prepared: dict[str, Path], tmp_path: Path) -> None:
    cfg = tiny_experiment(prepared, tmp_path, "corrupt", "rim", steps=20)
    Trainer(cfg, _reg(tmp_path)).train()
    latest = tmp_path / "runs" / "corrupt" / "checkpoints" / "ckpt-00000020.pt"
    latest.write_bytes(latest.read_bytes()[:1000])  # truncated by a dying notebook
    cfg2 = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, max_steps=20))
    t = Trainer(cfg2, _reg(tmp_path))
    assert t.resume() and t.step == 10


def test_missing_data_and_vocab_mismatch(prepared: dict[str, Path], tmp_path: Path) -> None:
    cfg = tiny_experiment(prepared, tmp_path, "nodata", "rim")
    bad = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, prepared_dir=str(tmp_path / "nope")))
    with pytest.raises(DataError):
        Trainer(bad, _reg(tmp_path))
    wrong = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, vocab_size=512))
    with pytest.raises(DataError, match="vocab"):
        Trainer(wrong, _reg(tmp_path))


def test_evaluation_lab_on_trained_checkpoint(prepared: dict[str, Path], tmp_path: Path) -> None:
    cfg = tiny_experiment(prepared, tmp_path, "evalme", "rim", steps=10)
    res = Trainer(cfg, _reg(tmp_path)).train()
    report, items = full_evaluation(
        res.run_dir / "checkpoints" / "ckpt-00000010.pt",
        prepared["tokenizer"],
        prepared["prepared"],
        split="test",
        segments=3,
        per_variant=4,
        lm_samples=20,
    )
    st = report["stability"]
    assert st["causality_ok"] and st["streaming_consistent"] and st["memory_bounded"] and st["batch_isolation_ok"]
    assert report["language_modeling"]["perplexity"] > 1
    assert "recall/single/d1" in items and "reasoning/arith" in items
    assert 0.0 <= report["memory_and_reasoning"]["summary"]["cross_segment_exact_match"] <= 1.0


def test_progress_lines_printed_only_when_enabled(
    prepared: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tiny_experiment(prepared, tmp_path, "t-quiet", "rim", steps=4)
    Trainer(cfg, _reg(tmp_path)).train()
    assert capsys.readouterr().out == ""
    cfg = tiny_experiment(prepared, tmp_path, "t-progress", "rim", steps=4)
    Trainer(cfg, _reg(tmp_path), progress=True).train()
    out = capsys.readouterr().out
    assert "[t-progress] train step 1/4" in out and "[t-progress] eval step 4/4 | val_loss" in out
