"""End-to-end: train -> evaluate -> chat CLI -> research-engine dry run, all as real subprocesses."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tests.conftest import tiny_experiment

ROOT = Path(__file__).resolve().parents[2]


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=900, check=False)


def test_full_lifecycle(prepared: dict[str, Path], tmp_path: Path) -> None:
    reg = tmp_path / "registry" / "experiments.sqlite"
    cfg = tiny_experiment(prepared, tmp_path, "e2e-rim", "rim", steps=20)
    cfg_path = tmp_path / "e2e.json"
    cfg.save(cfg_path)

    train = _run("scripts/train.py", "--config", str(cfg_path), "--registry", str(reg))
    assert train.returncode == 0, train.stderr
    assert json.loads(train.stdout.strip().splitlines()[-1])["status"] == "completed"
    run_dir = tmp_path / "runs" / "e2e-rim"

    ev = _run(
        "scripts/evaluate.py",
        "--run",
        str(run_dir),
        "--split",
        "val",
        "--per-variant",
        "4",
        "--lm-samples",
        "20",
        "--registry",
        str(reg),
    )
    assert ev.returncode == 0, ev.stderr
    report = json.loads((run_dir / "eval" / "report_val.json").read_text())
    assert report["stability"]["causality_ok"] and report["stability"]["streaming_consistent"]

    chat = _run(
        "-m",
        "novarq.chat",
        "--checkpoint",
        str(run_dir),
        "--tokenizer",
        str(prepared["tokenizer"]),
        "--prompt",
        "Lily found a red box.",
        "--seed",
        "0",
        "--max-new-tokens",
        "20",
    )
    assert chat.returncode == 0, chat.stderr
    assert "EXPERIMENTAL" in chat.stdout and "NOVARQ:" in chat.stdout

    cycle = _run(
        "scripts/research_cycle.py",
        "--parent",
        "e2e-rim",
        "--registry",
        str(reg),
        "--results-dir",
        str(tmp_path / "results"),
    )
    assert cycle.returncode == 0, cycle.stderr
    out = json.loads(cycle.stdout[cycle.stdout.index("{") :])
    assert out["weaknesses"], "a 20-step model must show measurable weaknesses"
    assert out["recommendation"]["action"] == "keep_parent"  # dry run never recommends promotion
    assert all(e["decision"] in ("planned_not_executed", None) for e in out["experiments"])

    bad = _run("-m", "novarq.chat", "--checkpoint", str(tmp_path / "missing.pt"), "--prompt", "x")
    assert bad.returncode == 2
