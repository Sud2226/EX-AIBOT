from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from novarq.errors import PolicyViolationError
from novarq.evaluation.stats import bootstrap_ci, mcnemar_exact, paired_bootstrap, seed_summary
from novarq.registry.experiments import ExperimentRegistry
from novarq.safety.audit import AuditLog


def test_bootstrap_ci_contains_mean() -> None:
    v = np.r_[np.ones(60), np.zeros(40)]
    lo, hi = bootstrap_ci(v)
    assert lo < 0.6 < hi
    assert all(np.isnan(bootstrap_ci(np.array([]))))


def test_paired_bootstrap_detects_improvement() -> None:
    a = [0] * 50 + [1] * 50
    b = [1] * 90 + [0] * 10
    r = paired_bootstrap(a, b)
    assert r["mean_diff"] == pytest.approx(0.4) and r["ci95_low"] > 0 and r["p_le_zero"] < 0.01
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1, 2])


def test_mcnemar_and_seed_summary() -> None:
    assert mcnemar_exact([0, 0, 1], [0, 0, 1])["p_value"] == 1.0
    assert mcnemar_exact([0] * 20, [1] * 20)["p_value"] < 1e-4
    s = seed_summary([1.0, 3.0])
    assert s["mean"] == 2.0 and s["n_seeds"] == 2


def _cfg(name: str, parent: str | None = None) -> dict[str, object]:
    return {
        "run_name": name,
        "parent_run": parent,
        "model": {"model_name": "m", "model_version": "0.1", "architecture": "rim"},
        "train": {"seed": 1},
    }


def test_registry_lifecycle(tmp_path: Path) -> None:
    reg = ExperimentRegistry(tmp_path / "r.sqlite")
    reg.create_run("a", _cfg("a"), 10, {"dataset_version": "1"}, "h", {"version": "1", "tokenizer_sha256": "t"}, "d")
    reg.create_run("b", _cfg("b", "a"), 11, None, None, None, "d2", origin="research_engine")
    reg.update_run("a", status="completed", val_loss=2.0, memory_metrics_json={"x": 1})
    reg.update_run("b", status="failed", failure="NaN")
    assert reg.get("a")["memory_metrics"] == {"x": 1}
    assert [r["run_name"] for r in reg.list_runs("failed")] == ["b"]
    assert reg.lineage("b") == ["b", "a"]
    assert reg.compare(["a", "b"])[0]["val_loss"] == 2.0
    reg.export(tmp_path / "e.json")
    assert len(json.loads((tmp_path / "e.json").read_text())["experiments"]) == 2
    with pytest.raises(ValueError):
        reg.update_run("a", config_json="evil")
    with pytest.raises(ValueError):
        reg.update_run("a", status="weird")
    with pytest.raises(PolicyViolationError):
        reg.delete_run("a", protected_runs={"a"})
    reg.delete_run("b", protected_runs={"a"})
    with pytest.raises(KeyError):
        reg.get("b")


def test_audit_chain_detects_tampering(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit.jsonl")
    for i in range(3):
        log.append("act", {"i": i})
    assert log.verify()
    lines = (tmp_path / "audit.jsonl").read_text().splitlines()
    entry = json.loads(lines[1])
    entry["details"]["i"] = 99
    lines[1] = json.dumps(entry, sort_keys=True)
    (tmp_path / "audit.jsonl").write_text("\n".join(lines) + "\n")
    assert not log.verify()
