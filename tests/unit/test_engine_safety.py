from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import pytest

from novarq.config import ExperimentConfig
from novarq.errors import PolicyViolationError
from novarq.recursive_engine.engine import Observation, design, diagnose, evaluate_candidate, hypothesize
from novarq.recursive_engine.promotion import CONFIRM_PHRASE, approve_promotion, protected_runs, request_promotion
from novarq.registry.experiments import ExperimentRegistry
from novarq.safety.audit import AuditLog
from novarq.safety.policy import AGENT_ENV_FLAG, EnginePolicy, sandbox_env
from tests.conftest import tiny_model_config


def _report(cross: float, d1: float, d3: float, overwrite: float) -> dict[str, object]:
    return {
        "language_modeling": {"cross_entropy": 2.0},
        "memory_and_reasoning": {
            "summary": {"cross_segment_exact_match": cross},
            "recall/single/d1": {"exact_match": d1},
            "recall/single/d3": {"exact_match": d3},
            "recall/overwrite/d1": {"exact_match": overwrite},
            "reasoning/arith": {"token_accuracy": 0.2},
        },
        "stability": {"causality_ok": True, "memory_bounded": True},
        "efficiency": {"forward_tokens_per_s": 100.0},
    }


def _parent_cfg() -> dict[str, object]:
    cfg = ExperimentConfig(run_name="parent", model=tiny_model_config("rim"))
    return cfg.to_dict()


def test_diagnose_and_hypothesize() -> None:
    obs = Observation("parent", "rim", "completed", _parent_cfg(), 2.0, 2.05, _report(0.2, 0.6, 0.1, 0.1), None)
    codes = [w.code for w in diagnose(obs)]
    assert {"poor_memory_retrieval", "long_range_decay", "overwrite_failure", "weak_arith"} <= set(codes)
    hyps = hypothesize(diagnose(obs), _parent_cfg())
    assert hyps[0].proposed_change == {"model.memory.num_slots": 8}
    for h in hyps:
        assert h.expected_result and h.measurement and h.potential_regression and h.required_resources


def test_diagnose_failed_run() -> None:
    obs = Observation("p", "rim", "failed", _parent_cfg(), None, None, None, None)
    assert [w.code for w in diagnose(obs)] == ["run_not_completed"]


def test_design_is_sandboxed_and_validated(tmp_path: Path) -> None:
    pol = EnginePolicy(sandbox_root=tmp_path / "sandbox")
    obs = Observation("parent", "rim", "completed", _parent_cfg(), 2.0, 2.0, _report(0.2, 0.5, 0.5, 0.5), None)
    h = hypothesize(diagnose(obs), _parent_cfg())[0]
    cfg = design(h, _parent_cfg(), pol, "cyc1")
    assert Path(cfg["output_root"]).resolve().is_relative_to((tmp_path / "sandbox").resolve())
    assert cfg["parent_run"] == "parent" and cfg["model"]["memory"]["num_slots"] == 8


def test_policy_rejects_disallowed_changes(tmp_path: Path) -> None:
    pol = EnginePolicy(sandbox_root=tmp_path)
    with pytest.raises(PolicyViolationError):
        pol.check_change("output_root", "/")
    with pytest.raises(PolicyViolationError):
        pol.check_change("model.memory.num_slots", 10_000)
    with pytest.raises(PolicyViolationError):
        pol.check_path("/etc/passwd")
    with pytest.raises(PolicyViolationError):
        pol.check_action("approve_promotion")


def test_sandbox_env_strips_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    monkeypatch.setenv("GITHUB_TOKEN", "y")
    env = sandbox_env()
    assert "AWS_SECRET_ACCESS_KEY" not in env and "GITHUB_TOKEN" not in env
    assert env[AGENT_ENV_FLAG] == "1"


def test_evaluate_candidate_requires_paired_improvement() -> None:
    p = Observation(
        "p", "rim", "completed", {}, 2.0, 2.0, _report(0.3, 0, 0, 0), {"recall/single/d1": [0] * 60 + [1] * 40}
    )
    good = Observation(
        "c", "rim", "completed", {}, 2.0, 2.0, _report(0.6, 0, 0, 0), {"recall/single/d1": [1] * 90 + [0] * 10}
    )
    bad = Observation(
        "c", "rim", "completed", {}, 2.0, 2.0, _report(0.3, 0, 0, 0), {"recall/single/d1": [0] * 60 + [1] * 40}
    )
    assert evaluate_candidate(p, good)["passes"]
    assert not evaluate_candidate(p, bad)["passes"]
    failed = Observation("c", "rim", "failed", {}, None, None, None, None)
    assert not evaluate_candidate(p, failed)["passes"]


def _registry_with_candidate(tmp_path: Path, decision: str) -> ExperimentRegistry:
    reg = ExperimentRegistry(tmp_path / "r.sqlite")
    cfg = _parent_cfg()
    cfg["run_name"] = "cand"
    reg.create_run("cand", cfg, 1, None, None, None, str(tmp_path))
    reg.update_run("cand", status="completed", decision=decision)
    return reg


def test_promotion_requires_human_and_phrase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = _registry_with_candidate(tmp_path, "recommend_promotion")
    audit = AuditLog(tmp_path / "audit.jsonl")
    req = request_promotion(reg, "cand", {"x": 1}, tmp_path / "requests", audit)
    prod = tmp_path / "production.json"
    monkeypatch.setenv(AGENT_ENV_FLAG, "1")
    with pytest.raises(PolicyViolationError, match="research-engine"):
        approve_promotion(req, "founder", CONFIRM_PHRASE, reg, prod, audit)
    monkeypatch.delenv(AGENT_ENV_FLAG)
    with pytest.raises(PolicyViolationError, match="phrase"):
        approve_promotion(req, "founder", "yes", reg, prod, audit)
    assert not prod.exists()
    entry = approve_promotion(req, "founder", CONFIRM_PHRASE, reg, prod, audit)
    assert entry["protected"] and protected_runs(prod) == {"cand"}
    with pytest.raises(PolicyViolationError):
        approve_promotion(req, "founder", CONFIRM_PHRASE, reg, prod, audit)  # not pending any more
    with pytest.raises(PolicyViolationError):
        reg.delete_run("cand", protected_runs(prod))
    assert audit.verify()
    assert os.environ.get(AGENT_ENV_FLAG) is None


def test_rejected_candidate_cannot_be_requested(tmp_path: Path) -> None:
    reg = _registry_with_candidate(tmp_path, "reject")
    with pytest.raises(PolicyViolationError):
        request_promotion(reg, "cand", {}, tmp_path / "req", AuditLog(tmp_path / "a.jsonl"))
    assert json.dumps(asdict(EnginePolicy().quota))
