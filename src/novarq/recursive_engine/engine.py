"""NOVARQ RESEARCH ENGINE-1: deterministic, metric-driven, human-gated experimentation.

Stages: OBSERVE -> DIAGNOSE -> HYPOTHESIZE -> DESIGN -> EXECUTE -> EVALUATE -> VERIFY -> RECORD
-> RECOMMEND -> (HUMAN APPROVAL, outside this module).

The engine never writes production weights or the production registry. Candidate runs live in
``policy.sandbox_root``; promotion can only be *requested* here and approved by a human with
``scripts/approve_promotion.py``. No LLM API is required: diagnostics are threshold rules and
hypotheses come from fixed templates.
"""

from __future__ import annotations

import copy
import json
import subprocess  # nosec B404 - fixed argument lists, no shell
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from novarq.config import experiment_config_from_dict
from novarq.errors import NovarqError
from novarq.evaluation.stats import paired_bootstrap
from novarq.registry.experiments import ExperimentRegistry
from novarq.safety.audit import AuditLog
from novarq.safety.policy import EnginePolicy, sandbox_env

# ---------------------------------------------------------------- pre-registered criteria
ACCEPTANCE_CRITERIA = {
    "primary_metric": "validation cross-segment recall exact match (synthetic suite, val split)",
    "min_primary_improvement": 0.05,
    "require_paired_ci_low_above_zero": True,
    "max_val_loss_regression": 0.02,
    "require_stability_checks": True,
    "verification": "a repeat run with a different seed must also satisfy all criteria when resources permit",
    "test_split_policy": "never used by the engine; reserved for founder-approved confirmatory evaluation",
}


@dataclass
class Observation:
    run_name: str
    architecture: str
    status: str
    config: dict[str, Any]
    train_loss: float | None
    val_loss: float | None
    report: dict[str, Any] | None
    items: dict[str, list[int]] | None


@dataclass
class Weakness:
    code: str
    category: str
    metric: str
    value: float
    threshold: float
    evidence: str


@dataclass
class Hypothesis:
    hypothesis_id: str
    weakness: str
    problem: str
    proposed_change: dict[str, Any]
    expected_result: str
    measurement: str
    potential_regression: str
    required_resources: str


@dataclass
class CycleRecord:
    cycle_id: str
    parent_run: str
    started_utc: str
    observations: dict[str, Any]
    weaknesses: list[dict[str, Any]] = field(default_factory=list)
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    experiments: list[dict[str, Any]] = field(default_factory=list)
    recommendation: dict[str, Any] = field(default_factory=dict)
    acceptance_criteria: dict[str, Any] = field(default_factory=lambda: dict(ACCEPTANCE_CRITERIA))


# ---------------------------------------------------------------- OBSERVE
def observe(registry: ExperimentRegistry, run_name: str) -> Observation:
    r = registry.get(run_name)
    run_dir = Path(r["run_dir"])
    rep_p, items_p = run_dir / "eval" / "report_val.json", run_dir / "eval" / "items_val.json"
    report = json.loads(rep_p.read_text()) if rep_p.is_file() else None
    items = json.loads(items_p.read_text()) if items_p.is_file() else None
    return Observation(
        run_name, r["architecture"], r["status"], r["config"], r["train_loss"], r["val_loss"], report, items
    )


# ---------------------------------------------------------------- DIAGNOSE
def diagnose(obs: Observation, baseline: Observation | None = None) -> list[Weakness]:
    w: list[Weakness] = []
    if obs.status != "completed":
        w.append(Weakness("run_not_completed", "stability", "status", 0.0, 1.0, f"status={obs.status}"))
        return w
    if obs.report is None:
        w.append(Weakness("missing_evaluation", "process", "report", 0.0, 1.0, "no validation report"))
        return w
    syn = obs.report["memory_and_reasoning"]
    cross = syn["summary"]["cross_segment_exact_match"] or 0.0
    within = syn["summary"].get("within_segment_exact_match")
    if within is not None and within < 0.5:
        # the control condition (fact and question in the same segment, no memory needed) also fails:
        # the copy/retrieval skill itself is not learned, so memory capacity is not the bottleneck
        w.append(
            Weakness(
                "retrieval_skill_not_learned",
                "memory",
                "within_segment_exact_match",
                within,
                0.5,
                f"same-segment control recall EM {within:.3f} < 0.5 (cross-segment {cross:.3f})",
            )
        )
    elif cross < 0.5:
        w.append(
            Weakness(
                "poor_memory_retrieval",
                "memory",
                "cross_segment_exact_match",
                cross,
                0.5,
                f"cross-segment recall EM {cross:.3f} < 0.5",
            )
        )
    d1 = syn.get("recall/single/d1", {}).get("exact_match")
    d3 = syn.get("recall/single/d3", {}).get("exact_match")
    if d1 is not None and d3 is not None and d1 - d3 > 0.15:
        w.append(
            Weakness(
                "long_range_decay",
                "memory",
                "single_d1_minus_d3",
                d1 - d3,
                0.15,
                f"recall decays with distance: d1={d1:.3f}, d3={d3:.3f}",
            )
        )
    ow = [v["exact_match"] for k, v in syn.items() if k.startswith("recall/overwrite")]
    single = [v["exact_match"] for k, v in syn.items() if k.startswith("recall/single")]
    if ow and single and sum(single) / len(single) - sum(ow) / len(ow) > 0.2:
        gap = sum(single) / len(single) - sum(ow) / len(ow)
        w.append(
            Weakness(
                "overwrite_failure",
                "memory",
                "single_minus_overwrite",
                gap,
                0.2,
                "updated facts are recalled much worse than single facts",
            )
        )
    multi = [v["exact_match"] for k, v in syn.items() if k.startswith("recall/multi")]
    if multi and single and sum(single) / len(single) - sum(multi) / len(multi) > 0.2:
        gap = sum(single) / len(single) - sum(multi) / len(multi)
        w.append(
            Weakness(
                "memory_interference",
                "memory",
                "single_minus_multi",
                gap,
                0.2,
                "recall degrades when several facts compete for memory",
            )
        )
    if obs.train_loss is not None and obs.val_loss is not None and obs.val_loss - obs.train_loss > 0.15:
        gap = obs.val_loss - obs.train_loss
        w.append(
            Weakness("generalization_gap", "generalization", "val_minus_train_loss", gap, 0.15, "val >> train loss")
        )
    for task in ("reasoning/arith", "reasoning/order"):
        acc = syn.get(task, {}).get("token_accuracy")
        if acc is not None and acc < 0.5:
            w.append(Weakness(f"weak_{task.split('/')[1]}", "reasoning", task, acc, 0.5, f"{task} accuracy {acc:.3f}"))
    stab = obs.report["stability"]
    for key in ("causality_ok", "streaming_consistent", "memory_bounded", "batch_isolation_ok"):
        if key in stab and not stab[key]:
            w.append(Weakness(f"stability_{key}", "stability", key, 0.0, 1.0, "stability check failed"))
    if baseline is not None and baseline.report is not None:
        ratio = obs.report["efficiency"]["forward_tokens_per_s"] / baseline.report["efficiency"]["forward_tokens_per_s"]
        if ratio < 0.6:
            w.append(
                Weakness(
                    "inference_inefficiency",
                    "efficiency",
                    "throughput_vs_baseline",
                    ratio,
                    0.6,
                    f"forward throughput only {ratio:.2f}x baseline",
                )
            )
    return w


# ---------------------------------------------------------------- HYPOTHESIZE
def _get(cfg: dict[str, Any], dotted: str) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        cur = cur[part]
    return cur


def hypothesize(weaknesses: list[Weakness], parent_cfg: dict[str, Any]) -> list[Hypothesis]:
    """Fixed templates: each weakness maps to at most one falsifiable, single-variable change."""
    hs: list[Hypothesis] = []
    arch = parent_cfg["model"]["architecture"]
    mem = parent_cfg["model"].get("memory", {})
    for w in weaknesses:
        hid = f"H-{w.code}"
        if w.code == "retrieval_skill_not_learned":
            frac = float(parent_cfg["data"].get("recall_fraction", 0.25))
            if frac < 0.5:
                new_frac = min(0.5, round(frac * 2, 3))
                hs.append(
                    Hypothesis(
                        hid,
                        w.code,
                        w.evidence,
                        {"data.recall_fraction": new_frac},
                        f"Raising the share of recall documents {frac}->{new_frac} (same token budget) gives the "
                        "model enough supervision to learn in-context retrieval; cross-segment EM rises by >= 0.05",
                        "val cross-segment and same-segment recall EM, paired bootstrap vs parent",
                        "LM loss on stories may rise because fewer story tokens are seen",
                        f"one run with the parent's step budget ({parent_cfg['train']['max_steps']} steps), CPU",
                    )
                )
        elif w.code in ("poor_memory_retrieval", "memory_interference") and arch != "baseline":
            k = int(mem.get("num_slots", 16))
            if k < 32:
                hs.append(
                    Hypothesis(
                        hid,
                        w.code,
                        w.evidence,
                        {"model.memory.num_slots": min(64, k * 2)},
                        f"Doubling memory capacity K={k}->{min(64, 2 * k)} raises cross-segment recall EM by >= 0.05",
                        "val cross-segment recall EM, paired bootstrap vs parent (same items)",
                        "val LM loss may rise slightly; slower memory read/write",
                        f"one run with the parent's step budget ({parent_cfg['train']['max_steps']} steps), CPU",
                    )
                )
        elif w.code == "long_range_decay" and arch != "baseline":
            b = float(mem.get("write_gate_bias", -1.0))
            hs.append(
                Hypothesis(
                    hid,
                    w.code,
                    w.evidence,
                    {"model.memory.write_gate_bias": max(-4.0, b - 1.0)},
                    "A more closed initial write gate preserves early facts longer, reducing d1-d3 decay",
                    "single-fact recall EM at distance 3 and overall cross-segment EM",
                    "overwrite variant may get worse (memory updates less readily)",
                    f"one run, {parent_cfg['train']['max_steps']} steps, CPU",
                )
            )
        elif w.code == "overwrite_failure" and arch != "baseline":
            b = float(mem.get("write_gate_bias", -1.0))
            hs.append(
                Hypothesis(
                    hid,
                    w.code,
                    w.evidence,
                    {"model.memory.write_gate_bias": min(2.0, b + 1.0)},
                    "A more open initial write gate makes the memory adopt updated facts",
                    "overwrite recall EM, cross-segment EM",
                    "long-range retention may degrade",
                    f"one run, {parent_cfg['train']['max_steps']} steps, CPU",
                )
            )
        elif w.code == "generalization_gap":
            d = float(parent_cfg["model"].get("dropout", 0.0))
            hs.append(
                Hypothesis(
                    hid,
                    w.code,
                    w.evidence,
                    {"model.dropout": min(0.3, d + 0.1)},
                    "Dropout narrows the train/val gap",
                    "val loss minus train loss",
                    "slower convergence",
                    f"one run, {parent_cfg['train']['max_steps']} steps, CPU",
                )
            )
    # de-duplicate identical changes, keep order (most important weakness first)
    seen: set[str] = set()
    out = []
    for h in hs:
        key = json.dumps(h.proposed_change, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out


# ---------------------------------------------------------------- DESIGN
def _set(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = cfg
    for p in parts[:-1]:
        cur = cur[p]
    cur[parts[-1]] = value


def design(
    h: Hypothesis, parent_cfg: dict[str, Any], policy: EnginePolicy, cycle_id: str, seed: int | None = None
) -> dict[str, Any]:
    from novarq.architecture.factory import count_parameters

    for k, v in h.proposed_change.items():
        policy.check_change(k, v)
    cfg = copy.deepcopy(parent_cfg)
    for k, v in h.proposed_change.items():
        _set(cfg, k, v)
    if seed is not None:
        policy.check_change("train.seed", seed)
        cfg["train"]["seed"] = seed
    suffix = f"-s{cfg['train']['seed']}"
    cfg["run_name"] = f"{cycle_id}-{h.weakness}{suffix}".replace("_", "-")
    cfg["parent_run"] = parent_cfg["run_name"]
    cfg["output_root"] = str(policy.check_path(policy.sandbox_root / "runs"))
    cfg["notes"] = f"research-engine candidate for {h.hypothesis_id}: {h.proposed_change}"
    cfg["train"]["max_wall_seconds"] = min(
        policy.quota.max_wall_seconds, cfg["train"].get("max_wall_seconds") or policy.quota.max_wall_seconds
    )
    if cfg["train"]["max_steps"] > policy.quota.max_steps:
        raise ValueError("parent step budget exceeds engine quota")
    exp = experiment_config_from_dict(cfg)  # schema validation
    n_child, n_parent = count_parameters(exp.model), count_parameters(experiment_config_from_dict(parent_cfg).model)
    if n_child > policy.quota.max_parameters or n_child > n_parent * (1 + policy.quota.max_param_growth):
        raise ValueError(f"candidate has {n_child} params (parent {n_parent}) - violates quota")
    return exp.to_dict()


# ---------------------------------------------------------------- EXECUTE
def execute(cfg: dict[str, Any], policy: EnginePolicy, registry_path: Path, timeout: float) -> dict[str, Any]:
    """Run training + validation evaluation in isolated subprocesses with a sanitized environment."""
    cfg_dir = policy.check_path(policy.sandbox_root / "configs")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / f"{cfg['run_name']}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    env = sandbox_env()
    t0 = time.time()
    train = subprocess.run(  # nosec B603 - fixed argv, no shell
        [sys.executable, "scripts/train.py", "--config", str(cfg_path), "--registry", str(registry_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    result: dict[str, Any] = {
        "config_path": str(cfg_path),
        "train_returncode": train.returncode,
        "train_stdout_tail": train.stdout[-2000:],
        "train_stderr_tail": train.stderr[-2000:],
    }
    if train.returncode == 0:
        run_dir = Path(cfg["output_root"]) / cfg["run_name"]
        ev = subprocess.run(  # nosec B603
            [
                sys.executable,
                "scripts/evaluate.py",
                "--run",
                str(run_dir),
                "--split",
                "val",
                "--registry",
                str(registry_path),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        result.update(
            {
                "eval_returncode": ev.returncode,
                "eval_stdout_tail": ev.stdout[-2000:],
                "eval_stderr_tail": ev.stderr[-2000:],
            }
        )
    result["duration_s"] = time.time() - t0
    return result


# ---------------------------------------------------------------- EVALUATE / VERIFY
def _cross_items(items: dict[str, list[int]]) -> list[int]:
    out: list[int] = []
    for k in sorted(items):
        if k.startswith("recall/") and "/within/" not in k:
            out += items[k]
    return out


def evaluate_candidate(parent: Observation, child: Observation) -> dict[str, Any]:
    if child.status != "completed" or child.report is None or child.items is None:
        return {"passes": False, "reason": f"candidate status={child.status} or missing evaluation"}
    if parent.report is None or parent.items is None:
        return {"passes": False, "reason": "parent lacks a validation report"}
    a, b = _cross_items(parent.items), _cross_items(child.items)
    if len(a) != len(b):
        return {"passes": False, "reason": "evaluation sets differ - comparison is not paired"}
    paired = paired_bootstrap(a, b)
    dloss = child.report["language_modeling"]["cross_entropy"] - parent.report["language_modeling"]["cross_entropy"]
    stab = child.report["stability"]
    stable = all(v for k, v in stab.items() if k.endswith("_ok") or k in ("streaming_consistent", "memory_bounded"))
    c = ACCEPTANCE_CRITERIA
    checks = {
        "primary_improvement": paired["mean_diff"] >= float(c["min_primary_improvement"]),  # type: ignore[arg-type]
        "ci_low_above_zero": paired["ci95_low"] > 0,
        "no_lm_regression": dloss <= float(c["max_val_loss_regression"]),  # type: ignore[arg-type]
        "stability": stable,
    }
    return {"passes": all(checks.values()), "checks": checks, "paired_cross_segment": paired, "val_lm_loss_diff": dloss}


# ---------------------------------------------------------------- full cycle
def run_cycle(
    parent_run: str,
    registry_path: str | Path = "artifacts/registry/experiments.sqlite",
    baseline_run: str | None = None,
    execute_experiments: bool = False,
    verify_seed: int | None = None,
    max_hypotheses: int = 1,
    policy: EnginePolicy | None = None,
    results_dir: str | Path = "experiments/results",
    timeout: float = 3 * 3600,
) -> CycleRecord:
    policy = policy or EnginePolicy()
    reg_path = Path(registry_path)
    reg = ExperimentRegistry(reg_path)
    audit = AuditLog(reg_path.parent / "audit.jsonl")
    cycle_id = "cyc" + time.strftime("%Y%m%d%H%M%S", time.gmtime())
    parent = observe(reg, parent_run)
    base = observe(reg, baseline_run) if baseline_run else None
    record = CycleRecord(
        cycle_id,
        parent_run,
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        observations={
            "parent": {
                "run": parent.run_name,
                "status": parent.status,
                "val_loss": parent.val_loss,
                "train_loss": parent.train_loss,
                "summary": (parent.report or {}).get("memory_and_reasoning", {}).get("summary"),
            }
        },
    )
    weaknesses = diagnose(parent, base)
    record.weaknesses = [asdict(w) for w in weaknesses]
    hyps = hypothesize(weaknesses, parent.config)[:max_hypotheses]
    record.hypotheses = [asdict(h) for h in hyps]
    audit.append(
        "research_cycle_start",
        {"cycle": cycle_id, "parent": parent_run, "weaknesses": [w.code for w in weaknesses]},
        actor="research_engine",
    )
    quota = policy.quota.max_runs_per_cycle
    runs_used = 0
    for h in hyps:
        exp_rec: dict[str, Any] = {"hypothesis_id": h.hypothesis_id}
        try:
            cfg = design(h, parent.config, policy, cycle_id)
        except (ValueError, NovarqError) as exc:  # policy or schema violation: record, never run
            exp_rec.update({"designed": False, "error": f"{type(exc).__name__}: {exc}"})
            record.experiments.append(exp_rec)
            continue
        exp_rec.update({"designed": True, "run_name": cfg["run_name"], "change": h.proposed_change})
        if execute_experiments and runs_used < quota:
            exp_rec["execution"] = execute(cfg, policy, reg_path, timeout)
            runs_used += 1
            child = observe(reg, cfg["run_name"])
            ev = evaluate_candidate(parent, child)
            exp_rec["evaluation"] = ev
            if ev["passes"] and verify_seed is not None and runs_used < quota:
                vcfg = design(h, parent.config, policy, cycle_id, seed=verify_seed)
                exp_rec["verification_execution"] = execute(vcfg, policy, reg_path, timeout)
                runs_used += 1
                exp_rec["verification"] = evaluate_candidate(parent, observe(reg, vcfg["run_name"]))
            verified = ev["passes"] and (verify_seed is None or exp_rec.get("verification", {}).get("passes", False))
            decision = "recommend_promotion" if verified else "reject"
            reg.update_run(cfg["run_name"], decision=decision)
            exp_rec["decision"] = decision
        else:
            exp_rec["decision"] = "planned_not_executed"
        record.experiments.append(exp_rec)
    recs = [e for e in record.experiments if e.get("decision") == "recommend_promotion"]
    record.recommendation = (
        {"action": "request_promotion", "candidate": recs[0]["run_name"], "requires": "founder approval"}
        if recs
        else {"action": "keep_parent", "reason": "no candidate met the pre-registered criteria"}
    )
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{cycle_id}.json").write_text(json.dumps(asdict(record), indent=2, sort_keys=True, default=str) + "\n")
    audit.append(
        "research_cycle_end", {"cycle": cycle_id, "recommendation": record.recommendation}, actor="research_engine"
    )
    reg.log_event(parent_run, "research_cycle", {"cycle": cycle_id, "recommendation": record.recommendation})
    return record


__all__ = ["ACCEPTANCE_CRITERIA", "design", "diagnose", "evaluate_candidate", "hypothesize", "observe", "run_cycle"]
