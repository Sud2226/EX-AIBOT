"""Promotion requests (engine) and approvals (founder only) for the production model registry.

* The research engine may call :func:`request_promotion`; it writes a *pending* request file.
* Only :func:`approve_promotion` writes ``model_registry/production.json``. It refuses to run inside
  a research-engine process, requires an explicit confirmation phrase typed by the approver, and
  re-checks that the candidate's recorded decision is ``recommend_promotion``.
* Production entries are protected: they cannot be deleted through this code base.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from novarq.errors import PolicyViolationError
from novarq.registry.experiments import ExperimentRegistry
from novarq.safety.audit import AuditLog
from novarq.safety.policy import is_agent_process

CONFIRM_PHRASE = "I APPROVE PROMOTION"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def request_promotion(
    registry: ExperimentRegistry, run_name: str, evidence: dict[str, Any], requests_dir: Path, audit: AuditLog
) -> Path:
    run = registry.get(run_name)
    if run["decision"] != "recommend_promotion":
        raise PolicyViolationError("only candidates recommended under the pre-registered criteria can be requested")
    requests_dir.mkdir(parents=True, exist_ok=True)
    rid = f"promo-{uuid.uuid4().hex[:10]}"
    path = requests_dir / f"{rid}.json"
    path.write_text(
        json.dumps(
            {"request_id": rid, "run_name": run_name, "created_utc": _now(), "status": "pending", "evidence": evidence},
            indent=2,
        )
        + "\n"
    )
    audit.append("promotion_requested", {"request_id": rid, "run": run_name}, actor="research_engine")
    return path


def approve_promotion(
    request_path: Path,
    approver: str,
    confirmation: str,
    registry: ExperimentRegistry,
    production_path: Path,
    audit: AuditLog,
) -> dict[str, Any]:
    if is_agent_process():
        audit.append(
            "promotion_approval_blocked",
            {"request": str(request_path), "reason": "agent process"},
            actor="research_engine",
        )
        raise PolicyViolationError("promotion approval is not permitted from a research-engine process")
    if confirmation != CONFIRM_PHRASE:
        raise PolicyViolationError("confirmation phrase does not match - promotion not approved")
    if not approver.strip():
        raise PolicyViolationError("approver name is required")
    req = json.loads(request_path.read_text())
    if req["status"] != "pending":
        raise PolicyViolationError(f"request already {req['status']}")
    run = registry.get(req["run_name"])
    if run["decision"] != "recommend_promotion" or run["status"] != "completed":
        raise PolicyViolationError("candidate no longer satisfies promotion preconditions")
    prod: dict[str, Any] = json.loads(production_path.read_text()) if production_path.is_file() else {"versions": []}
    entry = {
        "model_id": run["model_id"],
        "model_version": run["model_version"],
        "run_name": run["run_name"],
        "run_dir": run["run_dir"],
        "approved_by": approver,
        "approved_utc": _now(),
        "protected": True,
        "request_id": req["request_id"],
    }
    prod["versions"].append(entry)
    production_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = production_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(prod, indent=2) + "\n")
    tmp.replace(production_path)
    req.update({"status": "approved", "approved_by": approver, "decided_utc": _now()})
    request_path.write_text(json.dumps(req, indent=2) + "\n")
    audit.append("promotion_approved", entry, actor=approver)
    return entry


def protected_runs(production_path: Path) -> set[str]:
    if not production_path.is_file():
        return set()
    return {v["run_name"] for v in json.loads(production_path.read_text())["versions"] if v.get("protected")}
