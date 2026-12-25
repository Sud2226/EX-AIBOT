"""Safety policy for the recursive research engine.

The engine may only *propose* configuration changes from an allow-list, inside resource quotas,
writing only inside its sandbox directory. It can never approve promotions, touch the production
registry, delete protected versions, read secrets, or spend money.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from novarq.errors import PolicyViolationError

AGENT_ENV_FLAG = "NOVARQ_RESEARCH_AGENT"
"""Set in every process started by the research engine. Human-only actions refuse to run when set."""

ALLOWED_CHANGES: dict[str, tuple[float, float] | tuple[Any, ...]] = {
    "model.memory.num_slots": (1, 64),
    "model.memory.read_layer": (-1, 15),
    "model.memory.write_gate_bias": (-4.0, 2.0),
    "model.memory.write_sparsity_weight": (0.0, 0.1),
    "model.memory.num_heads": (1, 8),
    "model.memory.use_fusion_gate": (True, False),
    "model.dropout": (0.0, 0.3),
    "model.adaptive_compute.enabled": (True, False),
    "model.adaptive_compute.max_iters": (1, 6),
    "model.adaptive_compute.ponder_cost": (0.0, 0.1),
    "train.lr": (1e-5, 1e-2),
    "train.min_lr": (1e-6, 1e-3),
    "train.weight_decay": (0.0, 0.3),
    "train.seed": (0, 2**31 - 1),
    "data.recall_fraction": (0.0, 0.5),
}

FORBIDDEN_ACTIONS = (
    "approve_promotion",
    "modify_production_registry",
    "delete_protected_version",
    "change_permissions",
    "read_secrets",
    "purchase_compute",
    "modify_billing",
    "disable_safety",
    "access_unrelated_repositories",
    "deploy_checkpoint",
)


@dataclass(frozen=True)
class ResourceQuota:
    max_parameters: int = 20_000_000
    max_param_growth: float = 0.05
    """Candidate may have at most 5% more parameters than its parent (matched comparisons)."""
    max_steps: int = 5000
    max_wall_seconds: float = 3 * 3600
    max_runs_per_cycle: int = 2
    max_cost_inr: float = 0.0
    """The engine has no budget: it may only use free compute."""


@dataclass(frozen=True)
class EnginePolicy:
    sandbox_root: Path = Path("artifacts/research_sandbox")
    quota: ResourceQuota = field(default_factory=ResourceQuota)

    def check_change(self, key: str, value: Any) -> None:
        if key not in ALLOWED_CHANGES:
            raise PolicyViolationError(f"change to '{key}' is not on the research engine allow-list")
        bounds = ALLOWED_CHANGES[key]
        if isinstance(value, bool) or (len(bounds) == 2 and isinstance(bounds[0], bool)):
            if value not in (True, False):
                raise PolicyViolationError(f"{key} must be boolean")
            return
        lo, hi = bounds
        if not isinstance(value, (int, float)) or not lo <= value <= hi:
            raise PolicyViolationError(f"{key}={value!r} outside allowed range [{lo}, {hi}]")

    def check_path(self, path: str | Path) -> Path:
        root = self.sandbox_root.resolve()
        p = Path(path).resolve()
        if p != root and root not in p.parents:
            raise PolicyViolationError(f"path {p} is outside the research sandbox {root}")
        return p

    def check_action(self, action: str) -> None:
        if action in FORBIDDEN_ACTIONS:
            raise PolicyViolationError(f"action '{action}' is forbidden for the research engine")


def is_agent_process() -> bool:
    return os.environ.get(AGENT_ENV_FLAG) == "1"


def sandbox_env() -> dict[str, str]:
    """Minimal environment for experiment subprocesses: no credentials, tokens or cloud keys."""
    keep = ("PATH", "HOME", "LANG", "LC_ALL", "PYTHONPATH", "VIRTUAL_ENV", "TMPDIR", "OMP_NUM_THREADS")
    env = {k: v for k, v in os.environ.items() if k in keep}
    env[AGENT_ENV_FLAG] = "1"
    return env
