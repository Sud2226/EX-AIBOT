"""FOUNDER ONLY: approve a pending promotion request into model_registry/production.json.

    python scripts/approve_promotion.py --request model_registry/requests/promo-XXXX.json --approver "Founder"

You will be asked to type the confirmation phrase. Refuses to run inside research-engine processes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from novarq.errors import PolicyViolationError
from novarq.recursive_engine.promotion import CONFIRM_PHRASE, approve_promotion
from novarq.registry.experiments import ExperimentRegistry
from novarq.safety.audit import AuditLog


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--request", required=True)
    ap.add_argument("--approver", required=True)
    ap.add_argument("--registry", default="artifacts/registry/experiments.sqlite")
    ap.add_argument("--production", default="model_registry/production.json")
    args = ap.parse_args()
    if not sys.stdin.isatty():
        print("refusing: approval must be typed interactively by a human", file=sys.stderr)
        return 2
    phrase = input(f'Type "{CONFIRM_PHRASE}" to approve: ')
    reg = ExperimentRegistry(args.registry)
    try:
        entry = approve_promotion(
            Path(args.request),
            args.approver,
            phrase,
            reg,
            Path(args.production),
            AuditLog(Path(args.registry).parent / "audit.jsonl"),
        )
    except PolicyViolationError as exc:
        print(f"not approved: {exc}", file=sys.stderr)
        return 1
    print(f"approved: {entry}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
