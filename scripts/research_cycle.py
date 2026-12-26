"""Run one NOVARQ RESEARCH ENGINE-1 cycle.

Default is a dry run (observe/diagnose/hypothesize/design only). Training a candidate requires
--execute; it is bounded by the engine quota and never touches production artifacts.

    python scripts/research_cycle.py --parent rim0-rim-s1234 --baseline rim0-baseline-s1234
    python scripts/research_cycle.py --parent rim0-rim-s1234 --execute
"""

from __future__ import annotations

import argparse
import json

from novarq.recursive_engine.engine import run_cycle


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--baseline")
    ap.add_argument("--execute", action="store_true", help="actually train candidate experiments")
    ap.add_argument("--verify-seed", type=int)
    ap.add_argument("--max-hypotheses", type=int, default=1)
    ap.add_argument("--registry", default="artifacts/registry/experiments.sqlite")
    ap.add_argument("--results-dir", default="experiments/results")
    args = ap.parse_args()
    rec = run_cycle(
        args.parent,
        args.registry,
        args.baseline,
        args.execute,
        args.verify_seed,
        args.max_hypotheses,
        results_dir=args.results_dir,
    )
    print(
        json.dumps(
            {
                "cycle": rec.cycle_id,
                "weaknesses": [w["code"] for w in rec.weaknesses],
                "hypotheses": [h["hypothesis_id"] for h in rec.hypotheses],
                "experiments": [{k: e.get(k) for k in ("run_name", "decision", "evaluation")} for e in rec.experiments],
                "recommendation": rec.recommendation,
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
