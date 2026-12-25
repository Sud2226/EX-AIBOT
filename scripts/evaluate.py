"""Evaluate a checkpoint with the NOVARQ EVALUATION LAB and record results in the registry.

Usage:
    python scripts/evaluate.py --run artifacts/runs/rim0-rim-s1234 --split val
    python scripts/evaluate.py --run artifacts/runs/rim0-rim-s1234 --split test   # final, confirmatory
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from novarq.evaluation.lab import full_evaluation
from novarq.registry.experiments import ExperimentRegistry
from novarq.training.checkpoint import CheckpointManager


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--per-variant", type=int, default=200)
    ap.add_argument("--lm-samples", type=int, default=2000)
    ap.add_argument("--registry", default="artifacts/registry/experiments.sqlite")
    ap.add_argument("--no-registry", action="store_true")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    good = CheckpointManager(run / "checkpoints").last_good()
    if good is None:
        raise SystemExit(f"no valid checkpoint in {run}")
    report, items = full_evaluation(
        good.path,
        cfg["tokenizer_dir"],
        cfg["data"]["prepared_dir"],
        split=args.split,
        per_variant=args.per_variant,
        lm_samples=args.lm_samples,
    )
    report["run_name"] = cfg["run_name"]
    out = run / "eval"
    out.mkdir(exist_ok=True)
    (out / f"report_{args.split}.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (out / f"items_{args.split}.json").write_text(json.dumps(items, sort_keys=True) + "\n")
    if not args.no_registry and args.split == "val":
        reg = ExperimentRegistry(args.registry)
        reg.update_run(
            cfg["run_name"],
            memory_metrics_json=report["memory_and_reasoning"]["summary"],
            benchmark_json={
                "val_lm": report["language_modeling"],
                "synthetic": {k: v for k, v in report["memory_and_reasoning"].items() if k != "summary"},
                "stability": report["stability"],
                "efficiency": report["efficiency"],
            },
        )
    s = report["memory_and_reasoning"]["summary"]
    print(
        json.dumps(
            {"run": cfg["run_name"], "split": args.split, "ppl": report["language_modeling"]["perplexity"], **s},
            indent=None,
        )
    )


if __name__ == "__main__":
    main()
