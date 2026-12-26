"""Train a NOVARQ model from a JSON experiment config (CPU or CUDA, resumable).

Usage:
    python scripts/train.py --config configs/rim0_rim.json
    python scripts/train.py --config configs/smoke_rim.json --no-resume
Overrides (for notebooks): --max-steps, --batch-size, --device, --run-name, --output-root
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys

from novarq.config import load_experiment_config
from novarq.safety.policy import is_agent_process
from novarq.training.trainer import Trainer


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--device")
    ap.add_argument("--run-name")
    ap.add_argument("--output-root")
    ap.add_argument("--registry", default="artifacts/registry/experiments.sqlite")
    args = ap.parse_args()
    cfg = load_experiment_config(args.config)
    train_over = {
        k: v
        for k, v in {"max_steps": args.max_steps, "batch_size": args.batch_size, "device": args.device}.items()
        if v is not None
    }
    if train_over:
        cfg = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, **train_over))
    top = {k: v for k, v in {"run_name": args.run_name, "output_root": args.output_root}.items() if v is not None}
    if top:
        cfg = dataclasses.replace(cfg, **top)
    cfg.validate()
    origin = "research_engine" if is_agent_process() else "manual"
    trainer = Trainer(cfg, registry_path=args.registry, origin=origin)
    print(
        f"[novarq] run={cfg.run_name} arch={cfg.model.architecture} "
        f"params={trainer.param_count:,} device={trainer.device}"
    )
    result = trainer.train(resume=not args.no_resume)
    print(
        json.dumps(
            {
                "status": result.status,
                "step": result.final_step,
                "train_loss": result.train_loss,
                "val_loss": result.val_loss,
                "error": result.error,
            }
        )
    )
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
