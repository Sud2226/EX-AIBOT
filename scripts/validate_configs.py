"""Validate every experiment config in a directory (schema, ranges, parameter count, memory estimate)."""

from __future__ import annotations

import sys
from pathlib import Path

from novarq.architecture.factory import estimate_resources
from novarq.config import load_experiment_config
from novarq.errors import ConfigError


def main(directory: str) -> int:
    failures = 0
    for path in sorted(Path(directory).glob("*.json")):
        try:
            cfg = load_experiment_config(path)
            segments = max(1, cfg.sample_tokens // cfg.model.segment_len)
            est = estimate_resources(cfg.model, cfg.train.batch_size, segments)
            print(
                f"OK   {path.name:32s} arch={cfg.model.architecture:8s} params={est.parameters:>10,} "
                f"est_train_mem={est.total_training_mb:8.1f} MB"
            )
        except (ConfigError, OSError) as exc:
            failures += 1
            print(f"FAIL {path.name}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "configs"))
