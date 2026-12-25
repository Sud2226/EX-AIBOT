#!/usr/bin/env bash
# Run a list of training configs sequentially (one "lane"). Usage: scripts/run_queue.sh cfg1 cfg2 ...
set -u
for cfg in "$@"; do
  echo "[queue] $(date -u +%FT%TZ) start $cfg"
  python scripts/train.py --config "$cfg" || echo "[queue] FAILED $cfg"
done
echo "[queue] done"
