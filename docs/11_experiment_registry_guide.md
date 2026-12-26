# 11. Experiment registry guide

The registry is an SQLite database at `artifacts/registry/experiments.sqlite`
(`src/novarq/registry/experiments.py`). A JSON export is committed with each report
(`experiments/results/registry_export.json`).

## What is recorded

Each run records: experiment id, timestamp, run name, model id and version, parent run,
architecture, **full config JSON**, parameter count, dataset version and manifest hash, tokenizer
version and hash, seed, steps, tokens, device and GPU type, peak memory, duration, estimated cost
(INR), train and validation loss, perplexity, memory metrics, benchmark metrics, status, failure
text, decision (`recommend_promotion` / `reject`), origin (`manual` / `research_engine`), and the
run directory. An `events` table logs run creation, research cycles and deletions.

Failed runs are recorded with `status='failed'` and the error, never silently dropped.

## Operations (Python)

```python
from novarq.registry.experiments import ExperimentRegistry
reg = ExperimentRegistry("artifacts/registry/experiments.sqlite")
reg.list_runs()                    # all runs
reg.list_runs("failed")            # failed-run inspection
reg.get("rim0-rim-s1234")          # details incl. config, memory metrics, benchmarks
reg.compare(["rim0-baseline-s1234", "rim0-rim-s1234"])
reg.lineage("cyc...-candidate")    # child -> parent -> ...
reg.export("experiments/results/registry_export.json")
```

`delete_run` refuses runs that back a protected production version.

## Reproducing a run

Every row stores the complete config, so `python scripts/train.py --config <exported config>`
on the same dataset manifest and tokenizer hash reproduces the run. On the same CPU and torch
build it is bit-exact (see doc 14).
