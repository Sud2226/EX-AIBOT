# 14. Reproducibility guide

1. **Code:** commit hash of this repository.
2. **Data:** pinned HF revision + SHA-256 of raw files. The prepared-token hashes are in the
   manifest (`datasets/manifests/novarq-tinystories-v1.json`).
3. **Tokenizer:** SHA-256 `9b08e46d…0a42` (8,192 tokens). Every checkpoint stores it.
4. **Config:** the JSON in `configs/` (and the copy inside every checkpoint and registry row).
5. **Randomness:** seeds for Python, NumPy and torch. Data item i = f(seed, i). RNG states are
   checkpointed.

## Determinism achieved

* Same machine, CPU, same torch build: **bit-exact**, including across an interruption and resume
  (tested).
* Different CPU / thread count / torch version: floating-point reduction order differs, so losses
  match only approximately. Expect deviations of about 1e-3 in loss.
* CUDA: not bit-exact by default (non-deterministic kernels). We did not enable
  `torch.use_deterministic_algorithms` because it costs speed. Report GPU results with this
  caveat.

## Environment used for the reported runs

4-core x86_64 CPU (no GPU), 15.7 GB RAM, Python 3.13, torch 2.16.0+cpu, tokenizers 0.23.3,
2 threads per run with 2 runs in parallel. The exact versions are in each run's `hardware.json`.

## Re-running everything

```bash
python scripts/prepare_data.py
scripts/run_queue.sh configs/rim0_baseline.json configs/rim0_rim.json ...   # see experiments/README.md
python scripts/evaluate.py --run artifacts/runs/<run> --split val|test   # per run
python scripts/compare_runs.py --split test --out experiments/results/rim0_comparison_test
python scripts/benchmark_efficiency.py                                    # controlled efficiency benchmark
```
