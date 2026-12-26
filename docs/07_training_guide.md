# 7. Training guide

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev]"
python scripts/prepare_data.py                    # ~1 min: download (pinned, hashed), clean, tokenizer, manifest
python scripts/train.py --config configs/rim0_rim.json            # resumes automatically if a checkpoint exists
python scripts/evaluate.py --run artifacts/runs/rim0-rim-s1234 --split val
```

Smoke test (about 5 seconds on CPU): `python scripts/prepare_data.py --smoke --out artifacts/data/smoke
--tokenizer artifacts/tokenizer/smoke --vocab-size 1024 && python scripts/train.py --config configs/smoke_rim.json`.

## What a training step does

The trainer (`src/novarq/training/trainer.py`) runs these steps in order:

1. Load and validate the config; seed Python, NumPy and torch.
2. Build a randomly initialised model and report its exact parameter count.
3. Load the tokenizer. Check that its vocab and fingerprint match both the config and the
   prepared data.
4. Load the prepared train/val splits. Build the deterministic mixed dataset: story chunks plus
   synthetic recall and reasoning documents. Item i depends only on (seed, i).
5. Run the forward pass over segments with memory (reset per sample, which is a document
   boundary). Compute the masked causal cross-entropy plus auxiliary losses.
6. Backward, unscale (AMP), clip the gradient norm, then optimizer and scheduler steps.
7. Write metrics to `metrics.jsonl`. Every `eval_every` steps, compute validation loss, perplexity
   and accuracy, with optional early stopping.
8. Every `checkpoint_every` steps, save an atomic, validated checkpoint (see doc 09).

## Run directory

```
artifacts/runs/<run_name>/
  config.json  hardware.json  status.json  metrics.jsonl
  checkpoints/ckpt-XXXXXXXX.pt (+ .json sidecar)  last_good.json
  eval/report_val.json  eval/items_val.json  (eval/report_test.json)
```

## Failure handling

| condition | detection | outcome |
|---|---|---|
| NaN / Inf loss | `torch.isfinite(loss)` | run `failed`, last good checkpoint kept |
| exploding gradient | pre-clip norm > `explode_grad_norm` or non-finite | `failed` |
| GPU OOM | `torch.cuda.OutOfMemoryError` | `failed`, message recorded |
| invalid shapes / ids | model input validation | `failed` |
| missing data / tokenizer mismatch | at start-up | exception before training |
| Ctrl-C | `KeyboardInterrupt` | checkpoint saved, run `interrupted` (resumable) |
| wall-clock budget | `max_wall_seconds` | checkpoint saved, `interrupted` |

A run is marked `completed` only when every step succeeded. All of these cases have tests in
`tests/integration/test_training.py`.
