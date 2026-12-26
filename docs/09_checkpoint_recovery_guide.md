# 9. Checkpoint recovery guide

## Contents of a checkpoint

Model weights, optimizer, scheduler, GradScaler, step, epoch, RNG states (Python, NumPy, torch,
CUDA), tokens seen, wall time, best validation loss, early-stopping counter, full experiment
config, model config, model version, tokenizer fingerprint and version, dataset manifest SHA-256
and version, and a `trained` flag.

## Guarantees (`src/novarq/training/checkpoint.py`)

1. **Atomic:** the checkpoint is written to `*.tmp`, fsynced, then `os.replace`d.
2. **Hashed:** a `ckpt-N.json` sidecar stores its SHA-256. Hash mismatch means corrupt, and the
   file is never loaded.
3. **Validated:** after saving, the file is re-loaded into a *fresh* model and its logits are
   compared with the in-memory weights on a probe input. Only then is it recorded in
   `last_good.json`.
4. **Rotation** keeps `keep_checkpoints` newest files and never deletes the last-known-good one,
   so the only valid checkpoint is never overwritten.
5. **Resume** picks the newest checkpoint whose hash verifies and silently skips truncated ones.
   It refuses checkpoints whose tokenizer or model config differ from the experiment.

## Recovering

```bash
python scripts/train.py --config <same config>   # resume is the default
cat artifacts/runs/<run>/status.json             # status, error, last_good_checkpoint
```

## Tested behaviour

* Interrupt at step 13 and resume to 20 gives weights **bit-identical** to an uninterrupted run
  (`test_interrupted_training_resumes_bit_exact`).
* A truncated latest checkpoint means resume falls back to the previous valid one.
* A flipped byte is detected as corrupt.
* A checkpoint loads in a separate Python process with identical outputs.

## Storage

Checkpoints are gitignored (`*.pt`, `artifacts/`). They must be kept on persistent storage that
you control (Drive, a Kaggle dataset set to private, or a local disk).
