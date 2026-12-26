# 6. Model configuration guide

Configs are JSON files (`configs/*.json`) validated by `novarq.config`. Unknown keys are
rejected, so typos fail loudly. Validate all of them with:

```bash
python scripts/validate_configs.py configs   # schema + exact parameter count + training-memory estimate
```

## Top level

| key | meaning |
|---|---|
| `run_name` | unique id `[A-Za-z0-9-_.]`, also the run directory name |
| `model`, `data`, `train` | sections below |
| `tokenizer_dir` | trained NOVARQ TOKENIZER-1 directory (vocab must equal `model.vocab_size`) |
| `output_root` | where run directories are created |
| `parent_run` | lineage (set by the research engine) |

## `model`

| key | default | notes |
|---|---|---|
| `architecture` | `baseline` | `baseline` (A), `memory` (B), `rim` (C) |
| `vocab_size` | 8192 | must match the tokenizer exactly |
| `d_model`, `n_layers`, `n_heads`, `d_ff` | 128, 4, 4, 512 | `d_model % n_heads == 0` |
| `segment_len` | 64 | attention window and memory segment |
| `dropout` | 0.0 | |
| `tie_embeddings` | true | |
| `memory.num_slots` | 16 | capacity K |
| `memory.num_heads` | 1 | 1 = the single-head equations of the spec |
| `memory.read_layer` | -1 | block after which memory is read (-1 = last) |
| `memory.write_gate_bias` | -1.0 | negative = conservative writes at init |
| `memory.write_sparsity_weight` | 0.0 | λ of the write-sparsity loss |
| `memory.use_fusion_gate` | true | ablation switch for G_s |
| `adaptive_compute.enabled` | false | `rim` only |
| `adaptive_compute.min_iters/max_iters` | 1 / 4 | hard bounds |
| `adaptive_compute.halt_threshold` | 0.99 | 1 − ε |
| `adaptive_compute.ponder_cost` | 0.01 | τ |

## `data`

`prepared_dir`, `segments_per_sample` (S), `layout_segment_len` (0 = model segment length;
used to give a full-context reference the same 64 × 4 samples), `recall_fraction`,
`reasoning_fraction`.

## `train`

`seed, max_steps, batch_size, grad_accum_steps, lr, min_lr, warmup_steps, weight_decay, betas,
grad_clip, explode_grad_norm, mixed_precision, eval_every, eval_batches, log_every,
checkpoint_every, keep_checkpoints, early_stopping_patience, device (auto|cpu|cuda), num_threads,
max_wall_seconds`.

## Scaling targets

| tier | params | example |
|---|---|---|
| RIM-0 | 1–5M | `d_model=128, n_layers=4(+memory), vocab 8192` gives 2.03M (trained here) |
| RIM-1 | 5–20M | `d_model=256, n_layers=6, d_ff=1024, vocab 8192` gives about 7M; `d_model=384, n_layers=6` about 14M |
| RIM-2 | 20–50M | only after RIM-1 feasibility is shown |

Always run `scripts/validate_configs.py` first. Training memory is estimated from the parameter
count, AdamW state and activations. On notebooks, `fit_config_to_hardware` halves the micro-batch
(doubling accumulation, so the effective batch and the data order are unchanged) until the
estimate fits 70% of GPU memory.
