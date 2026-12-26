# GPU iteration 1: pre-registration

Committed **before** any GPU1 run was trained, on 2026-12-26. The git history of this file is the
timestamp. Changes made after results exist must be listed in the "Deviations" section and must not
edit the text above it.

## Why this iteration

In RIM-0 (CPU), every model was at chance on fact recall, including the same-segment control. The
recall hypothesis H1 could therefore not be tested. The learnability diagnostic D-1 showed that the
task becomes learnable after about 40k recall examples. RIM-0 runs saw about 8k. GPU1 changes only
the training budget so that the models see enough recall examples.

## Design (fixed)

| item | value |
|---|---|
| models | A baseline (5 layers), B memory (last-layer read), C RIM (mid-depth read): the same architectures and parameter counts as RIM-0 (2.04M / 2.03M / 2.03M) |
| configs | `configs/gpu1_{baseline,memory,rim}_s{1234,2025}.json` |
| data | `novarq-tinystories-v1`, unchanged (same manifest, tokenizer, recall share 0.25, reasoning share 0.10) |
| budget | 12,000 steps × 32 samples × 4 segments × 64 tokens = 98.3M token positions per run (12× RIM-0). This is about 96k recall documents and about 5 passes over the 9.46M-token story pool |
| optimiser | unchanged except warmup 500 steps; lr 3e-3 → 3e-4 cosine |
| hardware | Kaggle free GPU (T4), mixed precision. Zero spend |
| evaluation | `scripts/evaluate.py` at the final step; the val split for monitoring; the **test split once, at the end** (confirmatory) |
| statistics | paired bootstrap 95% CI and exact McNemar test on the same test items, per seed; mean ± sd over 2 seeds |

## Hypotheses

* **G1 (confirmatory, replaces untested H1).** Cross-segment recall exact match on the test split is
  higher for B and C than for A by **≥ 0.20**, with the paired 95% CI excluding 0 for **both** seeds.
* **G2 (confirmatory, replication of H2).** C's test cross-entropy is ≤ A + 0.03 nats (mean over
  seeds).
* **G3 (exploratory).** C ≥ B on cross-segment recall EM and on CE.

## Validity gate (decided before results)

G1 is interpreted only if the **same-segment** recall EM of baseline A is **≥ 0.50** on the test
split. That is the control showing the skill was learned within one segment. If the gate fails,
G1 is reported as "untestable at this budget again" and not as evidence for or against memory.

A cross-segment EM for A that is clearly above chance would indicate leakage across segments and
would be reported as a defect.

## Known confounds (accepted up front)

* About 5 passes over the story text: overfitting is possible. Val curves are logged every 1,000 steps
  and reported. No early stopping, so that all models get an identical budget.
* Two seeds only. Variance claims are limited accordingly.
* GPU numerics (mixed precision) differ from RIM-0 CPU runs. GPU1 results are compared only within
  GPU1, never against RIM-0 numbers.

## Deviations

None in the design. The run was done in an interactive Kaggle session, not a background commit. The tables were copied from the printed notebook output (2026-12-26). Results: [`research/reports/gpu1_results.md`](../reports/gpu1_results.md).
