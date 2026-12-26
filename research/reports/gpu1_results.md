# GPU iteration 1: results

Pre-registration: [`research/hypotheses/gpu1_preregistration.md`](../hypotheses/gpu1_preregistration.md),
committed before the runs. Tables: [`experiments/results/gpu1_comparison_test.md`](../../experiments/results/gpu1_comparison_test.md)
(confirmatory) and [`gpu1_comparison_val.md`](../../experiments/results/gpu1_comparison_val.md).

**Run:** 2026-12-26, Kaggle free tier, 1× Tesla T4 (2 visible, 1 used), torch 2.11 + CUDA 13.0,
mixed precision. The 6 runs × 12,000 steps took 17–19 minutes each, about **1.8 GPU-hours** in total.
Cost ₹0. All runs completed with no NaN or OOM events. Every stability check passed (causality, batch
isolation, streaming consistency, bounded memory).

Provenance note: the tables were copied from the notebook's printed output, which the founder
pasted. The per-run JSON reports and metrics are in the notebook's `gpu1_results.zip`, which is
not yet in the repository.

## Hypotheses (test split, mean ± sd over 2 seeds)

| id | prediction | result | verdict |
|---|---|---|---|
| gate | A's same-segment recall EM ≥ 0.50 | **1.000 and 0.990** | **passed**: the skill was learned, so G1 is testable |
| G1 | B, C beat A on cross-segment recall EM by ≥ 0.20 (CI excludes 0, both seeds) | A 0.0013 ± 0.0009, B 0.0003 ± 0.0004, C 0.0003 ± 0.0004. Chance is 0.001. Every paired Δ is within ±0.002 and every McNemar p ≥ 0.25 | **not supported** |
| G2 | C's test CE ≤ A + 0.03 nats | C **2.2433 ± 0.0029** vs A **2.3711 ± 0.0008** (Δ −0.128) | **supported** |
| G3 (expl.) | C ≥ B on recall EM and CE | CE: C better than B on both seeds (−0.011, −0.015). Recall: both at chance | supported on CE, untestable on recall |

## What this means

1. **The memory improves language modelling by a lot, and the improvement comes from the memory.**
   On segments 1–3, which have earlier context, test CE falls from 2.651 (A) to 2.442 (B) and 2.419
   (C), about 0.21–0.23 nats. On segment 0, which has no earlier context, the memory models are
   slightly *worse* (1.97 vs 1.95). So the gain comes from carrying information across segments,
   not from extra capacity. The gap is about 2× larger than in RIM-0, where it was 0.06 nats on CPU
   with 1/12 of the budget.
2. **The memory does not carry exact facts.** All models, baseline included, learned same-segment
   fact recall perfectly, and on *held-out* entities too. Neither memory model can retrieve a
   3-digit code stored one or more segments earlier. It stays at chance after about 96k recall
   training examples. The memory evidently stores a compressed gist (topic, characters, style) that
   helps prediction, not addressable key→value facts. This is a clean negative result for the
   central recall claim in its current form.
3. **Anomaly: `gpu1-rim-s2025` never learned same-segment recall** (EM 0.005), although its LM loss
   is the best of all six runs. One of two RIM seeds failing a skill that every other run learned
   points to optimisation sensitivity, for example the read gate drowning out the in-segment copy
   signal. It is not explained yet.
4. **Arithmetic does not generalise.** Val accuracy is 1.000 for all models (training entity and
   number pairs). Test accuracy is 0.32–0.64 on *held-out* pairs. That is memorisation, not a
   learned procedure, and it is unrelated to the memory.
5. **Cost of memory:** forward throughput falls from about 27.5k to about 19k tokens/s (−30%) for B
   and C. That is measured by the evaluation lab on the same T4, which is busy with nothing else.

## Recommended next step (not run; needs a decision)

A cheap diagnostic (D-2) asks whether this memory *can* store an exact fact at all. Train B and C
on cross-segment recall only, with no stories, for about 2,000 steps. That takes about 5 GPU-minutes
per model.
* If EM rises, the mechanism works but the 25% mixture with stories drowns the signal. Next: a
  recall curriculum or an auxiliary loss.
* If EM stays at chance, the write/read path cannot bind keys to values. Next: an architectural
  change, such as key-addressed writes (separate key/value projections in slot attention) or more
  slots.

No claims are made beyond this 2M-parameter model, this synthetic task and TinyStories.
