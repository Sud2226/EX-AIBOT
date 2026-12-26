# Diagnostic D-2: can the memory store an exact fact across segments at all?

Written and committed **before** any D-2 run, 2026-12-26. It is a diagnostic, not a confirmatory
test of H1/G1, which remain "not supported".

## Question

In GPU1 every model learned recall within a segment and stayed at chance across segments. Either the
story-heavy mixture hid the signal, or the memory write/read path cannot bind a key to a value.

## Design (fixed)

* Models: B (memory), C (RIM) and A (baseline, as a leakage control), the `gpu1` architectures, seed 1234.
* Data: synthetic recall only. No story documents and no reasoning documents; story tokens are used
  only as filler. 75% cross-segment variants (single, multi, overwrite), 25% same-segment ("within").
* Budget: 4,000 steps × 32 samples (96k cross-segment and 32k same-segment examples per model).
  AdamW, lr 3e-3 → 3e-4 cosine, 200 warmup steps, weight decay 0.1, grad clip 1.0.
* Evaluation: exact match on 1,600 items with **held-out** entities and test filler, after training.
  Train-entity accuracy is printed every 500 steps for monitoring only.
* Script: `scripts/diagnostics/memory_fact_capacity.py`. Cost ₹0.

## Reading the result (decided now), per model B and C

| held-out EM | conclusion |
|---|---|
| same-segment < 0.50 | invalid: the model did not learn the task format; no conclusion about memory |
| same-segment ≥ 0.50, cross-segment ≥ 0.50 | the memory **can** carry exact facts; GPU1's failure is the training mixture |
| same-segment ≥ 0.50, cross-segment ≤ 0.05 | it **does not** at this budget, even without distraction; change the memory design |
| otherwise | partial; report the per-distance numbers, no conclusion |

A (no memory) must stay ≤ 0.05 across segments. Otherwise the task leaks and D-2 is void.

Limits: one seed. A failure shows this budget and optimiser did not find a solution, not that none exists.
