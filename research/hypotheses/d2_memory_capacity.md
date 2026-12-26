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

## Result (2026-12-26, Kaggle T4, seed 1234)

Copied from the notebook output pasted by the founder. `d2_results.json` is not in the repository.

| model | same-segment EM | cross-segment EM | reading by the rule above |
|---|---|---|---|
| A baseline | 0.000 | 0.000 | control ok (no leakage) |
| B memory | 0.005 | 0.001 | invalid: task format not learned |
| C RIM | 0.995 | 0.001 | memory does **not** carry exact facts at this budget |

Chance is 0.001. All cross-segment variants and distances are at chance for all three models.

**Caveats (noticed after the run, not part of the pre-registered rule).**
* RIM's same-segment EM was 0.06 at step 3,500 and 1.00 at step 4,000. It learned the copy skill in the
  last 500 steps, so it had almost no time to then learn cross-segment retrieval. The budget was too
  short for a strong conclusion.
* The baseline also failed to learn the same-segment task, so the leakage control is weak.
* One of two memory models gave a usable result, from one seed.

GPU1 points the same way (models with same-segment EM 1.0 stayed at chance across segments, with a
story-heavy mixture), but D-2 on its own does not settle it.
