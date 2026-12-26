# 10. Evaluation methodology and pre-registration

This file was committed to git **before** any trained RIM-0 model was evaluated. The commit
timestamp is the pre-registration record. Changes after that point must be listed under
"Amendments" with a reason.

## 10.1 Models compared (principal, matched comparison)

| id | config | description |
|---|---|---|
| A | `configs/rim0_baseline.json` | 5-layer transformer, 64-token window |
| B | `configs/rim0_memory.json` | 4 layers + memory read after the last block |
| C | `configs/rim0_rim.json` | NOVARQ RIM-1 (RIM-0 size): 4 layers + memory read after block 2 |

All three models get the same tokenizer, data mixture and order (item i is a pure function of
(seed, i)), 2,000 optimiser steps × 16 samples × 256 tokens, the same AdamW and cosine schedule,
and the same hardware (CPU). Parameters are within 1%.

**Reference (not a matched competitor):** A-full (`configs/rim0_baseline_fullctx.json`) has the
same parameters as A but attends over all 256 tokens. It shows the upper bound reachable with
unrestricted attention.

**Ablations (exploratory):** C without fusion gate, C with K = 4 slots, C + ACT
(3 blocks + shared ACT block).

**Repeat seeds:** A, B and C are trained with seeds 1234 and 2025.

## 10.2 Evaluation data

* **Language modelling:** the validation split (2,377 documents, used for model selection and
  by the research engine) and the **test split**, an independent copy of the official TinyStories
  validation file that is deduplicated against training. The test split is used **once** for the
  final report and never for tuning. Metrics: cross-entropy (nats per token), perplexity,
  next-token accuracy, and loss by segment index.
* **Memory suite:** synthetic documents of 4 × 64 tokens containing a fact
  ("The code for the red box is 583.") in segment 0 and a question in segment q. Variants:
  `single` (q = 1, 2, 3), `multi` (3 competing facts), `overwrite` (fact updated in segment 1,
  question in segment 2 or 3), `within` (fact and question in the same segment; a control that
  needs no memory). The validation suite uses training entity combinations with validation filler
  text. The **test suite uses held-out colour×object combinations and test filler text**
  (generalisation to unseen entities). There are 200 items per variant and distance.
* **Reasoning:** packed one-digit addition/subtraction (held-out operand pairs on test) and
  three-person height ordering. Metric: per-answer-token accuracy.

Answer scoring uses teacher forcing: an item counts as correct when the argmax prediction at each
of the 3 answer-digit positions equals the target (exact match). Chance is 10^−3 for exact match
and 0.1 per digit.

## 10.3 Primary metrics and confirmatory hypotheses

1. **Primary (H1):** cross-segment recall exact match (all variants except `within`, pooled) on
   the **test** suite. It is confirmed if B and C each beat A by ≥ 0.20 absolute, with the paired
   bootstrap 95% CI of the difference excluding 0, for **both** seeds.
2. **Secondary (H2):** test-split LM cross-entropy of C ≤ A + 0.03 nats, averaged over seeds.
3. Everything else (read depth, gate, K, ACT, per-variant breakdowns, reasoning) is
   **exploratory** and is reported without confirmatory claims.

## 10.4 Statistics

* Per-model CIs: percentile bootstrap over items (2,000 resamples).
* Model comparisons: paired bootstrap over the *same* items (5,000 resamples) plus an exact
  McNemar test for binary outcomes.
* Seeds: mean ± sample std over 2 seeds. With n = 2, seed variability is only roughly
  characterised, and we say so.

## 10.5 Promotion criteria (research engine and human)

A candidate is *recommended* only if, on the **validation** suite, against its parent and on the
same items:

* cross-segment exact match improves by ≥ 0.05 absolute with paired CI low > 0;
* validation LM cross-entropy does not regress by more than 0.02 nats;
* all stability checks pass (causality, streaming consistency, memory bound, batch isolation);
* if resources permit, a repeat seed also passes.

Recommendation never equals promotion. Promotion requires the founder to run
`scripts/approve_promotion.py` interactively.

## 10.6 Amendments

None at the time of pre-registration. Post-registration changes, each made after seeing
seed-1234 results and therefore **exploratory**:

1. Added `rim0_baseline_recall50` as a control for the research engine's hypothesis.
2. Added the same-segment-control diagnostic rule to the research engine, and the recall
   learnability diagnostic (`scripts/diagnostics/`).
3. `rim0_rim_k4` was not run because of the time budget.
4. Per-run efficiency numbers were found to be contaminated by concurrent jobs and are replaced
   by a controlled sequential benchmark (`scripts/benchmark_efficiency.py`).
5. Language-modelling loss by segment is reported per 64-token layout segment for all models,
   including the 256-token-window reference (bug fix; the reference was re-evaluated).

The primary metrics, test-set usage and promotion criteria were **not** changed.
