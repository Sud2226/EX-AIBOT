# Hypotheses register

| id | statement | type | status (RIM-0, see final report) |
|---|---|---|---|
| H1 | Memory models (B, C) beat the matched baseline A by ≥ 0.20 cross-segment recall EM on the test suite | confirmatory | **not supported**: all models at chance, including the same-segment control and the full-context reference |
| H2 | C's test LM cross-entropy ≤ A + 0.03 nats | confirmatory | **supported**: C 2.890 ± 0.001 vs A 2.948 ± 0.002 (2 seeds) |
| H3 | Mid-depth read (C) ≥ last-layer read (B) | exploratory | supported on LM CE (2.890 vs 2.910, 2 seeds); untestable on recall |
| H4 | ACT helps at matched parameters | exploratory | inconclusive: −0.004 nats, 1 seed, halting collapsed to about 1.16 iterations |
| H-engine-1 | Doubling the recall-document share (0.25 to 0.5) at the same budget makes retrieval learnable | engine-generated | **rejected** by the engine (Δ EM = −0.002, CI [−0.004, 0.000]) |
| D-1 | The recall task is learnable by this pipeline at all | diagnostic | **yes**: 2-layer model, recall-only data, EM 0.975 after 1,500 steps × 32 (`scripts/diagnostics/within_recall_learnability.py`) |
| G1 | GPU1: B and C beat A by ≥ 0.20 cross-segment recall EM (test, both seeds), gated on A's same-segment EM ≥ 0.50 | confirmatory | **not supported** (gate passed: A same-segment EM 1.00/0.99; cross-segment EM at chance for all; [gpu1_results.md](../reports/gpu1_results.md)) |
| G2 | GPU1: C's test CE ≤ A + 0.03 nats | confirmatory | **supported**: C 2.243 ± 0.003 vs A 2.371 ± 0.001 |
| G3 | GPU1: C ≥ B on recall EM and CE | exploratory | supported on CE (both seeds); untestable on recall |
