# NOVARQ RIM-1: final report for iteration 1 (RIM-0 scale)

> **Update 2026-12-26:** GPU iteration 1 (12× budget on a Kaggle T4) is reported in
> [`gpu1_results.md`](gpu1_results.md). Recall was learned within a segment but stayed at chance
> across segments (G1 not supported). The LM gain of memory grew to −0.13 nats (G2 supported).

Date: 2026-12-25. Code: branch `claude/project-thread-kdiz38`. All numbers below come from the
committed result files: `experiments/results/rim0_comparison_{val,test}.md|json`,
`experiments/results/cyc20261225211402.json`, `experiments/results/efficiency_cpu.json`,
`experiments/results/registry_export.json` and `experiments/reports/logs/*`.

Each claim is labelled **[demonstrated]** (measured here, at this scale), **[exploratory]**
(single seed or post-hoc), or **[not verified]**.

## 1. What was actually built

* **NOVARQ foundation model code** (`src/novarq/architecture`). One segmented decoder implements
  Model A (baseline), Model B (memory read after the last block) and Model C (RIM-1: memory read
  after block 2). It includes a bounded adaptive recurrent memory with a mathematically specified
  write rule (doc 04) and optional bounded ACT.
* **NOVARQ TOKENIZER-1**: byte-level BPE, 8,192 tokens, trained on our training split only and
  hash-locked.
* **Data pipeline** with pinned sources, SHA-256 verification, cleaning, language and
  sensitive-data filters, cross-source dedup, deterministic splits and a manifest.
* **Pretraining engine**: AdamW, cosine schedule, clipping, accumulation, AMP on CUDA, NaN, Inf,
  explosion and OOM detection, atomic validated rotating checkpoints, and bit-exact resume.
* **Evaluation lab**: language modelling, a held-out-entity synthetic memory suite (single,
  multi, overwrite, same-segment control), small reasoning tasks, stability checks (causality,
  streaming equivalence, memory bound, batch isolation) and efficiency.
* **Research engine** (observe → … → recommend) with an SQLite experiment registry, sandboxing,
  a policy allow-list, quotas, a hash-chained audit log, and human-only promotion.
* **Inference engine and `python -m novarq.chat`**: per-session memory, reset, temperature,
  top-k and top-p, compatibility checks, and experimental labelling.
* **Quality**: 106 automated tests (unit, integration including fault injection, regression,
  e2e), ruff, mypy `--strict`, bandit, pip-audit, a config validator and a GitHub Actions CPU CI.
* **Notebooks** for Kaggle, Colab, data prep, evaluation and resumption. Generated from one
  script; the Kaggle flow was executed from a fresh clone on CPU in smoke mode.
* **Documentation**: the 17 documents in `docs/`.

## 2. Selected architecture

**Model C (NOVARQ RIM-1 at RIM-0 size):** 4 pre-norm blocks (d = 128, 4 heads, d_ff = 512),
64-token window, K = 16 memory slots read after block 2 with a per-dimension fusion gate, and a
slot-attention write with a tanh-bounded GRU-style gate after every segment. ACT is off.
2,028,544 parameters.

## 3. What is scientifically original

Nothing at the algorithm level. The memory is a recombination of RMT-style segment recurrence,
slot-attention pooling, GRU-style gating and gated cross-attention. See
`research/reports/originality_assessment.md`.

**Demonstrated contributions (at RIM-0 scale, not claimed as novel algorithms):**

* **[demonstrated, 2 seeds]** At matched parameters (−0.7%), tokens, data and schedule, RIM-1
  lowers held-out test cross-entropy from 2.948 ± 0.002 to 2.890 ± 0.001 nats (perplexity
  19.1 → 18.0). The gain is concentrated in segments 1–3 (3.228 → 3.135, −0.093 nats), where
  earlier context exists; segment 0 improves by only −0.011.
* **[demonstrated, 2 seeds]** Reading memory at mid-depth (C) beats reading after the last block
  (B): 2.890 ± 0.001 vs 2.910 ± 0.010.

## 4. Components that use established techniques

Everything listed in the "established" and "modified" sections of the originality assessment:
transformer blocks, AdamW, BPE, attention-based memory read, ACT, bootstrap statistics.

## 5. Parameter count

| model | parameters |
|---|---|
| A baseline (5 blocks) | 2,042,624 |
| B memory (4 blocks + memory) | 2,028,544 |
| C RIM-1 (4 blocks + memory, mid read) | 2,028,544 |
| C + ACT (3 blocks + memory + shared ACT block) | 2,028,929 |
| C without fusion gate | 1,995,648 |
| A full-context reference (256-token window) | 2,067,200 |

## 6. Tokenizer

NOVARQ TOKENIZER-1, byte-level BPE with individual digits, **8,192** tokens, special ids
pad 0 / unk 1 / bos 2 / eos 3 / doc 4, sha256 `9b08e46d1faf0070…0a42`.

## 7. Training dataset and licence

`novarq-tinystories-v1`: TinyStories (Eldan & Li 2023, arXiv:2305.07759), **CDLA-Sharing-1.0**,
HF revision `f54c09fd…`. Train/val = first 40 MiB of `TinyStories-train.txt` (44,063 / 2,377
documents). Test = the official `TinyStories-valid.txt` (21,887 documents after dedup against
training). The mixture adds 25% synthetic recall documents and 10% synthetic reasoning documents.

## 8. Training tokens

Per run: 2,000 steps × 16 samples × 256 positions = **8.19M token positions**, of which
**6.57M are non-padding tokens** (7.20M for the recall-50% runs). Every model in a comparison sees
the identical sample sequence.

## 9. Training duration

22–39 minutes per run on CPU (2 threads, two runs in parallel). Total for the 11 RIM-0 runs (10 manual
plus 1 research-engine candidate; smoke runs excluded) is about **5.7 hours** of wall-clock training. Per-run
durations are in the registry export.

## 10. Hardware

4-core x86_64 CPU, 15.7 GB RAM, **no GPU**. PyTorch 2.16.0+cpu, Python 3.13.

## 11. Actual expenditure

**₹0.** No paid compute, no API keys, no purchases.

## 12. Training and validation loss (final step, seed 1234 / 2025)

| model | train loss (last batch) | val loss | test CE |
|---|---|---|---|
| A baseline | 2.383 / 2.807 | 2.482 / 2.548 | 2.947 / 2.949 |
| B memory | 2.341 / 2.763 | 2.460 / 2.515 | 2.917 / 2.903 |
| C RIM-1 | 2.336 / 2.748 | 2.438 / 2.501 | 2.890 / 2.891 |

"Val loss" is the in-training validation on the mixed val set (stories plus synthetic, 16
batches). "Test CE" is stories-only on the independent test split. Last-batch train loss is
noisy and differs between seeds because of the batch, not the model.

## 13. Memory retrieval results

**[demonstrated] negative result.** Cross-segment recall exact match is at chance (≤ 0.003; chance
is 0.001) for **every** model, including the same-segment control (fact and question in one
segment, no memory needed) and the full-context reference. Pre-registered **H1 is therefore not
supported**. More precisely, the test is *uninformative* at this budget: the models never learned
the in-context copying skill itself, so memory could not be tested on it.

**Diagnostic [demonstrated]:** `scripts/diagnostics/within_recall_learnability.py` trains a
2-layer model on recall-only data. Exact match stays at 0.00–0.04 up to 1,000 steps, then jumps
to 0.965 at 1,250 steps and 0.975 at 1,500 steps (batch 32, about 40k recall examples). This
abrupt, induction-head-like transition shows that the task and the pipeline are learnable. The
main runs saw only about 8k recall documents (about 2k same-segment ones), below that threshold.

Memory mechanics (all runs): causality, streaming equivalence (max |Δ| = 0), the memory bound
(‖M‖∞ ≤ 1) and batch isolation all pass. Memory state is 2,048 floats (8 KB) per sequence.

## 14. Baseline comparison (test split, independent)

| model | seeds | CE (mean ± sd) | CE seg 1–3 | cross-seg EM |
|---|---|---|---|---|
| A baseline | 2 | 2.9481 ± 0.0019 | 3.2278 ± 0.0020 | 0.0009 |
| B memory | 2 | 2.9096 ± 0.0099 | 3.1616 ± 0.0112 | 0.0009 |
| **C RIM-1** | 2 | **2.8901 ± 0.0007** | **3.1352 ± 0.0005** | 0.0009 |
| A full-context reference | 1 | 2.9252 | 3.1471 | 0.0000 |

Paired per-seed differences (C − A): −0.0571 and −0.0588 nats. **H2 (C ≤ A + 0.03) is
supported**: C is better, not merely no worse. The difference is about 30× the seed standard
deviation, but n = 2 seeds, so no formal significance test is claimed.

**[exploratory]** RIM-1 also beats the full-attention reference (2.890 vs 2.925). The reference
loses mainly on segment 0 (2.571 vs 2.490), plausibly because its 256 position embeddings each
receive a quarter of the training signal. This is a single seed, and the explanation is not
verified.

## 15. Ablation results (single seed, test CE; exploratory)

| variant | CE | Δ vs C (s1234) | note |
|---|---|---|---|
| C RIM-1 | 2.8896 | – | |
| C without fusion gate | **2.8736** | −0.016 | fewer parameters (−1.6%). The gate does **not** help here; it may hurt |
| C + ACT (3 blocks + shared ACT block) | 2.8855 | −0.004 | halting collapsed to 1.16 mean iterations by step 2,000 (2.0 at init), so it is effectively a fixed extra block |
| B (read after last block) | 2.9166 | +0.027 | H3 direction confirmed on both seeds |
| A + recall share 0.5 | 2.9373 | (vs A: −0.009) | recall still at chance |
| C K = 4 slots | – | – | **not run** (time budget) |

## 16. Recursive improvement experiments

Executed cycle `cyc20261225211402`. The engine read the `rim0-rim-s1234` registry record and
validation report:

* **Observed weaknesses:** `retrieval_skill_not_learned` (same-segment control EM 0.005),
  `weak_arith` (0.47 on validation), `inference_inefficiency`.
* **Hypothesis:** doubling the recall-document share (0.25 → 0.5) at the same step budget makes
  retrieval learnable.
* **Design and execution:** the engine generated a schema- and policy-validated config and
  trained it in `artifacts/research_sandbox` in a sanitised subprocess.
* **Evaluation (paired, same 1,600 validation items):** Δ cross-segment EM −0.002
  [−0.004, 0.000]; LM loss non-regression passed; stability passed.
* **Decision: reject.** The recommendation was to keep the parent. Nothing was promoted.
  `model_registry/production.json` does not exist, because no human approval was given.
* **Correction:** the `inference_inefficiency` diagnosis was a **measurement artifact**.
  Throughput was measured while several jobs shared the 4 CPUs. A controlled sequential
  benchmark (`experiments/results/efficiency_cpu.json`, 4 threads, idle machine) shows memory
  costs only 8–20% forward throughput (baseline 72.7k tok/s, B 66.8k, C 58.5k, C + ACT 53.5k)
  and 3–24% per training step. Efficiency numbers inside the per-run reports must not be used.

## 17. Test execution results

* `pytest tests`: **106 passed** in 189 s (unit, regression, integration including fault
  injection, e2e). JUnit report: `experiments/reports/pytest_junit.xml`.
* ruff format and check: clean. mypy `--strict`: no issues in 36 files. bandit: 0 issues.
  pip-audit: no known vulnerabilities. Config validator: all configs OK.
* Fault-injection coverage: NaN loss, exploding gradients, simulated GPU OOM, truncated and
  corrupt checkpoints, interrupted training (bit-exact resume), missing data, vocab mismatch,
  tampered audit log, tampered tokenizer.
* GitHub Actions CI (`.github/workflows/ci.yml`, Python 3.11, CPU torch) **passed** on commit
  `f1a14b3`. The first two CI runs failed one mypy check (a torch-version typing difference in
  `Block.forward`), which was fixed rather than suppressed.

## 18. Known issues

* Recall and memory claims remain untested at this scale (see 13).
* Per-run efficiency metrics were contaminated by CPU sharing (see 16).
* ACT halting collapses to near-minimum computation.
* The training memory horizon is 4 segments.
* GPU notebooks have not been run on a GPU.
* The research-engine candidate was first recorded with `origin=manual` because the training
  script did not propagate the engine origin. This is fixed in code, and the registry row was
  corrected with a logged `record_correction` event.

## 19. Unimplemented requirements

* **Reasoning interface** (task decomposition, verification, confidence estimation): not
  implemented. It would be meaningless at 2M parameters.
* **K = 4 ablation:** configured but not run.
* **Third seed and confidence intervals on LM differences across seeds:** not done.
* **GPU validation on Kaggle/Colab:** not done (no GPU here). The next command is to open
  `notebooks/kaggle/novarq_train_kaggle.ipynb`, set the GPU accelerator, `BRANCH`, and
  `SMOKE = False`, then run all cells.
* **RIM-1 (5–20M) and RIM-2 tiers:** not trained.
* Dependency scanning covers runtime requirements only (not dev tools).

## 20. Recommendations for the next research iteration

1. **Make retrieval learnable before testing memory on it.** Train on GPU for about 10–20k
   steps, or use a recall-heavy curriculum phase until the same-segment control passes 90%.
   Then rerun H1 with the existing pre-registered protocol.
2. Scale to RIM-1 (d = 256, 6 blocks, about 7M parameters) on a free Kaggle T4, with 3 seeds.
3. Re-test the fusion-gate ablation with 2+ seeds. If the gate still hurts, drop it (simpler is
   better).
4. Replace ACT with a fixed recurrent-depth baseline, or add a PonderNet-style prior to prevent
   halting collapse, or remove ACT.
5. Add Mamba/S4 and Transformer-XL baselines at matched parameters.
6. Give the research engine a controlled, sequential efficiency benchmark as its only source of
   efficiency diagnoses.

## Claims not yet experimentally verified

Memory improves long-range *fact* recall; any benefit beyond 4 segments; any benefit at RIM-1 or
larger scale; any benefit on GPU-trained models; ACT usefulness; any reasoning capability.
