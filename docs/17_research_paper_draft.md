# Bounded Recurrent Slot Memory for Small Segment-Window Language Models: A Matched, Pre-registered Study at 2M Parameters

*Draft, NOVARQ Intelligence Laboratory, 2026-12-25. Not peer reviewed.*

## Abstract

We study whether a bounded, trainable slot memory carried between 64-token segments helps very
small decoder-only language models. Three models are trained from scratch with matched
parameters (2.03–2.04M, within 0.7%), data, token budget (8.2M positions) and schedule on
TinyStories plus synthetic recall and reasoning documents: a 5-block transformer baseline, a
4-block model that reads memory after its last block, and a 4-block model that reads memory at
mid-depth (RIM-1). On an independent test split, RIM-1 lowers cross-entropy from
2.948 ± 0.002 to 2.890 ± 0.001 nats (2 seeds). The improvement is concentrated in segments that
have preceding context (−0.093 nats) rather than the first segment (−0.011). The pre-registered
primary hypothesis, that memory enables cross-segment fact recall, could not be tested
meaningfully. All models, including a same-segment control and a full-context reference, stayed
at chance. A separate diagnostic shows that the task becomes learnable abruptly after about 40k
recall examples, far more than the budget provided. A rule-based, human-gated research engine
correctly diagnosed the unlearned skill, tested one fix in a sandbox and rejected it under
pre-registered criteria.

## 1 Introduction

Segment-level recurrence (Transformer-XL, arXiv:1901.02860; Recurrent Memory Transformer,
arXiv:2207.06881) extends the effective context of fixed-window transformers. Most evaluations
use models of 10^8 parameters or more. We ask whether the effect is visible at about 2M
parameters on CPU-scale budgets, using strictly matched baselines and a pre-registered protocol.

## 2 Method

**Model.** A pre-LN decoder with a 64-token window. Memory M ∈ [−1,1]^{16×128}. The read is
softmax attention from LN(H) to the memory, with a per-dimension sigmoid fusion gate,
Z = LN(H + G ⊙ R W_o). The write: slots attend over the segment's final states to form
U = tanh(P V), then a gated convex update M ← (1−g)M + gU (bounded by construction). Memory resets
at document boundaries, and we use full BPTT over 4 segments. Full specification: doc 04.

**Data.** TinyStories (CDLA-Sharing-1.0) with a pinned revision. The test set is the official
validation file, deduplicated against training. The training mixture adds 25% synthetic
recall documents (fact in segment 0, question in segment 1–3; single, multi, overwrite and
same-segment variants) and 10% reasoning documents. Test suites use held-out entity
combinations.

**Protocol.** Pre-registered in `docs/10_evaluation_methodology.md`, committed before any
evaluation. Two seeds per model; paired bootstrap and McNemar tests for item-level outcomes.

## 3 Results

| model | params | test CE (2 seeds) | CE segment 0 | CE segments 1–3 | recall EM |
|---|---|---|---|---|---|
| Baseline (5 blocks) | 2.04M | 2.948 ± 0.002 | 2.502 | 3.228 | ≈ chance |
| Memory, last-layer read | 2.03M | 2.910 ± 0.010 | 2.501 | 3.162 | ≈ chance |
| **RIM-1, mid-depth read** | 2.03M | **2.890 ± 0.001** | 2.490 | 3.135 | ≈ chance |
| Full-context reference (1 seed) | 2.07M | 2.925 | 2.571 | 3.147 | chance |

Single-seed ablations: removing the fusion gate gave 2.874 (better). ACT gave 2.886, but its
halting collapsed to about 1.16 iterations. A forward-throughput cost of 8–20% was measured on an
idle CPU.

## 4 Discussion

The language-modelling gain appears where memory has something to carry: later segments of the
same document. This supports the claim that the memory transmits useful context, at least in
aggregate. Because recall stayed at chance even without any memory requirement, we cannot say
whether the memory stores *specific facts*. Our own diagnostic suggests the answer needs about
5× more retrieval supervision. The fusion gate, the mechanism closest to the directive's design,
did not help.

## 5 Limitations

One small, synthetic, simple-English corpus. Two seeds. CPU-scale budgets (under-trained relative
to Chinchilla). Teacher-forced evaluation. A 4-segment training horizon. No comparison with SSMs.
See doc 16.

## 6 Conclusion

At 2M parameters, a bounded recurrent slot memory read at mid-depth gives a small but very
consistent language-modelling improvement over a parameter-matched baseline. Its value for
explicit long-range recall remains an open, testable question for the next, GPU-scale iteration.

## References

Every arXiv identifier cited is listed and verified in
`research/literature_review/verified_references.tsv`. See also doc 02.
