# Originality assessment: NOVARQ RIM-1

The categories follow the directive. A component is listed under the *weakest* category that
honestly applies.

## Established algorithms (used as-is)

* Decoder-only causal transformer, pre-LayerNorm, GELU MLP, tied embeddings, learned absolute
  positions (Vaswani et al. 2017; Xiong et al. 2020; Press & Wolf 2016).
* AdamW, cosine learning-rate schedule with warm-up, gradient clipping, mixed precision.
* Byte-level BPE tokenisation (Sennrich et al. 2016; GPT-2 byte alphabet), trained with the
  HuggingFace `tokenizers` BPE trainer.
* Softmax attention read over a slot memory: one-step associative retrieval (Ramsauer et al.
  2020; Sukhbaatar et al. 2015).
* ACT halting with ponder cost (Graves 2016; Dehghani et al. 2018).
* Percentile and paired bootstrap, exact McNemar test.

## Modified existing approaches

* **Segment-level recurrent memory trained with BPTT across segments.** This is the core idea of
  the Recurrent Memory Transformer (Bulatov et al. 2022). We replace RMT's in-sequence memory
  tokens with separate read and write cross-attention operators.
* **Write operator:** slots attend over the segment's tokens to form candidates (the pooling
  pattern of Slot Attention, Locatello et al. 2020), then a GRU-style per-dimension convex gate
  (Cho et al. 2014) updates the memory. Adding tanh bounding gives a provable ‖M‖∞ ≤ 1.
* **Read fusion:** a per-dimension sigmoid gate on retrieved content, in the spirit of Flamingo's
  gated cross-attention (Alayrac et al. 2022). Ours is input-dependent rather than a learned
  scalar.

## New combinations (to our knowledge; not claimed as novel algorithms)

* The specific package of bounded slot memory, padding-aware writes, mid-depth read and optional
  ACT over a shared block, in one segment-recurrent decoder. Similar combinations may exist in
  the literature; we did not run an exhaustive search and do not claim priority.

## Independently proposed mechanisms

* None that we can defend as new at the algorithm level. The directive asks us not to rename
  existing mechanisms, so we do not.

## Experimentally demonstrated contributions (RIM-0 scale, this repository)

* See `research/reports/final_report.md`, section 3. Only results listed there as *demonstrated*
  count, at the stated scale and with the stated statistical caveats.

## Engineering contributions (not scientific novelty)

* A fully reproducible pipeline from pinned data to checkpoint, including bit-exact resume.
* Pre-registered evaluation with held-out-entity synthetic suites.
* A human-gated, rule-based research engine with sandboxing and a hash-chained audit trail.
