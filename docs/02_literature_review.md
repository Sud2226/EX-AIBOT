# 2. Literature review

Scope: the mechanisms named in the NOVARQ directive, what each established approach does, its
known limitations, and how it bears on NOVARQ RIM-1. Every arXiv identifier below was checked
against the arXiv API on 2026-12-25 (`research/literature_review/verified_references.tsv`).
Papers not on arXiv are cited by venue. Nothing here was invented to fill a gap; where we are
unsure of a detail we say so.

## 2.1 Transformers and context limits

* **Transformer** — Vaswani et al. 2017, *Attention Is All You Need*, arXiv:1706.03762.
  Self-attention gives every token direct access to every earlier token in the window. Cost is
  quadratic in window length, so small models on free hardware use short windows (here 64 tokens
  per segment). **Limitation:** nothing outside the window can be used.
* **Pre-LayerNorm** — Xiong et al. 2020, arXiv:2002.04745. Pre-norm blocks train stably without
  long warm-up; we use them in all models. **Layer Normalization** — Ba et al. 2016,
  arXiv:1607.06450. **Tied embeddings** — Press & Wolf 2016, arXiv:1608.05859.
* **AdamW** — Loshchilov & Hutter 2017, arXiv:1711.05101 (our optimiser).
* **Scaling laws** — Kaplan et al. 2020, arXiv:2001.08361; Hoffmann et al. 2022 (Chinchilla),
  arXiv:2203.15556. Compute-optimal training uses roughly 20 tokens per parameter. Our 2M-parameter
  runs see about 8M tokens (about 4 tokens per parameter), so they are **under-trained relative
  to Chinchilla**. All models get the same budget, which keeps the comparison fair, but absolute
  quality is limited.
* **Induction heads** — Olsson et al. 2022, arXiv:2209.11895. Explains how transformers copy
  earlier tokens in context. This is relevant because our recall task is a copy-from-earlier task.

## 2.2 Recurrence and segment-level memory (the closest prior work)

* **LSTM** — Hochreiter & Schmidhuber 1997, *Neural Computation* 9(8). **GRU** — Cho et al.
  2014, arXiv:1406.1078. Gated recurrent state updates; our write gate is GRU-like in form.
* **Transformer-XL** — Dai et al. 2019, arXiv:1901.02860. Caches the previous segment's hidden
  states (stop-gradient) and attends to them. Memory grows with the cache length and the gradient
  does not flow through it.
* **Compressive Transformer** — Rae et al. 2019, arXiv:1911.05507. Compresses old memories into a
  second, coarser memory.
* **Recurrent Memory Transformer (RMT)** — Bulatov, Kuratov & Burtsev 2022, arXiv:2207.06881.
  Adds memory tokens to each segment; their output states become the next segment's memory, and
  the model is trained with backpropagation through time across segments. **NOVARQ's memory is
  closest to RMT.** The difference is mechanical rather than conceptual: we use separate
  cross-attention read and write operators with explicit gates instead of in-sequence memory
  tokens.
* **AutoCompressors** — Chevalier et al. 2023, arXiv:2305.14788. Summary vectors produced per
  segment and accumulated.
* **Memorizing Transformers** — Wu et al. 2022, arXiv:2203.08913. kNN retrieval over a large
  non-differentiable cache of past (key, value) pairs.
* **Infini-attention** — Munkhdalai et al. 2024, arXiv:2404.07143. Compressive linear-attention
  memory per layer combined with local attention.
* **Titans** — Behrouz et al. 2024, arXiv:2501.00663. A neural long-term memory updated at test
  time by a surprise-driven gradient rule.
* **BABILong** — Kuratov et al. 2024, arXiv:2406.10149. Long-context "needle" benchmark built by
  hiding facts in filler text. Our synthetic recall suite uses the same idea at a tiny scale.

**Limitations seen across this line of work:** BPTT over many segments is memory-hungry; models
can learn to ignore memory if the training data rarely requires it; fixed-size memories must
trade capacity against interference; evaluations often rely on synthetic tasks.

## 2.3 Memory-augmented neural networks and associative memory

* **Neural Turing Machines** — Graves, Wayne & Danihelka 2014, arXiv:1410.5401; **Differentiable
  Neural Computer** — Graves et al. 2016, *Nature* 538:471–476. Content- and location-based
  addressing of an external matrix with erase/add writes. Powerful but notoriously hard to train.
* **Memory Networks** — Weston, Chopra & Bordes 2014, arXiv:1410.3916; **End-to-End Memory
  Networks** — Sukhbaatar et al. 2015, arXiv:1503.08895. Soft attention over stored memories.
* **MANN one-shot learning** — Santoro et al. 2016, arXiv:1605.06065.
* **Modern Hopfield networks** — Ramsauer et al. 2020, arXiv:2008.02217. Shows that softmax
  attention is the update rule of a continuous associative memory. Our read operation is exactly
  such a one-step associative retrieval over K slots.
* **Linear attention / fast weights** — Katharopoulos et al. 2020, arXiv:2006.16236; Schlag, Irie
  & Schmidhuber 2021, arXiv:2102.11174. Recurrent outer-product memories, an alternative write
  rule we did not test.
* **Slot Attention** — Locatello et al. 2020, arXiv:2006.15055. Slots compete via attention over
  inputs. Our write step (slots query the segment's tokens) uses the same pooling pattern.
* **Gated cross-attention** — Flamingo, Alayrac et al. 2022, arXiv:2204.14198, uses learned gates
  on cross-attention into a frozen LM. Our fusion gate G_s is a per-dimension variant of this idea.

## 2.4 State space models

* **S4** — Gu, Goel & Ré 2021, arXiv:2111.00396; **Mamba** — Gu & Dao 2023, arXiv:2312.00752.
  Linear-time recurrent sequence mixing with a fixed-size state. They are a credible alternative
  to attention plus memory. **Not implemented here:** it is out of scope for RIM-1 and is listed
  as a recommended baseline for RIM-2.

## 2.5 Adaptive computation and recurrent depth

* **ACT** — Graves 2016, arXiv:1603.08983. Learned halting with a ponder cost.
* **Universal Transformers** — Dehghani et al. 2018, arXiv:1807.03819. Shared-weight depth
  recurrence with ACT.
* **PonderNet** — Banino et al. 2021, arXiv:2107.05407. Probabilistic halting with a KL prior.
* **Recurrent depth for latent reasoning** — Geiping et al. 2025, arXiv:2502.05171. Test-time
  compute scaling by iterating a recurrent block.

**Limitations:** halting can collapse to always-minimum or always-maximum iterations, and gains
are mainly reported on algorithmic tasks or at large scale. Our ACT component is therefore
optional and is evaluated as an ablation.

## 2.6 Mixture of Experts

* Shazeer et al. 2017, arXiv:1701.06538; Fedus et al. 2021 (Switch), arXiv:2101.03961. These raise
  parameter count at constant FLOPs. **Not used:** at 2M parameters, routing overhead and load
  balancing outweigh any benefit, and MoE would break parameter matching.

## 2.7 Meta-learning, continual learning, learned optimisation

* **MAML** — Finn et al. 2017, arXiv:1703.03400. **EWC** — Kirkpatrick et al. 2017,
  arXiv:1612.00796. **Learned optimisers** — Andrychowicz et al. 2016, arXiv:1606.04474.
  These are relevant to the "recursive improvement" theme in principle. In practice, our research
  engine does *not* meta-learn: it runs controlled, human-gated configuration experiments, which
  is closer to classical hyperparameter or architecture search.

## 2.8 Retrieval augmentation

* **RAG** — Lewis et al. 2020, arXiv:2005.11401; **RETRO** — Borgeaud et al. 2021,
  arXiv:2112.04426. These retrieve from an external corpus. NOVARQ's memory is different: it is a
  parametric, per-document recurrent state, with no external index.

## 2.9 Neural architecture search

* Zoph & Le 2016, arXiv:1611.01578; **DARTS** — Liu et al. 2018, arXiv:1806.09055. Our research
  engine is a deliberately tiny, rule-based relative: one-variable changes from an allow-list,
  evaluated against pre-registered criteria.

## 2.10 Data and tokenisation

* **TinyStories** — Eldan & Li 2023, arXiv:2305.07759. Small models can learn fluent simple
  English from it.
* **WikiText** — Merity et al. 2016, arXiv:1609.07843 (considered; not used in v1, see the data
  governance report).
* **BPE** — Sennrich et al. 2016, arXiv:1508.07909; **Unigram LM** — Kudo 2018, arXiv:1804.10959.

## 2.11 Implications for NOVARQ RIM-1

1. The adaptive-memory idea is **not new as a concept**. RMT, Transformer-XL, the Compressive
   Transformer and Infini-attention all carry information across segments. Our contribution can
   only be a specific, well-tested combination plus honest measurement.
2. The fair baseline is a **parameter-matched transformer with the same window**. A full-context
   transformer is a useful *reference* (upper bound) but not a matched competitor.
3. Synthetic long-range recall tasks are necessary because TinyStories documents are short (about
   215 tokens). Natural text alone rarely needs memory beyond 64 tokens.
4. Adaptive computation should only be kept if an ablation shows it helps at matched parameters.
