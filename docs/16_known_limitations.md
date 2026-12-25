# 16. Known limitations

## Scale and compute

* RIM-0 is about 2M parameters and was trained for 2,000 steps (about 8M tokens, roughly 4 tokens
  per parameter, which is under-trained by Chinchilla standards) on a 4-core CPU. Results may not
  transfer to RIM-1 (5–20M) or larger models.
* Only two seeds per principal model, so seed variance is only roughly characterised.
* GPU notebooks were executed on CPU only. They have not yet been run on a real Kaggle or Colab
  GPU.

## Memory mechanism

* The training memory horizon is 4 segments (256 tokens). Documents longer than that reset memory
  every 4 segments. Inference can carry memory indefinitely, but this was never trained or
  evaluated beyond 4 segments.
* Full BPTT over 4 segments. Longer horizons would need truncated BPTT, which is not implemented.
* Memory models process segments sequentially, so forward throughput is lower than the batched
  baseline (measured in the efficiency section of each report).
* The design is a recombination of established ideas (RMT-style recurrence, slot-attention
  writes, gated cross-attention reads). See the originality assessment.

## Evaluation

* Recall and reasoning tasks are synthetic and template-based. They measure a narrow capability
  (copying a 3-digit code across segments) and say nothing about general reasoning.
* Teacher-forced exact match is used instead of free generation.
* TinyStories is simple, synthetic (GPT-generated) English. Perplexities are not comparable with
  results on other corpora or tokenizers.
* The reasoning interface asked for in the directive (task decomposition, verification,
  confidence) is **not implemented**. The model is far too small for it to be meaningful. Only
  next-token generation with sampling controls exists.

## Measurement

* Efficiency metrics inside per-run evaluation reports were measured while other jobs shared the
  CPU and are unreliable. Use `experiments/results/efficiency_cpu.json` (controlled benchmark).
* Language-modelling comparisons rest on 2 seeds per model and one dataset.

## Engineering

* CUDA training is not bit-reproducible. CPU training is, on the same machine and build.
* The promotion approval guard is process-level, not cryptographic authentication.
* `torch.load(weights_only=False)` is used for our own hash-verified checkpoints. Never point it
  at untrusted files.
* Adaptive computation is implemented, but has only one ablation run behind it.
