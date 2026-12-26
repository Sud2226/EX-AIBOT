# 15. Model card: NOVARQ RIM-0 (RIM-1 architecture at RIM-0 size)

| field | value |
|---|---|
| model | `novarq-rim0` (run `rim0-rim-s1234`; repeat `rim0-rim-s2025`) |
| version | 0.1.0, **experimental research checkpoint, not promoted to production** |
| architecture | decoder-only transformer, 4 blocks, d_model 128, 4 heads, d_ff 512, 64-token window, adaptive recurrent memory (K = 16 slots × 128) read after block 2, written after each segment |
| parameters | 2,028,544 (all randomly initialised, no pretrained weights) |
| tokenizer | NOVARQ TOKENIZER-1, byte-level BPE, 8,192 tokens, sha256 `9b08e46d…0a42` |
| training data | `novarq-tinystories-v1`: TinyStories (CDLA-Sharing-1.0, GPT-3.5/4-generated children's stories) plus 25% synthetic recall and 10% synthetic reasoning documents |
| training | 2,000 steps × 16 × 256 tokens: 8.19M token positions, 6.57M non-padding tokens; AdamW, lr 3e-3 cosine to 3e-4; CPU, 2 threads, about 27–33 min |
| hardware | 4-core x86_64 CPU, no GPU; cost ₹0 |

## Evaluation (test split, independent; mean of 2 seeds)

| metric | RIM-0 | matched baseline |
|---|---|---|
| cross-entropy (nats/token) | 2.890 ± 0.001 | 2.948 ± 0.002 |
| perplexity | 18.0 | 19.1 |
| CE on segments 1–3 (memory can help) | 3.135 | 3.228 |
| cross-segment recall exact match | 0.001 (chance) | 0.001 (chance) |
| one-digit arithmetic answer-token accuracy | 0.23–0.30 | 0.31–0.32 |
| three-person ordering | 1.00 | 1.00 |

## Intended use

Research into segment-level memory at small scale. **Not** suitable for any user-facing,
factual, advisory, medical, legal or financial use. It writes simple children's-story English and
nothing else reliably.

## Limitations and risks

* Tiny and under-trained. Outputs are often incoherent beyond a few sentences.
* It does not reliably recall facts, even within its own window (exact match at chance).
* Training text is synthetic (LLM-generated), and stylistic biases of the generator are inherited.
* There is no safety tuning, so it can produce arbitrary text.
* See `docs/16_known_limitations.md`.

## How to run

`python -m novarq.chat --checkpoint artifacts/runs/rim0-rim-s1234`. The CLI labels the checkpoint
as experimental.
