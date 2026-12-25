# 1. NOVARQ RIM-1 research proposal

## Problem

Small language models trained on free hardware must use short attention windows. Here every
model sees 64 tokens at a time. Anything earlier in the same document is invisible. The question
is whether a **bounded, trainable recurrent memory** carried from one segment to the next can
recover useful earlier information without adding meaningful parameters or compute.

## Research questions

1. **RQ1 (utility):** Does adaptive recurrent memory let a 64-token-window model answer
   questions about facts stated 1–3 segments earlier, which a matched baseline cannot do?
2. **RQ2 (cost):** Does it change ordinary language-modelling quality at matched parameters
   and tokens?
3. **RQ3 (design):** Where should memory be read (mid-depth vs last layer)? Does the fusion gate
   matter? Does capacity K matter? Does bounded adaptive computation help?
4. **RQ4 (process):** Can a rule-based, human-gated research engine find a measured weakness,
   propose a falsifiable change, run it in isolation and correctly accept or reject it?

## Approach

* Three models trained from random initialisation with the same tokenizer, data, token budget
  and parameter count (±1%): A = baseline transformer, B = memory read at the last layer,
  C = NOVARQ RIM-1 (memory read at mid-depth). Also a full-context reference and ablations.
* A data mixture of TinyStories plus synthetic recall and reasoning documents. The test sets use
  held-out entities and held-out text.
* Pre-registered metrics, a paired statistical comparison, two seeds, and an independent test
  split used once.

## Scope and budget

RIM-0 scale (about 2M parameters, about 8M training tokens per run). This runs on CPU in about
30 minutes, at a cost of ₹0. Scaling to RIM-1 (5–20M) on free Kaggle/Colab GPUs is the next step
and needs no money. Any paid compute needs founder approval.

## Success and failure criteria

See `docs/10_evaluation_methodology.md` (pre-registered). Failure to confirm H1 is a valid
outcome and will be reported as such.

## What would *not* count as success

A chatbot demo, a claim of general intelligence, beating frontier models, or a result obtained by
tuning on the test split.
