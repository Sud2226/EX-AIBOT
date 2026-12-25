# 3. Architecture decision records

## ADR-001 Repository layout: one installable package plus research folders

* **Context:** the directive proposes about 15 top-level code folders (`architecture/`,
  `tokenizer/`, `training/`, …) and requires `python -m novarq.chat`.
* **Decision:** all executable code lives in one installable package, `src/novarq/`, whose
  sub-packages mirror the directive's folders. Non-code material keeps the directive's top-level
  folders (`research/`, `experiments/`, `model_registry/`, `notebooks/`, `docs/`, `configs/`,
  `tests/{unit,integration,regression,e2e}`, `scripts/`, `safety/policies`).
* **Mapping:** directive → package
  `architecture/*` → `novarq.architecture` · `tokenizer/*` → `novarq.tokenizer` ·
  `datasets/*` → `novarq.data` (renamed to avoid clashing with the HuggingFace `datasets`
  package) · `training/*` → `novarq.training` · `evaluation/*` → `novarq.evaluation` ·
  `recursive_engine/*` → `novarq.recursive_engine` · `model_registry` → `novarq.registry` +
  `model_registry/` (production manifests) · `api/inference` → `novarq.inference` +
  `novarq.chat` · `safety/*` → `novarq.safety` + `safety/policies`.
* **Consequence:** `pip install -e .` gives one import root, and tests import the same code that
  the notebooks run.

## ADR-002 One segmented decoder class for Models A, B and C

* **Decision:** `SegmentedLanguageModel` implements all three. Memory and ACT are optional
  sub-modules chosen by the config. The baseline batches segments as (B·S, L). Memory models loop
  over segments.
* **Why:** identical embeddings, blocks, head and initialisation, so the comparison isolates the
  memory mechanism. A bug in shared code affects all models equally rather than biasing one.

## ADR-003 Attention window = segment length (64) for every model

* **Decision:** the baseline sees only its own 64-token segment. This is the context-limited
  condition that the memory is meant to overcome. A full-context baseline (window 256) is trained
  as a *reference*, not a competitor.

## ADR-004 Memory = cross-attention read + slot-attention write + GRU-style gate, bounded by tanh

* **Alternatives considered:** Transformer-XL cache (unbounded per-layer growth, no gradient);
  RMT memory tokens (adds memory to the attention sequence); linear-attention fast weights
  (O(D²) state); NTM addressing (unstable training).
* **Decision:** the directive's read equations, plus a write in which slots attend over the
  segment's final states and a gated convex update keeps the memory in [−1, 1]. See
  `docs/04_mathematical_specification.md`.
* **Consequence:** fixed state of K × D floats per sequence; full BPTT across 4 segments.

## ADR-005 Read depth differs between Model B and Model C

* **Decision:** Model B reads after the last block (as in the directive's equations). Model C
  (RIM-1) reads after block 2 of 4, so two blocks can process what was retrieved.
* **Status:** a hypothesis (H3), tested by direct comparison.

## ADR-006 Adaptive computation is off by default

* **Decision:** ACT is implemented and tested but enabled only in the `rim_act` ablation. It
  would become default only if the ablation shows a benefit at matched parameters.

## ADR-007 Tokenizer: byte-level BPE with individual digits via HuggingFace `tokenizers` (<1.0)

* **Why:** byte-level means no unknown characters. Individual digits make the synthetic codes
  exactly three tokens. The library is open-source and well tested; only the training algorithm
  is borrowed, and the vocabulary is trained from scratch on our training split.
* **Pin:** `tokenizers>=0.20,<1.0`, because version 1.0 removed the `trainers` API we use.
* **Guard:** the tokenizer file's SHA-256 is stored in metadata and in every checkpoint. Any
  change to token ids is refused at load time.

## ADR-008 JSON configs and an SQLite registry

* **Why:** both are in the standard library, need no server and are diff-friendly. Every run's
  full config is stored in the registry, so every run can be re-created exactly.

## ADR-009 The research engine is rule-based and needs no LLM

* **Decision:** diagnostics are threshold rules, and hypotheses come from fixed templates mapped
  to one-variable changes on an allow-list. Experiments run in subprocesses with sanitised
  environments inside a sandbox directory. Promotion requires a separate interactive human
  command.
