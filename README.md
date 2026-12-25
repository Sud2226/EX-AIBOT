# NOVARQ RIM-1: Recursive Intelligence Model with Adaptive Recurrent Memory

An independently implemented and independently trained small language-model research prototype.

* **System A, the NOVARQ foundation model.** A decoder-only transformer trained from random
  initialisation. It has a bounded, trainable recurrent memory that carries information across
  64-token segments of a document. It uses its own BPE tokenizer and its own data pipeline,
  pretraining engine, checkpointing, evaluation lab and inference CLI.
* **System B, NOVARQ RESEARCH ENGINE-1.** A separate, rule-based experiment engine. It reads
  evaluation records, diagnoses weaknesses, proposes falsifiable one-variable changes, trains
  candidates in an isolated sandbox and recommends or rejects them against pre-registered
  criteria. Promotion requires interactive founder approval.

No pretrained weights are loaded anywhere. No third-party model is used as, or behind, the
NOVARQ model.

> **Status: research prototype (RIM-0 scale, about 2M parameters, trained on CPU).** Read
> [`docs/16_known_limitations.md`](docs/16_known_limitations.md) and the final report
> [`research/reports/final_report.md`](research/reports/final_report.md) before relying on any
> result.

## Quick start

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu      # or a CUDA build
pip install -e ".[dev]"

# 1. data + NOVARQ TOKENIZER-1 (pinned TinyStories revision, sha256-verified; about 1 minute)
python scripts/prepare_data.py

# 2. train (resumes automatically from the last valid checkpoint)
python scripts/train.py --config configs/rim0_rim.json

# 3. evaluate (validation = model selection; test = final confirmatory evaluation only)
python scripts/evaluate.py --run artifacts/runs/rim0-rim-s1234 --split val

# 4. chat with the checkpoint you trained
python -m novarq.chat --checkpoint artifacts/runs/rim0-rim-s1234

# 5. research engine: dry run, then a bounded execution
python scripts/research_cycle.py --parent rim0-rim-s1234 --baseline rim0-baseline-s1234
python scripts/research_cycle.py --parent rim0-rim-s1234 --baseline rim0-baseline-s1234 --execute
```

Smoke test (seconds): `python scripts/prepare_data.py --smoke --out artifacts/data/smoke --tokenizer
artifacts/tokenizer/smoke --vocab-size 1024 && python scripts/train.py --config configs/smoke_rim.json`.

Free-GPU notebooks: `notebooks/kaggle/`, `notebooks/colab/` (see `docs/08_gpu_execution_guide.md`).

## Repository map

| path | contents |
|---|---|
| `src/novarq/architecture/` | transformer blocks, adaptive recurrent memory, ACT, model factory, size and memory estimator |
| `src/novarq/tokenizer/` | NOVARQ TOKENIZER-1 (byte-level BPE, fixed special-token ids, hash-locked) |
| `src/novarq/data/` | allow-listed sources, cleaning, dedup, sensitive filter, manifests, synthetic tasks, datasets |
| `src/novarq/training/` | trainer, atomic checkpoints, hardware detection, notebook runtime helpers |
| `src/novarq/evaluation/` | evaluation lab (LM, memory, reasoning, stability, efficiency), statistics |
| `src/novarq/recursive_engine/` | research engine stages, promotion requests and approval |
| `src/novarq/registry/` | SQLite experiment registry |
| `src/novarq/safety/` | engine policy (allow-list, quotas, sandbox), hash-chained audit log |
| `src/novarq/inference/`, `src/novarq/chat.py` | inference engine with per-session memory; `python -m novarq.chat` |
| `configs/` | experiment configs (matched comparison, ablations, seeds, smoke) |
| `docs/` | 17 documents: proposal, literature review, ADRs, math spec, guides, model card, limitations, paper draft |
| `research/` | literature references, hypotheses, reports |
| `experiments/` | result tables, research-engine cycle records, registry export |
| `model_registry/` | production registry (written only by founder approval) |
| `tests/` | unit, integration (incl. fault injection), regression, end-to-end |
| `notebooks/` | Kaggle, Colab, data-prep, evaluation, resumption notebooks |

## Quality gates

`ruff format --check`, `ruff check`, `mypy --strict`, `bandit`, `pip-audit`, config validation,
and `pytest` (unit, regression, integration, e2e). All run in GitHub Actions on CPU
(`.github/workflows/ci.yml`).

## Budget

Total expenditure: **₹0** (CPU container plus free notebooks). There is no automated purchasing
anywhere in the code. Paid compute requires written founder approval.
