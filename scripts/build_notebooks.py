"""Generate the Kaggle/Colab notebooks from one source of truth (keeps them in sync with the code)."""

from __future__ import annotations

import json
from pathlib import Path

REPO = "https://github.com/Sud2226/EX-AIBOT.git"
BRANCH = "main"


def md(text: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.strip().splitlines(keepends=True),
    }


SETUP = f"""
BRANCH = {BRANCH!r}  # until the NOVARQ pull request is merged use "claude/project-thread-kdiz38"
# Fresh-runtime setup. A public repository needs no token. For a private one, on Kaggle add a GitHub
# token as a *Secret* named GITHUB_TOKEN; on Colab use the key icon (Secrets). Never paste a token into a cell.
import os, subprocess, sys
token = None
try:
    from kaggle_secrets import UserSecretsClient  # Kaggle
    token = UserSecretsClient().get_secret("GITHUB_TOKEN")
except Exception:
    try:
        from google.colab import userdata  # Colab
        token = userdata.get("GITHUB_TOKEN")
    except Exception:
        token = os.environ.get("GITHUB_TOKEN")
url = "{REPO}" if not token else "{REPO}".replace("https://", f"https://x-access-token:{{token}}@")
while os.path.basename(os.getcwd()) == "EX-AIBOT":  # safe to re-run this cell
    os.chdir("..")
if not os.path.isdir("EX-AIBOT"):
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, url, "EX-AIBOT"], check=True)
os.chdir("EX-AIBOT")
# Always use the latest code on BRANCH, even if an older copy was cloned earlier in this session.
subprocess.run(["git", "fetch", "--depth", "1", "origin", BRANCH], check=True)
subprocess.run(["git", "reset", "--hard", "FETCH_HEAD"], check=True)
print(subprocess.run(["git", "log", "--oneline", "-1"], capture_output=True, text=True).stdout)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True)
# A running kernel does not pick up a fresh editable install, so make the package importable now.
src = os.path.abspath("src")
if src not in sys.path:
    sys.path.insert(0, src)
import importlib; importlib.invalidate_caches()
import novarq; print("novarq imported from", os.path.dirname(novarq.__file__))
"""

HARDWARE = """
import json
from novarq.training.hardware import detect_hardware
from novarq.training.runtime import artifacts_root, detect_platform
info = detect_hardware()
print("platform:", detect_platform())
print(json.dumps(info.as_dict(), indent=2))
ART, persistent = artifacts_root()
print("artifacts:", ART, "(persistent)" if persistent else "(NOT persistent - checkpoints will be lost!)")
"""

COLAB_DRIVE = """
# Optional but strongly recommended on Colab: persist checkpoints on Google Drive.
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    print("not running on Colab")
"""

SMOKE = """
SMOKE = True  # True: tiny subset, finishes in a few minutes. False: full RIM-0 data (needs ~1 GB disk).
RUN = "gpu1_rim_s1234"  # config used when SMOKE = False (see configs/gpu1_*.json and configs/rim0_*.json)
"""

PREPARE = """
import subprocess, sys
data_dir = ART / ("data/smoke" if SMOKE else "data/tinystories_v1")
tok_dir = ART / ("tokenizer/smoke" if SMOKE else "tokenizer/novarq-tokenizer-1")
cmd = [sys.executable, "scripts/prepare_data.py", "--out", str(data_dir), "--tokenizer", str(tok_dir), "--raw", str(ART / "raw")]
cmd += ["--smoke", "--vocab-size", "1024"] if SMOKE else ["--vocab-size", "8192"]
subprocess.run(cmd, check=True)
print(open(data_dir / "manifest.json").read()[:2000])
"""

TRAIN = """
import dataclasses, json
from novarq.config import load_experiment_config
from novarq.training.runtime import fit_config_to_hardware
from novarq.training.trainer import Trainer

CONFIG = "configs/smoke_rim.json" if SMOKE else f"configs/{RUN}.json"
cfg = load_experiment_config(CONFIG)
cfg = dataclasses.replace(
    cfg,
    data=dataclasses.replace(cfg.data, prepared_dir=str(data_dir)),
    tokenizer_dir=str(tok_dir),
    output_root=str(ART / "runs"),
)
cfg = fit_config_to_hardware(cfg, info)   # device, mixed precision and micro-batch for this GPU/CPU
cfg.validate()
print(json.dumps(cfg.to_dict()["train"], indent=2))
trainer = Trainer(cfg, registry_path=ART / "registry" / "experiments.sqlite", progress=True)
print("parameters:", f"{trainer.param_count:,}")
result = trainer.train(resume=True)   # resumes automatically from the last valid checkpoint
print(result)
"""

EVAL = """
import json, subprocess, sys
run_dir = ART / "runs" / cfg.run_name
subprocess.run([sys.executable, "scripts/evaluate.py", "--run", str(run_dir), "--split", "val",
                "--registry", str(ART / "registry" / "experiments.sqlite")], check=True)
rep = json.load(open(run_dir / "eval" / "report_val.json"))
print(json.dumps({"lm": rep["language_modeling"], "memory": rep["memory_and_reasoning"]["summary"],
                  "stability": rep["stability"]}, indent=2))
"""

CHAT = """
import subprocess, sys
subprocess.run([sys.executable, "-m", "novarq.chat", "--checkpoint", str(run_dir), "--tokenizer", str(tok_dir),
                "--prompt", "Once upon a time, Lily found a red box.", "--seed", "0"], check=True)
"""

GPU1_RUNS = """
# GPU iteration 1 (pre-registered: research/hypotheses/gpu1_preregistration.md). Runs train one after another;
# a re-run skips finished runs and resumes an interrupted one from its last valid checkpoint.
RUNS = ["gpu1_baseline_s1234", "gpu1_memory_s1234", "gpu1_rim_s1234",
        "gpu1_baseline_s2025", "gpu1_memory_s2025", "gpu1_rim_s2025"]
SMOKE = False
"""

GPU1_TRAIN = """
import dataclasses, json, os, subprocess, sys, time
from novarq.config import load_experiment_config
from novarq.training.runtime import fit_config_to_hardware
from novarq.training.trainer import Trainer

registry = ART / "registry" / "experiments.sqlite"
run_dirs = []
for name in RUNS:
    cfg = load_experiment_config(f"configs/{name}.json")
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, prepared_dir=str(data_dir)),
                              tokenizer_dir=str(tok_dir), output_root=str(ART / "runs"))
    cfg = fit_config_to_hardware(cfg, info)
    cfg.validate()
    run_dir = ART / "runs" / cfg.run_name
    run_dirs.append(run_dir)
    status = json.load(open(run_dir / "status.json")) if (run_dir / "status.json").exists() else {}
    print(f"=== {cfg.run_name} ({len(run_dirs)}/{len(RUNS)}): {status.get('status', 'new')}", flush=True)
    if status.get("status") != "completed":
        t0 = time.time()
        result = Trainer(cfg, registry_path=registry, progress=True).train(resume=True)
        print(f"{cfg.run_name}: {result.status} at step {result.final_step}, val_loss={result.val_loss:.4f}, "
              f"{(time.time() - t0) / 60:.1f} min")
        if result.status != "completed":
            raise RuntimeError(f"{cfg.run_name} did not complete: {result.error}")
    for split in ("val", "test"):   # test = final confirmatory evaluation (pre-registered)
        if not (run_dir / "eval" / f"report_{split}.json").exists():
            subprocess.run([sys.executable, "scripts/evaluate.py", "--run", str(run_dir), "--split", split,
                            "--registry", str(registry)], check=True)
print("all runs trained and evaluated")
"""

GPU1_REPORT = """
import shutil, subprocess, sys
res = ART / "results"
res.mkdir(parents=True, exist_ok=True)
for split in ("val", "test"):
    subprocess.run([sys.executable, "scripts/compare_runs.py", "--split", split, "--prefix", "gpu1",
                    "--runs", *map(str, run_dirs),
                    "--out", str(res / f"gpu1_comparison_{split}")], check=True)
# Results bundle WITHOUT checkpoints or training data: configs, metrics, eval reports, comparison tables.
bundle = ART / "gpu1_results"
shutil.rmtree(bundle, ignore_errors=True)
for d in run_dirs:
    shutil.copytree(d, bundle / d.name, ignore=shutil.ignore_patterns("checkpoints"))
shutil.copytree(res, bundle / "results")
zip_path = shutil.make_archive("/kaggle/working/gpu1_results", "zip", bundle)
print("download from the Output tab:", zip_path)
print(open(res / "gpu1_comparison_test.md").read())
"""

D2_RUN = """
# Diagnostic D-2 (research/hypotheses/d2_memory_capacity.md): recall-only training for baseline, memory and RIM.
# About 15-20 minutes on a T4. Progress is printed every 500 steps.
import subprocess, sys
subprocess.run([sys.executable, "-u", "scripts/diagnostics/memory_fact_capacity.py", "--data", str(data_dir),
                "--tokenizer", str(tok_dir), "--out", str(ART / "d2")], check=True)
"""

RESUME = """
# Resume after the runtime was interrupted: run the setup + hardware cells, then this cell.
import glob, json
from novarq.training.checkpoint import CheckpointManager
for d in sorted(glob.glob(str(ART / "runs" / "*"))):
    mgr = CheckpointManager(f"{d}/checkpoints")
    good, latest = mgr.last_good(), mgr.latest_valid()
    status = json.load(open(f"{d}/status.json")) if os.path.exists(f"{d}/status.json") else {}
    print(d, "| status:", status.get("status"), "| last good:", good and good.step, "| latest valid:", latest and latest.step)
# Re-run the training cell with the same CONFIG: Trainer.train(resume=True) continues from the latest valid checkpoint.
"""


def notebook(cells: list[dict[str, object]]) -> dict[str, object]:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    out = Path("notebooks")
    intro = "This notebook trains a genuinely randomly-initialised NOVARQ model. No pretrained weights or external models are used. Free GPU only: never enable paid compute without founder approval."
    nbs = {
        "kaggle/novarq_train_kaggle.ipynb": [
            md(
                "# NOVARQ RIM-1 - Kaggle training\n\n"
                + intro
                + "\n\nSettings: Accelerator = GPU (T4/P100), Internet = on."
            ),
            code(SETUP),
            code(HARDWARE),
            code(SMOKE),
            code(PREPARE),
            code(TRAIN),
            code(EVAL),
            code(CHAT),
        ],
        "kaggle/novarq_gpu1_kaggle.ipynb": [
            md(
                "# NOVARQ GPU iteration 1 - Kaggle\n\n"
                + intro
                + "\n\nTrains the pre-registered matched comparison (baseline, memory, RIM; 2 seeds) and evaluates it."
                " Settings: Accelerator = GPU T4, Internet = on. Use **Save Version > Save & Run All (Commit)**"
                " so the run continues in the background and its output is kept."
            ),
            code(SETUP),
            code(HARDWARE),
            code(GPU1_RUNS),
            code(PREPARE),
            code(GPU1_TRAIN),
            code(GPU1_REPORT),
        ],
        "kaggle/novarq_d2_kaggle.ipynb": [
            md(
                "# NOVARQ diagnostic D-2 - can the memory store an exact fact?\n\n"
                + intro
                + "\n\nSettings: Accelerator = GPU T4, Internet = on. Click **Run All**."
            ),
            code(SETUP),
            code(HARDWARE),
            code("SMOKE = False"),
            code(PREPARE),
            code(D2_RUN),
        ],
        "colab/novarq_train_colab.ipynb": [
            md("# NOVARQ RIM-1 - Colab training\n\n" + intro + "\n\nRuntime > Change runtime type > T4 GPU."),
            code(COLAB_DRIVE),
            code(SETUP),
            code(HARDWARE),
            code(SMOKE),
            code(PREPARE),
            code(TRAIN),
            code(EVAL),
            code(CHAT),
        ],
        "novarq_dataset_preparation.ipynb": [
            md(
                "# NOVARQ dataset preparation\n\nDownloads pinned TinyStories files, verifies SHA-256, cleans, dedups, splits, trains NOVARQ TOKENIZER-1 and writes the manifest."
            ),
            code(SETUP),
            code(HARDWARE),
            code(SMOKE),
            code(PREPARE),
        ],
        "novarq_evaluation.ipynb": [
            md(
                "# NOVARQ evaluation lab\n\nEvaluates the last valid checkpoint of a run on the validation split. Use `--split test` only for the final confirmatory evaluation."
            ),
            code(SETUP),
            code(HARDWARE),
            code(SMOKE),
            code(
                "CONFIG_RUN = 'smoke-rim' if SMOKE else RUN.replace('_', '-')\nfrom types import SimpleNamespace\ncfg = SimpleNamespace(run_name=CONFIG_RUN)\ntok_dir = ART / ('tokenizer/smoke' if SMOKE else 'tokenizer/novarq-tokenizer-1')"
            ),
            code(EVAL),
            code(CHAT),
        ],
        "novarq_training_resumption.ipynb": [
            md(
                "# NOVARQ training resumption\n\nInspects checkpoints after an interrupted session and resumes training from the latest valid checkpoint."
            ),
            code(SETUP),
            code(HARDWARE),
            code(RESUME),
            code(SMOKE),
            code(PREPARE),
            code(TRAIN),
        ],
    }
    for rel, cells in nbs.items():
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(notebook(cells), indent=1) + "\n")
        print("wrote", p)


if __name__ == "__main__":
    main()
