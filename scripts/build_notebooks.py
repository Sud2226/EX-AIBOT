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
if os.path.basename(os.getcwd()) != "EX-AIBOT":  # safe to re-run this cell
    if not os.path.isdir("EX-AIBOT"):
        subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, url, "EX-AIBOT"], check=True)
    os.chdir("EX-AIBOT")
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

CONFIG = "configs/smoke_rim.json" if SMOKE else "configs/rim0_rim.json"   # or rim0_baseline.json / rim0_memory.json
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
trainer = Trainer(cfg, registry_path=ART / "registry" / "experiments.sqlite")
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
                "CONFIG_RUN = 'smoke-rim' if SMOKE else 'rim0-rim-s1234'\nfrom types import SimpleNamespace\ncfg = SimpleNamespace(run_name=CONFIG_RUN)\ntok_dir = ART / ('tokenizer/smoke' if SMOKE else 'tokenizer/novarq-tokenizer-1')"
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
