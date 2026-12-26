"""Regression guards: published configs, parameter counts and deterministic initialisation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from novarq.architecture import build_model, count_parameters
from novarq.config import load_experiment_config
from tests.conftest import tiny_model_config

CONFIGS = Path(__file__).resolve().parents[2] / "configs"

# Parameter counts reported in docs/04 and the final report. A change here changes the science.
GOLDEN_PARAMS = {
    "rim0_baseline.json": 2_042_624,
    "rim0_memory.json": 2_028_544,
    "rim0_rim.json": 2_028_544,
    "rim0_rim_act.json": 2_028_929,
    "rim0_rim_k4.json": 2_027_008,
    "rim0_rim_nogate.json": 1_995_648,
    "rim0_baseline_fullctx.json": 2_067_200,
    "rim0_baseline_recall50.json": 2_042_624,
}


@pytest.mark.parametrize("name", sorted(GOLDEN_PARAMS))
def test_published_parameter_counts(name: str) -> None:
    cfg = load_experiment_config(CONFIGS / name)
    assert count_parameters(cfg.model) == GOLDEN_PARAMS[name]


def test_all_configs_validate() -> None:
    files = sorted(CONFIGS.glob("*.json"))
    assert len(files) >= 8
    for f in files:
        load_experiment_config(f)


def test_matched_comparison_uses_identical_training_conditions() -> None:
    a, b, c = (load_experiment_config(CONFIGS / f"rim0_{k}.json") for k in ("baseline", "memory", "rim"))
    for other in (b, c):
        assert other.train == a.train
        assert other.data == a.data
        assert other.sample_tokens == a.sample_tokens
    full = load_experiment_config(CONFIGS / "rim0_baseline_fullctx.json")
    assert full.sample_tokens == a.sample_tokens and full.train == a.train


@pytest.mark.parametrize("arch", ["baseline", "memory", "rim"])
def test_deterministic_initialisation(arch: str) -> None:
    torch.manual_seed(123)
    m1 = build_model(tiny_model_config(arch))
    torch.manual_seed(123)
    m2 = build_model(tiny_model_config(arch))
    for (k, v1), v2 in zip(m1.state_dict().items(), m2.state_dict().values(), strict=True):
        assert torch.equal(v1, v2), k
    x = torch.arange(128).remainder(400)[None]
    loss = m1(x, labels=x).loss
    assert loss is not None and abs(float(loss.detach()) - torch.log(torch.tensor(400.0)).item()) < 0.5
