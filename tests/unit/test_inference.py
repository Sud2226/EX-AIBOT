from __future__ import annotations

from pathlib import Path

import pytest
import torch

from novarq.architecture import build_model
from novarq.errors import CompatibilityError
from novarq.inference.engine import GenerationConfig, NovarqEngine, sample_next
from novarq.tokenizer import NovarqTokenizer
from novarq.training.checkpoint import CheckpointManager
from tests.conftest import tiny_model_config


def test_sampling_controls() -> None:
    logits = torch.tensor([[0.0, 1.0, 5.0, 2.0]])
    assert sample_next(logits, GenerationConfig(temperature=0)).item() == 2
    g = torch.Generator().manual_seed(0)
    picks = {int(sample_next(logits, GenerationConfig(temperature=1.0, top_k=1), g)) for _ in range(20)}
    assert picks == {2}
    picks = {int(sample_next(logits, GenerationConfig(temperature=1.0, top_k=0, top_p=0.5), g)) for _ in range(20)}
    assert picks == {2}
    picks = {int(sample_next(logits, GenerationConfig(temperature=1.0, top_k=2, top_p=1.0), g)) for _ in range(200)}
    assert picks == {2, 3}


@pytest.mark.parametrize(
    "bad", [GenerationConfig(max_new_tokens=0), GenerationConfig(temperature=-1), GenerationConfig(top_p=0)]
)
def test_generation_config_validation(bad: GenerationConfig) -> None:
    with pytest.raises(ValueError):
        bad.validate()


@pytest.fixture()
def engine(tmp_path: Path, tokenizer: NovarqTokenizer, prepared: dict[str, Path]) -> NovarqEngine:
    from dataclasses import asdict

    cfg = tiny_model_config("rim")
    m = build_model(cfg)
    payload = {
        "model": m.state_dict(),
        "model_config": asdict(cfg),
        "tokenizer_fingerprint": tokenizer.fingerprint,
        "model_version": "0.0.1",
        "trained": True,
    }
    info = CheckpointManager(tmp_path).save(payload, 5)
    return NovarqEngine.from_checkpoint(info.path, prepared["tokenizer"])


def test_generation_and_session_memory(engine: NovarqEngine) -> None:
    gen = GenerationConfig(max_new_tokens=150, temperature=0)
    s1 = engine.new_session()
    out = s1.generate("Lily found a red box.", gen, seed=0)
    assert isinstance(out, str)
    assert s1.segments_committed >= 1  # >64 tokens: memory was written
    s2 = engine.new_session()
    assert s2.segments_committed == 0 and s2.memory is not s1.memory
    s1.reset()
    assert s1.segments_committed == 0 and not s1.segment
    a = engine.new_session().generate("Once upon a time", GenerationConfig(max_new_tokens=10, temperature=0))
    b = engine.new_session().generate("Once upon a time", GenerationConfig(max_new_tokens=10, temperature=0))
    assert a == b  # deterministic greedy decoding, independent sessions
    assert len(engine.generate_batch(["a b", "c d"], GenerationConfig(max_new_tokens=3), seed=1)) == 2
    with pytest.raises(ValueError):
        engine.new_session().generate("   ", gen)
    assert engine.info["model_version"] == "0.0.1" and engine.info["trained"]


def test_incompatible_tokenizer_refused(tmp_path: Path, prepared: dict[str, Path]) -> None:
    from dataclasses import asdict

    cfg = tiny_model_config("baseline")
    info = CheckpointManager(tmp_path).save(
        {
            "model": build_model(cfg).state_dict(),
            "model_config": asdict(cfg),
            "tokenizer_fingerprint": "f" * 64,
            "model_version": "x",
        },
        1,
    )
    with pytest.raises(CompatibilityError):
        NovarqEngine.from_checkpoint(info.path, prepared["tokenizer"])
