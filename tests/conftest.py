"""Shared fixtures: a tiny, fully offline, deterministic corpus + tokenizer + prepared dataset."""

from __future__ import annotations

import dataclasses
import hashlib
import random
from pathlib import Path

import pytest
import torch

from novarq.config import (
    AdaptiveComputeConfig,
    DataConfig,
    ExperimentConfig,
    MemoryConfig,
    ModelConfig,
    TrainConfig,
)
from novarq.data.sources import DataSource
from novarq.data.synthetic import COLORS, NAMES, OBJECTS

WORDS = [
    "once",
    "upon",
    "a",
    "time",
    "there",
    "was",
    "little",
    "girl",
    "boy",
    "who",
    "liked",
    "to",
    "play",
    "with",
    "his",
    "her",
    "friend",
    "in",
    "the",
    "park",
    "one",
    "day",
    "they",
    "found",
    "big",
    "tree",
    "and",
    "ran",
    "home",
    "happy",
    "sad",
    "sun",
    "was",
    "bright",
    "mom",
    "said",
    "yes",
    "no",
    "what",
    "is",
    "code",
    "for",
    "later",
    "changed",
    "taller",
    "than",
    "who",
    "tallest",
    "the",
    "end",
]


def _story(rng: random.Random) -> str:
    sents = []
    for _ in range(rng.randint(4, 9)):
        n = rng.randint(5, 12)
        words = [rng.choice(WORDS + list(COLORS) + list(OBJECTS)) for _ in range(n)]
        name = rng.choice(NAMES)
        sents.append(f"{name} " + " ".join(words) + rng.choice([".", "!", "?"]))
    return " ".join(sents)


def write_corpus(path: Path, n_docs: int, seed: int) -> str:
    rng = random.Random(seed)
    text = "\n<|endoftext|>\n".join(_story(rng) for _ in range(n_docs)) + "\n<|endoftext|>\n"
    path.write_text(text)
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="session")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    from novarq.data.prepare import prepare_dataset

    root = tmp_path_factory.mktemp("novarq_data")
    pool, test = root / "pool.txt", root / "test.txt"
    sha_pool = write_corpus(pool, 700, 1)
    sha_test = write_corpus(test, 150, 2)
    srcs = [
        (DataSource("fixture_pool", "file://pool", "CC0-1.0", "n/a", "generated", sha_pool, role="train_pool"), pool),
        (DataSource("fixture_test", "file://test", "CC0-1.0", "n/a", "generated", sha_test, role="test"), test),
    ]
    prepare_dataset(root / "prepared", root / "raw", root / "tok", vocab_size=400, val_fraction=0.1, local_sources=srcs)
    return {"root": root, "prepared": root / "prepared", "tokenizer": root / "tok"}


@pytest.fixture(scope="session")
def tokenizer(prepared: dict[str, Path]):  # type: ignore[no-untyped-def]
    from novarq.tokenizer import NovarqTokenizer

    return NovarqTokenizer.load(prepared["tokenizer"])


def tiny_model_config(arch: str = "rim", **kw: object) -> ModelConfig:
    base = ModelConfig(
        architecture=arch,  # type: ignore[arg-type]
        vocab_size=400,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        segment_len=64,
        memory=MemoryConfig(num_slots=4, read_layer=0 if arch == "rim" else -1),
    )
    return dataclasses.replace(base, **kw)  # type: ignore[arg-type]


def tiny_experiment(
    prepared: dict[str, Path], tmp: Path, name: str, arch: str = "rim", steps: int = 20, **train_kw: object
) -> ExperimentConfig:
    model = tiny_model_config(arch)
    if arch == "rim":
        model = dataclasses.replace(model, adaptive_compute=AdaptiveComputeConfig(enabled=True, max_iters=2))
    train = dataclasses.replace(
        TrainConfig(),
        max_steps=steps,
        batch_size=4,
        warmup_steps=2,
        eval_every=10,
        eval_batches=2,
        log_every=5,
        checkpoint_every=10,
        keep_checkpoints=2,
        lr=3e-3,
        min_lr=3e-4,
    )
    train = dataclasses.replace(train, **train_kw)  # type: ignore[arg-type]
    return ExperimentConfig(
        run_name=name,
        model=model,
        data=DataConfig(
            prepared_dir=str(prepared["prepared"]), segments_per_sample=3, recall_fraction=0.25, reasoning_fraction=0.1
        ),
        train=train,
        tokenizer_dir=str(prepared["tokenizer"]),
        output_root=str(tmp / "runs"),
    )


@pytest.fixture(autouse=True)
def _deterministic() -> None:
    torch.manual_seed(0)
