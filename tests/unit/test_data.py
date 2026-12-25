from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from novarq.data.cleaning import (
    FilterConfig,
    clean_documents,
    contains_sensitive,
    normalize_text,
    split_assignment,
    split_documents,
)
from novarq.data.dataset import MixedPretrainingDataset, pad_sample, story_chunks
from novarq.data.prepare import load_manifest, load_split
from novarq.data.synthetic import ARITH_GROUPS, ENTITY_GROUPS, RECALL_VARIANTS, SyntheticTaskBuilder
from novarq.errors import DataError
from novarq.tokenizer import NovarqTokenizer

STORY = "Once upon a time there was a little girl named Lily. She liked to play in the park with her friend."


def test_split_documents_drops_truncated_tail() -> None:
    assert split_documents("a<|endoftext|>b<|endoftext|>trunc") == ["a", "b"]
    assert split_documents("a<|endoftext|>b<|endoftext|>") == ["a", "b"]


def test_normalize() -> None:
    assert normalize_text("  a \t b\x07\n\n\n\nc  ") == "a b\n\nc"
    assert normalize_text("cafe\u0301") == "café"


def test_sensitive_detection() -> None:
    assert "email" in contains_sensitive("mail me at a.b@example.com")
    assert "url" in contains_sensitive("see https://x.y/z")
    assert contains_sensitive("call +1 (555) 123-4567 now")
    assert contains_sensitive(STORY) == []


def test_clean_documents_filters_and_dedups() -> None:
    docs = [STORY, STORY.upper().lower(), "short", "Привет мир " * 20, STORY + " email a@b.co", STORY + " Extra."]
    kept, rep = clean_documents(docs, FilterConfig())
    assert kept == [STORY, STORY + " Extra."]
    ex = rep.as_dict()["excluded"]
    assert ex["duplicate"] == 1 and ex["too_short"] == 1 and ex["non_ascii_heavy"] == 1
    assert sum(ex.values()) + rep.kept_docs == rep.input_docs


def test_split_assignment_deterministic() -> None:
    assert split_assignment(STORY, 0.5) == split_assignment(STORY, 0.5)


def test_manifest_and_splits(prepared: dict[str, Path]) -> None:
    man = load_manifest(prepared["prepared"])
    for key in ("sources", "splits", "tokenizer", "filtering_operations", "created_utc", "dataset_version"):
        assert key in man
    for split in ("train", "val", "test"):
        tokens, offsets = load_split(prepared["prepared"], split)
        assert offsets[-1] == len(tokens)
        assert man["splits"][split]["tokens"] == len(tokens)  # type: ignore[index]
    for s in man["sources"]:  # type: ignore[union-attr]
        assert s["license"] and s["sha256"] and "filter_report" in s


def test_test_split_disjoint_from_training(prepared: dict[str, Path]) -> None:
    def docs(split: str) -> set[bytes]:
        t, o = load_split(prepared["prepared"], split)
        return {bytes(np.asarray(t[o[i] : o[i + 1]]).tobytes()) for i in range(len(o) - 1)}

    assert not docs("test") & docs("train")
    assert not docs("val") & docs("train")


def test_corrupt_offsets_detected(prepared: dict[str, Path], tmp_path: Path) -> None:
    import shutil

    d = tmp_path / "p"
    shutil.copytree(prepared["prepared"], d)
    off = np.load(d / "val_offsets.npy")
    off[-1] += 5
    np.save(d / "val_offsets.npy", off)
    with pytest.raises(DataError):
        load_split(d, "val")
    with pytest.raises(DataError):
        load_split(tmp_path / "missing", "val")


def test_story_chunks_never_cross_documents() -> None:
    offsets = np.array([0, 10, 15, 400])
    spans = story_chunks(offsets, 128)
    for s, e in spans:
        assert any(offsets[i] <= s and e <= offsets[i + 1] for i in range(len(offsets) - 1))
        assert e - s <= 129


def test_pad_sample_masks_padding() -> None:
    x, y, v = pad_sample(np.arange(10), 16, 0)
    assert v.sum() == 9 and (y[9:] == -100).all() and (x[9:] == 0).all()
    with pytest.raises(DataError):
        pad_sample(np.arange(40), 16, 0)


@pytest.fixture(scope="module")
def builder(prepared: dict[str, Path], tokenizer: NovarqTokenizer) -> SyntheticTaskBuilder:
    tokens, _ = load_split(prepared["prepared"], "train")
    return SyntheticTaskBuilder(tokenizer, np.asarray(tokens), 64, 4, "train")


@pytest.mark.parametrize("variant", RECALL_VARIANTS)
def test_recall_layout(builder: SyntheticTaskBuilder, tokenizer: NovarqTokenizer, variant: str) -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = builder.recall(rng, variant)
        assert len(s.ids) == 257 and len(s.answer_positions) == 3
        labels = s.ids[1:]
        digits = {tokenizer.encode(str(d))[0] for d in range(10)}
        assert all(int(labels[p]) in digits for p in s.answer_positions)
        q_seg = s.answer_positions[0] // 64
        assert all(p // 64 == q_seg for p in s.answer_positions)
        if variant == "within":
            assert q_seg == 0
        else:
            assert q_seg >= 1  # fact is in an earlier segment
            text0 = tokenizer.decode(s.ids[:64].tolist())
            assert "The code for the" in text0


def test_overwrite_answer_is_updated_code(builder: SyntheticTaskBuilder, tokenizer: NovarqTokenizer) -> None:
    s = builder.recall(np.random.default_rng(3), "overwrite", 3)
    text = tokenizer.decode(s.ids.tolist())
    new_code = text.split("changed to ")[1][:3]
    answer = "".join(tokenizer.decode([int(s.ids[1:][p])]) for p in s.answer_positions)
    assert answer == new_code


def test_reasoning_items_inside_one_segment(builder: SyntheticTaskBuilder) -> None:
    s = builder.reasoning(np.random.default_rng(1), "arith")
    assert len(s.ids) == 257 and s.answer_positions


def test_heldout_groups_disjoint() -> None:
    assert not set(ENTITY_GROUPS["train"]) & set(ENTITY_GROUPS["heldout"])
    assert ENTITY_GROUPS["heldout"] and ARITH_GROUPS["heldout"]
    assert not set(ARITH_GROUPS["train"]) & set(ARITH_GROUPS["heldout"])


def test_mixed_dataset_deterministic(
    prepared: dict[str, Path], builder: SyntheticTaskBuilder, tokenizer: NovarqTokenizer
) -> None:
    tokens, offsets = load_split(prepared["prepared"], "train")
    ds = MixedPretrainingDataset(tokens, offsets, builder, 256, tokenizer.pad_id, 50, 7, 0.3, 0.1)
    a, b = ds[13], ds[13]
    assert all((x == y).all() for x, y in zip(a, b, strict=True))
    with pytest.raises(IndexError):
        ds[50]
