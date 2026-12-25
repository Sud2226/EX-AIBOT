"""PyTorch datasets that yield document-aligned samples of ``segments * segment_len`` tokens.

Every sample comes from exactly one document (a story chunk or one synthetic task), so the
memory is reset at every sample boundary == document boundary. Padding positions have
label IGNORE_INDEX and are excluded from memory writes via ``valid``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from novarq.architecture.model import IGNORE_INDEX
from novarq.data.synthetic import RECALL_VARIANTS, SyntheticSample, SyntheticTaskBuilder
from novarq.errors import DataError


@dataclass
class Batch:
    input_ids: Tensor
    labels: Tensor
    valid: Tensor

    def to(self, device: torch.device) -> Batch:
        return Batch(self.input_ids.to(device), self.labels.to(device), self.valid.to(device))


def story_chunks(offsets: np.ndarray, n_tokens: int) -> list[tuple[int, int]]:
    """(start, end) spans of at most ``n_tokens + 1`` ids, never crossing a document boundary."""
    spans = []
    for i in range(len(offsets) - 1):
        s, e = int(offsets[i]), int(offsets[i + 1])
        if e - s < 2:
            continue
        pos = s
        while pos < e - 1:
            end = min(pos + n_tokens + 1, e)
            spans.append((pos, end))
            pos = end - 1
    return spans


def pad_sample(ids: np.ndarray, n_tokens: int, pad_id: int) -> tuple[Tensor, Tensor, Tensor]:
    if len(ids) < 2 or len(ids) > n_tokens + 1:
        raise DataError(f"sample length {len(ids)} outside [2, {n_tokens + 1}]")
    x = torch.full((n_tokens,), pad_id, dtype=torch.long)
    y = torch.full((n_tokens,), IGNORE_INDEX, dtype=torch.long)
    t = torch.as_tensor(np.asarray(ids, dtype=np.int64))
    k = len(ids) - 1
    x[:k] = t[:-1]
    y[:k] = t[1:]
    valid = torch.zeros(n_tokens, dtype=torch.bool)
    valid[:k] = True
    return x, y, valid


class MixedPretrainingDataset(Dataset[tuple[Tensor, Tensor, Tensor]]):
    """Deterministic mixture of story chunks and synthetic recall/reasoning documents.

    Item ``i`` is a pure function of (seed, i), so resuming training reproduces the data order.
    """

    def __init__(
        self,
        tokens: np.ndarray,
        offsets: np.ndarray,
        builder: SyntheticTaskBuilder | None,
        n_tokens: int,
        pad_id: int,
        length: int,
        seed: int,
        recall_fraction: float,
        reasoning_fraction: float,
    ) -> None:
        self.tokens = tokens
        self.spans = story_chunks(offsets, n_tokens)
        if not self.spans:
            raise DataError("no story chunks available")
        if builder is None and (recall_fraction > 0 or reasoning_fraction > 0):
            raise DataError("synthetic fractions > 0 require a SyntheticTaskBuilder")
        self.builder = builder
        self.n_tokens = n_tokens
        self.pad_id = pad_id
        self.length = length
        self.seed = seed
        self.recall_fraction = recall_fraction
        self.reasoning_fraction = reasoning_fraction

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor]:
        if not 0 <= idx < self.length:
            raise IndexError(idx)
        rng = np.random.default_rng([self.seed, idx])
        u = rng.random()
        if self.builder is not None and u < self.recall_fraction:
            variants = RECALL_VARIANTS if self.builder.S >= 3 else ("single", "multi", "within")
            v = variants[int(rng.integers(0, len(variants)))]
            ids = self.builder.recall(rng, v).ids
        elif self.builder is not None and u < self.recall_fraction + self.reasoning_fraction:
            ids = self.builder.reasoning(rng).ids
        else:
            s, e = self.spans[int(rng.integers(0, len(self.spans)))]
            ids = np.asarray(self.tokens[s:e], dtype=np.int64)
        return pad_sample(ids, self.n_tokens, self.pad_id)


class SequentialStoryDataset(Dataset[tuple[Tensor, Tensor, Tensor]]):
    """Every story chunk of a split exactly once, in order (for language-modelling evaluation)."""

    def __init__(self, tokens: np.ndarray, offsets: np.ndarray, n_tokens: int, pad_id: int) -> None:
        self.tokens = tokens
        self.spans = story_chunks(offsets, n_tokens)
        self.n_tokens = n_tokens
        self.pad_id = pad_id

    def __len__(self) -> int:
        return len(self.spans)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor]:
        s, e = self.spans[idx]
        return pad_sample(np.asarray(self.tokens[s:e], dtype=np.int64), self.n_tokens, self.pad_id)


def collate(items: list[tuple[Tensor, Tensor, Tensor]]) -> Batch:
    xs, ys, vs = zip(*items, strict=True)
    return Batch(torch.stack(xs), torch.stack(ys), torch.stack(vs))


def synthetic_to_batch(samples: list[SyntheticSample], n_tokens: int, pad_id: int) -> Batch:
    return collate([pad_sample(s.ids, n_tokens, pad_id) for s in samples])
