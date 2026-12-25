"""Controlled synthetic tasks: cross-segment fact recall and small reasoning problems.

Every sample is exactly ``n_tokens + 1`` ids long (inputs + shifted labels) and records the
label positions of the answer tokens, so evaluation never depends on string matching.

Recall variants
    single     one fact in segment 0, question in segment q (distance q segments)
    multi      three facts about different entities in segment 0, question about one
    overwrite  fact in segment 0, updated fact in segment 1, question in segment q >= 2;
               the correct answer is the *updated* code
    within     fact and question in the same segment (control: needs no memory)

Entity combinations (colour x object) and reasoning operand pairs are split by a hash into
``train`` and ``heldout`` groups. Test sets use only held-out combinations.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from novarq.tokenizer import NovarqTokenizer

COLORS = (
    "red",
    "blue",
    "green",
    "yellow",
    "purple",
    "orange",
    "pink",
    "brown",
    "black",
    "white",
    "gray",
    "gold",
)
OBJECTS = (
    "box",
    "door",
    "car",
    "boat",
    "bag",
    "book",
    "cup",
    "hat",
    "kite",
    "ball",
    "drum",
    "lamp",
)
NAMES = (
    "Tom",
    "Lily",
    "Sam",
    "Mia",
    "Ben",
    "Anna",
    "Max",
    "Zoe",
    "Leo",
    "Ella",
    "Jack",
    "Lucy",
    "Tim",
    "Sara",
    "Dan",
    "Ivy",
)

RECALL_VARIANTS = ("single", "multi", "overwrite", "within")


def _heldout(key: str, fraction: float = 0.2) -> bool:
    h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < fraction


ENTITY_GROUPS: dict[str, list[tuple[str, str]]] = {"train": [], "heldout": []}
for _c in COLORS:
    for _o in OBJECTS:
        ENTITY_GROUPS["heldout" if _heldout(f"{_c}-{_o}") else "train"].append((_c, _o))

ARITH_GROUPS: dict[str, list[tuple[int, int]]] = {"train": [], "heldout": []}
for _a in range(10):
    for _b in range(10):
        ARITH_GROUPS["heldout" if _heldout(f"arith-{_a}-{_b}") else "train"].append((_a, _b))


@dataclass
class SyntheticSample:
    ids: np.ndarray
    """int64 array of length n_tokens + 1."""
    answer_positions: list[int] = field(default_factory=list)
    """Indices into the *label* sequence (ids[1:]) that hold answer tokens."""
    kind: str = "recall"
    variant: str = "single"
    distance: int = 0
    """Number of segment boundaries between the relevant fact and the question."""


class SyntheticTaskBuilder:
    def __init__(
        self,
        tokenizer: NovarqTokenizer,
        filler_tokens: np.ndarray,
        segment_len: int,
        segments: int,
        entity_group: str = "train",
    ) -> None:
        if segments < 1:
            raise ValueError("segments must be >= 1")
        if len(filler_tokens) < segment_len * segments * 2:
            raise ValueError("filler token stream is too short")
        self.tok = tokenizer
        self.filler = filler_tokens.astype(np.int64)
        self.special = {tokenizer.bos_id, tokenizer.eos_id, tokenizer.pad_id, tokenizer.doc_id}
        self.filler = self.filler[~np.isin(self.filler, list(self.special))]
        self.L = segment_len
        self.S = segments
        self.n = segment_len * segments
        self.entities = ENTITY_GROUPS[entity_group]
        self.arith = ARITH_GROUPS[entity_group]
        self.digit_ids = [self._single(str(d)) for d in range(10)]

    def _single(self, text: str) -> int:
        ids = self.tok.encode(text)
        if len(ids) != 1:
            raise ValueError(f"expected a single token for {text!r}, got {ids}")
        return ids[0]

    def _enc(self, text: str) -> list[int]:
        return self.tok.encode(text)

    def _fill(self, rng: np.random.Generator, length: int) -> list[int]:
        if length <= 0:
            return []
        start = int(rng.integers(0, len(self.filler) - length))
        return [int(x) for x in self.filler[start : start + length]]

    def _code(self, rng: np.random.Generator) -> list[int]:
        return [int(d) for d in rng.integers(0, 10, size=3)]

    # ------------------------------------------------------------------ recall
    def recall(self, rng: np.random.Generator, variant: str, distance: int | None = None) -> SyntheticSample:
        if variant not in RECALL_VARIANTS:
            raise ValueError(f"unknown recall variant {variant}")
        L, S = self.L, self.S
        if variant == "within" or S == 1:
            q_seg = 0
        elif variant == "overwrite":
            if S < 3:
                raise ValueError("overwrite variant needs >= 3 segments")
            q_seg = int(rng.integers(2, S)) if distance is None else distance
        else:
            q_seg = int(rng.integers(1, S)) if distance is None else distance
        if not 0 <= q_seg < S:
            raise ValueError("distance out of range")
        n_ent = 3 if variant == "multi" else 1
        idx = rng.choice(len(self.entities), size=n_ent, replace=False)
        ents = [self.entities[int(i)] for i in idx]
        codes = [self._code(rng) for _ in ents]
        target = 0
        facts: list[int] = []
        for (c, o), code in zip(ents, codes, strict=True):
            facts += self._enc(f"The code for the {c} {o} is {''.join(map(str, code))}.\n")
        c, o = ents[target]
        answer = codes[target]
        update: list[int] = []
        if variant == "overwrite":
            new_code = self._code(rng)
            while new_code == answer:
                new_code = self._code(rng)
            update = self._enc(f"Later, the code for the {c} {o} changed to {''.join(map(str, new_code))}.\n")
            answer = new_code
        question = self._enc(f"What is the code for the {c} {o}? The code is ")
        ans_ids = [self.digit_ids[d] for d in answer]
        tail = self._enc(".\n")
        qa = question + ans_ids + tail

        seq: list[int] = [self.tok.bos_id, *facts]
        if variant == "within":
            seq += self._fill(rng, int(rng.integers(0, max(1, L - len(seq) - len(qa)))))
            q_start = len(seq)
        else:
            if variant == "overwrite":
                seq += self._fill(rng, L - len(seq))  # segment 0 = facts + filler
                seq += update
            q_start = q_seg * L + int(rng.integers(0, max(1, L - len(qa))))
            seq += self._fill(rng, q_start - len(seq))
        seq += qa
        seq += self._fill(rng, self.n + 1 - len(seq) - 1)
        seq.append(self.tok.eos_id)
        seq = seq[: self.n + 1]
        if len(facts) + 1 > L or (variant == "within" and q_start + len(qa) > L):
            raise ValueError("segment too short for the recall template")
        ans_label_pos = [q_start + len(question) - 1 + i for i in range(3)]
        # label position p predicts ids[p + 1]
        for p, d in zip(ans_label_pos, ans_ids, strict=True):
            if seq[p + 1] != d:
                raise AssertionError("answer position bookkeeping error")
        dist = q_seg if variant != "overwrite" else q_seg - 1
        return SyntheticSample(np.asarray(seq, dtype=np.int64), ans_label_pos, "recall", variant, dist)

    # ------------------------------------------------------------------ reasoning
    def reasoning(self, rng: np.random.Generator, task: str | None = None) -> SyntheticSample:
        """Pack independent short problems into one sample (each answered within its segment)."""
        task = task if task is not None else ("arith" if rng.random() < 0.5 else "order")
        seq: list[int] = [self.tok.bos_id]
        positions: list[int] = []
        while True:
            if task == "arith":
                a, b = self.arith[int(rng.integers(0, len(self.arith)))]
                op = "+" if rng.random() < 0.5 or a < b else "-"
                res = a + b if op == "+" else a - b
                prompt = self._enc(f"Q: {a} {op} {b} = ? A: ")
                ans = [self.digit_ids[int(ch)] for ch in str(res)]
            elif task == "order":
                ni = rng.choice(len(NAMES), size=3, replace=False)
                x, y, z = (NAMES[int(i)] for i in ni)
                prompt = self._enc(f"{x} is taller than {y}. {y} is taller than {z}. Who is the tallest? ")
                ans = self._enc(x)
            else:
                raise ValueError(f"unknown reasoning task {task}")
            item = prompt + ans + self._enc("\n")
            # keep each problem inside one segment
            pos_in_seg = len(seq) % self.L
            if pos_in_seg + len(item) > self.L:
                pad_to = (len(seq) // self.L + 1) * self.L
                seq += self._fill(rng, pad_to - len(seq))
            if len(seq) + len(item) + 1 > self.n + 1:
                break
            start = len(seq) + len(prompt) - 1
            positions += [start + i for i in range(len(ans))]
            seq += item
        seq += self._fill(rng, self.n - len(seq))
        seq.append(self.tok.eos_id)
        return SyntheticSample(np.asarray(seq[: self.n + 1], dtype=np.int64), positions, "reasoning", task, 0)


def build_eval_set(
    builder: SyntheticTaskBuilder, seed: int, per_variant: int, variants: Sequence[str] = RECALL_VARIANTS
) -> list[SyntheticSample]:
    """Deterministic evaluation set: ``per_variant`` samples for every variant and distance."""
    rng = np.random.default_rng(seed)
    out: list[SyntheticSample] = []
    for v in variants:
        if v == "within" or builder.S == 1:
            dists: list[int | None] = [None]
        elif v == "overwrite":
            dists = list(range(2, builder.S))
        else:
            dists = list(range(1, builder.S))
        for d in dists:
            out += [builder.recall(rng, v, d) for _ in range(per_variant)]
    for task in ("arith", "order"):
        out += [builder.reasoning(rng, task) for _ in range(max(1, per_variant // 4))]
    return out
