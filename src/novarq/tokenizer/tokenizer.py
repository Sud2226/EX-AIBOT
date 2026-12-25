"""NOVARQ TOKENIZER-1: byte-level BPE trained from the approved corpus only.

Algorithm (established): byte-pair encoding, Sennrich et al. 2016 (arXiv:1508.07909), with a
byte-level alphabet (Radford et al. 2019, GPT-2) so that no input character is ever unknown.
Digits are split individually so that numbers are represented compositionally.
The implementation uses the open-source HuggingFace ``tokenizers`` library for the BPE trainer;
the vocabulary itself is trained from scratch on NOVARQ's own training split.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from novarq.errors import TokenizerError

SPECIAL_TOKENS: dict[str, str] = {
    "pad": "<|pad|>",
    "unk": "<|unk|>",
    "bos": "<|bos|>",
    "eos": "<|eos|>",
    "doc": "<|doc|>",
}
"""Special tokens. Ids are fixed: pad=0, unk=1, bos=2, eos=3, doc=4 (asserted on load)."""

TOKENIZER_FILE = "tokenizer.json"
META_FILE = "tokenizer_meta.json"


@dataclass(frozen=True)
class TokenizerMeta:
    name: str
    version: str
    vocab_size: int
    algorithm: str
    special_tokens: dict[str, int]
    training_corpus: str
    training_corpus_sha256: str
    tokenizer_sha256: str


class NovarqTokenizer:
    def __init__(self, backend: object, meta: TokenizerMeta) -> None:
        self._tok = backend
        self.meta = meta
        self.pad_id = meta.special_tokens["pad"]
        self.unk_id = meta.special_tokens["unk"]
        self.bos_id = meta.special_tokens["bos"]
        self.eos_id = meta.special_tokens["eos"]
        self.doc_id = meta.special_tokens["doc"]

    @property
    def vocab_size(self) -> int:
        return self.meta.vocab_size

    @property
    def fingerprint(self) -> str:
        """Hash identifying the exact vocabulary/merges. Stored in every checkpoint."""
        return self.meta.tokenizer_sha256

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TokenizerError(f"encode expects str, got {type(text).__name__}")
        ids: list[int] = list(self._tok.encode(text, add_special_tokens=False).ids)  # type: ignore[attr-defined]
        if add_bos:
            ids = [self.bos_id, *ids]
        if add_eos:
            ids = [*ids, self.eos_id]
        return ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        encs = self._tok.encode_batch(texts, add_special_tokens=False)  # type: ignore[attr-defined]
        return [list(e.ids) for e in encs]

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        id_list = [int(i) for i in ids]
        bad = [i for i in id_list if not 0 <= i < self.vocab_size]
        if bad:
            raise TokenizerError(f"token ids outside vocabulary: {bad[:5]}")
        out: str = self._tok.decode(id_list, skip_special_tokens=skip_special)  # type: ignore[attr-defined]
        return out

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(d / TOKENIZER_FILE))  # type: ignore[attr-defined]
        (d / META_FILE).write_text(json.dumps(asdict(self.meta), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, directory: str | Path) -> NovarqTokenizer:
        from tokenizers import Tokenizer

        d = Path(directory)
        tok_path, meta_path = d / TOKENIZER_FILE, d / META_FILE
        if not tok_path.is_file() or not meta_path.is_file():
            raise TokenizerError(f"tokenizer files missing in {d}")
        meta = TokenizerMeta(**json.loads(meta_path.read_text()))
        actual = _sha256_file(tok_path)
        if actual != meta.tokenizer_sha256:
            raise TokenizerError(
                f"tokenizer.json hash mismatch ({actual[:12]} != {meta.tokenizer_sha256[:12]}); "
                "token ids may have changed - refusing to load"
            )
        backend = Tokenizer.from_file(str(tok_path))
        if backend.get_vocab_size() != meta.vocab_size:
            raise TokenizerError("vocab size in tokenizer.json does not match metadata")
        for key, tok in SPECIAL_TOKENS.items():
            if backend.token_to_id(tok) != meta.special_tokens[key]:
                raise TokenizerError(f"special token {tok} id changed")
        return cls(backend, meta)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_tokenizer(
    texts: Iterator[str] | list[str],
    vocab_size: int,
    output_dir: str | Path,
    corpus_name: str,
    corpus_sha256: str,
    version: str = "1.0.0",
    min_frequency: int = 2,
    strict_vocab: bool = True,
) -> NovarqTokenizer:
    """Train NOVARQ TOKENIZER-1 from scratch and save it (deterministic for a fixed corpus)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if vocab_size < 300:
        raise TokenizerError("vocab_size must be >= 300 (256 byte symbols + specials + merges)")
    tok = Tokenizer(models.BPE(unk_token=SPECIAL_TOKENS["unk"]))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS.values()),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok_path = out / TOKENIZER_FILE
    tok.save(str(tok_path))
    if strict_vocab and tok.get_vocab_size() != vocab_size:
        raise TokenizerError(
            f"corpus only supports {tok.get_vocab_size()} tokens (requested {vocab_size}); "
            "choose a smaller vocab_size explicitly instead of silently changing it"
        )
    specials: dict[str, int] = {}
    for key, token in SPECIAL_TOKENS.items():
        tid = tok.token_to_id(token)
        if tid is None:
            raise TokenizerError(f"special token {token} missing after training")
        specials[key] = int(tid)
    if list(specials.values()) != [0, 1, 2, 3, 4]:
        raise TokenizerError(f"unexpected special token ids: {specials}")
    meta = TokenizerMeta(
        name="novarq-tokenizer-1",
        version=version,
        vocab_size=int(tok.get_vocab_size()),
        algorithm="byte-level BPE (individual digits)",
        special_tokens=specials,
        training_corpus=corpus_name,
        training_corpus_sha256=corpus_sha256,
        tokenizer_sha256=_sha256_file(tok_path),
    )
    (out / META_FILE).write_text(json.dumps(asdict(meta), indent=2, sort_keys=True) + "\n")
    return NovarqTokenizer.load(out)
