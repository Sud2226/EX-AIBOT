from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from novarq.errors import TokenizerError
from novarq.tokenizer import NovarqTokenizer

CASES = [
    "",
    "Once upon a time, Lily found a red box.",
    "Numbers: 0 7 42 3.14159 -12 1,000,000 2026-12-25",
    "Punctuation!?.,;:'\"()[]{}<>/\\|@#$%^&*_+=~`",
    "Multilingual: café naïve Straße 你好 こんにちは Привет मराठी العربية 🙂🚀",
    "def f(x: int) -> int:\n\treturn x ** 2  # code\n",
    "   leading and trailing   \n\n",
    "long " * 5000,
    "\x00\x01 control chars \u200b zero width",
]


@pytest.mark.parametrize("text", CASES)
def test_round_trip(tokenizer: NovarqTokenizer, text: str) -> None:
    ids = tokenizer.encode(text)
    assert all(0 <= i < tokenizer.vocab_size for i in ids)
    assert tokenizer.decode(ids) == text


def test_special_tokens_fixed(tokenizer: NovarqTokenizer) -> None:
    assert (tokenizer.pad_id, tokenizer.unk_id, tokenizer.bos_id, tokenizer.eos_id, tokenizer.doc_id) == (0, 1, 2, 3, 4)
    ids = tokenizer.encode("hi", add_bos=True, add_eos=True)
    assert ids[0] == 2 and ids[-1] == 3
    assert tokenizer.decode(ids) == "hi"


def test_digits_are_single_tokens(tokenizer: NovarqTokenizer) -> None:
    assert tokenizer.encode("583") == [tokenizer.encode(d)[0] for d in "583"]


def test_byte_level_never_unknown(tokenizer: NovarqTokenizer) -> None:
    assert tokenizer.unk_id not in tokenizer.encode("ꙮ 𓀀 ∰ unusual")


def test_vocab_matches_metadata(tokenizer: NovarqTokenizer) -> None:
    assert tokenizer.vocab_size == 400
    assert len(tokenizer.fingerprint) == 64


def test_decode_rejects_out_of_range(tokenizer: NovarqTokenizer) -> None:
    with pytest.raises(TokenizerError):
        tokenizer.decode([tokenizer.vocab_size + 5])


def test_encode_rejects_non_string(tokenizer: NovarqTokenizer) -> None:
    with pytest.raises(TokenizerError):
        tokenizer.encode(123)  # type: ignore[arg-type]


def test_modified_vocabulary_is_refused(prepared: dict[str, Path], tmp_path: Path) -> None:
    d = tmp_path / "tok"
    shutil.copytree(prepared["tokenizer"], d)
    data = json.loads((d / "tokenizer.json").read_text())
    vocab = data["model"]["vocab"]
    a, b = list(vocab)[300], list(vocab)[301]
    vocab[a], vocab[b] = vocab[b], vocab[a]  # silently swapped ids
    (d / "tokenizer.json").write_text(json.dumps(data))
    with pytest.raises(TokenizerError, match="hash mismatch"):
        NovarqTokenizer.load(d)


def test_missing_files(tmp_path: Path) -> None:
    with pytest.raises(TokenizerError):
        NovarqTokenizer.load(tmp_path)
