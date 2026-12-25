"""End-to-end data preparation: download -> validate -> clean -> split -> tokenizer -> tokenize -> manifest.

Output layout (``prepared_dir``)::

    manifest.json              dataset manifest (sources, licences, hashes, counts, filters)
    train_tokens.npy / train_offsets.npy
    val_tokens.npy   / val_offsets.npy
    test_tokens.npy  / test_offsets.npy     (independent final test set - never used in training)

Each document is stored as ``[bos] + ids + [eos]``; ``offsets[i]:offsets[i+1]`` spans document i.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from novarq.data.cleaning import FilterConfig, clean_documents, split_assignment, split_documents
from novarq.data.sources import SOURCES, DataSource, download_source, sha256_file
from novarq.errors import DataError
from novarq.tokenizer import NovarqTokenizer, train_tokenizer

MANIFEST_VERSION = 1
SPLITS = ("train", "val", "test")


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    # a byte-range subset can end inside a multi-byte character
    return data.decode("utf-8", errors="ignore")


def tokenize_documents(tok: NovarqTokenizer, docs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    if tok.vocab_size > np.iinfo(np.uint16).max:
        raise DataError("vocab too large for uint16 storage")
    chunks: list[np.ndarray] = []
    offsets = [0]
    for start in range(0, len(docs), 2048):
        for ids in tok.encode_batch(docs[start : start + 2048]):
            arr = np.asarray([tok.bos_id, *ids, tok.eos_id], dtype=np.uint16)
            chunks.append(arr)
            offsets.append(offsets[-1] + len(arr))
    tokens = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint16)
    return tokens, np.asarray(offsets, dtype=np.int64)


def prepare_dataset(
    output_dir: str | Path,
    raw_dir: str | Path,
    tokenizer_dir: str | Path,
    vocab_size: int = 8192,
    val_fraction: float = 0.05,
    sources: tuple[str, ...] = ("tinystories_train_40mib", "tinystories_valid"),
    max_docs_per_source: int = 0,
    local_sources: list[tuple[DataSource, Path]] | None = None,
) -> dict[str, object]:
    """Run the full pipeline. ``local_sources`` replaces the named sources with
    (source description, already-available file) pairs - their SHA-256 is still verified.
    ``max_docs_per_source`` > 0 makes a deterministic prefix subset (smoke tests)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(raw_dir)
    fcfg = FilterConfig()
    seen: set[str] = set()
    split_docs: dict[str, list[str]] = {s: [] for s in SPLITS}
    source_records = []
    if local_sources is None:
        pairs: list[tuple[DataSource, Path | None]] = [(SOURCES[n], None) for n in sources]
    else:
        pairs = [(src, p) for src, p in local_sources]
    # process the training pool first so duplicates are removed from the test set, never train
    pairs.sort(key=lambda sp: 0 if sp[0].role == "train_pool" else 1)
    for src, path in pairs:
        if path is not None:
            if sha256_file(path) != src.sha256:
                raise DataError(f"local file for {src.name} does not match its recorded sha256")
        else:
            path = download_source(src, raw)
        docs = split_documents(_read_text(path))
        if max_docs_per_source > 0:
            docs = docs[:max_docs_per_source]
        kept, report = clean_documents(docs, fcfg, seen)
        if src.role == "test":
            split_docs["test"] += kept
        else:
            for d in kept:
                split_docs[split_assignment(d, val_fraction)].append(d)
        rec = asdict(src)
        rec.update({"local_path": str(path), "filter_report": report.as_dict()})
        source_records.append(rec)

    if not split_docs["train"] or not split_docs["val"] or not split_docs["test"]:
        raise DataError(f"empty split after cleaning: { {k: len(v) for k, v in split_docs.items()} }")

    corpus_hash = sha256_file(Path(source_records[0]["local_path"]))
    tok = train_tokenizer(
        iter(split_docs["train"]),
        vocab_size=vocab_size,
        output_dir=tokenizer_dir,
        corpus_name="+".join(r["name"] for r in source_records if r["role"] == "train_pool") + ":train",
        corpus_sha256=corpus_hash,
    )
    split_stats = {}
    for split in SPLITS:
        tokens, offsets = tokenize_documents(tok, split_docs[split])
        np.save(out / f"{split}_tokens.npy", tokens)
        np.save(out / f"{split}_offsets.npy", offsets)
        split_stats[split] = {
            "documents": len(split_docs[split]),
            "tokens": len(tokens),
            "tokens_sha256": sha256_file(out / f"{split}_tokens.npy"),
        }
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "dataset_name": "novarq-tinystories-v1",
        "dataset_version": "1.0.0",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sources": source_records,
        "filter_config": asdict(fcfg),
        "filtering_operations": [
            "split on <|endoftext|> (truncated trailing document of byte-range subsets dropped)",
            "unicode NFC + whitespace normalisation + control-character removal",
            f"length filter [{fcfg.min_chars}, {fcfg.max_chars}] chars",
            f"ascii ratio >= {fcfg.min_ascii_ratio}",
            f"english stopword ratio >= {fcfg.min_english_score}",
            "sensitive-data filter: emails, URLs, phone-like and card-like numbers (document dropped)",
            "exact dedup on normalised text, across all sources (training pool has priority)",
            f"train/val split by sha256(content) with val_fraction={val_fraction}",
            "test split = independent official TinyStories validation file",
        ],
        "tokenizer": {
            "dir": str(tokenizer_dir),
            "name": tok.meta.name,
            "version": tok.meta.version,
            "vocab_size": tok.vocab_size,
            "sha256": tok.fingerprint,
        },
        "splits": split_stats,
        "max_docs_per_source": max_docs_per_source,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def load_split(prepared_dir: str | Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    if split not in SPLITS:
        raise DataError(f"unknown split {split}")
    d = Path(prepared_dir)
    tp, op = d / f"{split}_tokens.npy", d / f"{split}_offsets.npy"
    if not tp.is_file() or not op.is_file():
        raise DataError(f"prepared split '{split}' missing in {d} - run scripts/prepare_data.py")
    tokens = np.load(tp, mmap_mode="r")
    offsets = np.load(op)
    if offsets[-1] != len(tokens) or offsets[0] != 0 or np.any(np.diff(offsets) <= 0):
        raise DataError(f"corrupt offsets for split '{split}'")
    return tokens, offsets


def load_manifest(prepared_dir: str | Path) -> dict[str, object]:
    p = Path(prepared_dir) / "manifest.json"
    if not p.is_file():
        raise DataError(f"manifest missing: {p}")
    data: dict[str, object] = json.loads(p.read_text())
    return data
