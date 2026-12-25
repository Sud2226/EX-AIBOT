"""Document parsing, normalisation, language filtering, sensitive-data filtering, deduplication."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

DOC_SEPARATOR = "<|endoftext|>"

_WS = re.compile(r"[ \t\r\f\v]+")
_MULTI_NL = re.compile(r"\n{3,}")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d\-\s().]{8,}\d)(?!\d)")
_URL = re.compile(r"https?://\S+|www\.\S+")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_ENGLISH_STOPWORDS = frozenset(
    [
        "the",
        "a",
        "an",
        "and",
        "to",
        "of",
        "in",
        "is",
        "was",
        "it",
        "he",
        "she",
        "they",
        "his",
        "her",
        "i",
        "you",
        "on",
        "with",
        "for",
        "that",
        "at",
        "but",
    ]
)


def split_documents(raw: str) -> list[str]:
    """Split a TinyStories-style file on the end-of-text marker. The trailing piece of a byte-range
    subset may be truncated, so it is dropped unless the file ends with a separator."""
    parts = raw.split(DOC_SEPARATOR)
    if not raw.rstrip().endswith(DOC_SEPARATOR):
        parts = parts[:-1]
    return [p for p in parts if p.strip()]


def normalize_text(text: str) -> str:
    """Unicode NFC, unify whitespace, strip control characters, collapse blank lines."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    lines = [_WS.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines).strip()
    return _MULTI_NL.sub("\n\n", text)


def english_score(text: str) -> float:
    """Fraction of word tokens that are common English stopwords (cheap language-ID heuristic)."""
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if not words:
        return 0.0
    return sum(w in _ENGLISH_STOPWORDS for w in words) / len(words)


def ascii_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(ord(c) < 128 for c in text) / len(text)


def contains_sensitive(text: str) -> list[str]:
    hits = []
    if _EMAIL.search(text):
        hits.append("email")
    if _URL.search(text):
        hits.append("url")
    if _CARD.search(text):
        hits.append("card_like_number")
    elif _PHONE.search(text):
        hits.append("phone_like_number")
    return hits


def dedup_key(text: str) -> str:
    canon = re.sub(r"\W+", " ", text.lower()).strip()
    return hashlib.sha1(canon.encode("utf-8"), usedforsecurity=False).hexdigest()


@dataclass
class FilterReport:
    input_docs: int = 0
    kept_docs: int = 0
    excluded: Counter[str] = field(default_factory=Counter)

    def as_dict(self) -> dict[str, object]:
        return {
            "input_docs": self.input_docs,
            "kept_docs": self.kept_docs,
            "excluded": dict(sorted(self.excluded.items())),
        }


@dataclass(frozen=True)
class FilterConfig:
    min_chars: int = 50
    max_chars: int = 20_000
    min_english_score: float = 0.15
    min_ascii_ratio: float = 0.95


def clean_documents(docs: list[str], cfg: FilterConfig, seen: set[str] | None = None) -> tuple[list[str], FilterReport]:
    """Apply normalisation + filters in a fixed order. ``seen`` carries dedup keys across sources
    (e.g. so that test documents duplicated in the training pool are excluded from test)."""
    seen = set() if seen is None else seen
    report = FilterReport(input_docs=len(docs))
    kept: list[str] = []
    for raw in docs:
        doc = normalize_text(raw)
        if len(doc) < cfg.min_chars:
            report.excluded["too_short"] += 1
            continue
        if len(doc) > cfg.max_chars:
            report.excluded["too_long"] += 1
            continue
        if ascii_ratio(doc) < cfg.min_ascii_ratio:
            report.excluded["non_ascii_heavy"] += 1
            continue
        if english_score(doc) < cfg.min_english_score:
            report.excluded["non_english"] += 1
            continue
        sens = contains_sensitive(doc)
        if sens:
            report.excluded["sensitive:" + "+".join(sens)] += 1
            continue
        key = dedup_key(doc)
        if key in seen:
            report.excluded["duplicate"] += 1
            continue
        seen.add(key)
        kept.append(doc)
    report.kept_docs = len(kept)
    return kept, report


def split_assignment(doc: str, val_fraction: float) -> str:
    """Deterministic content-hash split so that membership never depends on file order."""
    h = int(hashlib.sha256(doc.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < val_fraction else "train"
