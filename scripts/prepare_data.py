"""Prepare the NOVARQ dataset and train NOVARQ TOKENIZER-1.

Usage:
    python scripts/prepare_data.py --out artifacts/data/tinystories_v1 \
        --tokenizer artifacts/tokenizer/novarq-tokenizer-1 --vocab-size 8192
    python scripts/prepare_data.py --smoke   # tiny deterministic subset for CI / smoke tests
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from novarq.data.prepare import prepare_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="artifacts/data/tinystories_v1")
    ap.add_argument("--raw", default="artifacts/raw")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer/novarq-tokenizer-1")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--max-docs", type=int, default=0, help="deterministic prefix subset per source")
    ap.add_argument("--smoke", action="store_true", help="use a 2000-document subset per source")
    args = ap.parse_args()
    max_docs = 2000 if args.smoke and args.max_docs == 0 else args.max_docs
    manifest = prepare_dataset(
        output_dir=Path(args.out),
        raw_dir=Path(args.raw),
        tokenizer_dir=Path(args.tokenizer),
        vocab_size=args.vocab_size,
        max_docs_per_source=max_docs,
    )
    print(json.dumps({"splits": manifest["splits"], "tokenizer": manifest["tokenizer"]}, indent=2))


if __name__ == "__main__":
    main()
