"""Diagnostic D-2: can the memory carry an exact fact across segments when trained on recall only?

Design and decision rule: research/hypotheses/d2_memory_capacity.md (written before any run).

    python scripts/diagnostics/memory_fact_capacity.py --data artifacts/data/tinystories_v1 \
        --tokenizer artifacts/tokenizer/novarq-tokenizer-1 --out artifacts/d2
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from novarq.architecture import build_model
from novarq.config import load_experiment_config
from novarq.data.dataset import synthetic_to_batch
from novarq.data.prepare import load_split
from novarq.data.synthetic import SyntheticTaskBuilder, build_eval_set
from novarq.evaluation.lab import synthetic_accuracy
from novarq.tokenizer import NovarqTokenizer

CROSS_VARIANTS = ("single", "multi", "overwrite")
WITHIN_SHARE = 0.25
SEGMENT_LEN, SEGMENTS = 64, 4


def verdict(arch: str, within: float, cross: float) -> str:
    """The pre-registered reading of one model's held-out exact match."""
    if arch == "baseline":
        return "control ok" if cross <= 0.05 else "LEAKAGE: D-2 is void"
    if within < 0.50:
        return "invalid: task format not learned"
    if cross >= 0.50:
        return "memory CAN carry exact facts"
    if cross <= 0.05:
        return "memory does NOT carry exact facts at this budget"
    return "partial: no conclusion"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--archs", nargs="+", default=["baseline", "memory", "rim"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--per-variant", type=int, default=200)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = NovarqTokenizer.load(args.tokenizer)
    train_tokens = np.asarray(load_split(args.data, "train")[0][:2_000_000])
    test_tokens = np.asarray(load_split(args.data, "test")[0][:2_000_000])
    train_b = SyntheticTaskBuilder(tok, train_tokens, SEGMENT_LEN, SEGMENTS, "train")
    held_b = SyntheticTaskBuilder(tok, test_tokens, SEGMENT_LEN, SEGMENTS, "heldout")
    recall = ("single", "multi", "overwrite", "within")
    monitor = build_eval_set(train_b, seed=555, per_variant=50, variants=recall)
    final = build_eval_set(held_b, seed=777, per_variant=args.per_variant, variants=recall)
    n_tokens = SEGMENT_LEN * SEGMENTS
    results: dict[str, Any] = {}

    for arch in args.archs:
        cfg = load_experiment_config(f"configs/gpu1_{arch}_s1234.json").model
        torch.manual_seed(args.seed)
        model = build_model(cfg).to(args.device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
        warmup = max(1, min(200, args.steps // 10))

        def lr_factor(step: int, warmup: int = warmup) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, args.steps - warmup)
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
        rng = np.random.default_rng(args.seed)  # same sample sequence for every model
        start = time.time()

        def evaluate(samples: list[Any], model: Any = model) -> dict[str, Any]:
            model.eval()
            with torch.no_grad():
                metrics, _ = _accuracy_on_device(model, samples, n_tokens, tok.pad_id, args.device)
            model.train()
            return metrics

        for step in range(1, args.steps + 1):
            samples = []
            for _ in range(args.batch):
                v = "within" if rng.random() < WITHIN_SHARE else CROSS_VARIANTS[int(rng.integers(0, 3))]
                samples.append(train_b.recall(rng, v))
            b = synthetic_to_batch(samples, n_tokens, tok.pad_id).to(torch.device(args.device))
            loss = model(b.input_ids, labels=b.labels, valid_mask=b.valid).loss
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"{arch}: non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 500 == 0 or step == args.steps:
                s = evaluate(monitor)["summary"]
                eta = (args.steps - step) * (time.time() - start) / step / 60
                print(
                    f"[{arch}] step {step}/{args.steps} loss {float(loss.detach()):.3f} "
                    f"same-segment {s['within_segment_exact_match']:.3f} "
                    f"cross-segment {s['cross_segment_exact_match']:.3f} | ETA {eta:.0f} min",
                    flush=True,
                )
        metrics = evaluate(final)
        within = metrics["summary"]["within_segment_exact_match"]
        cross = metrics["summary"]["cross_segment_exact_match"]
        results[arch] = {
            "steps": args.steps,
            "batch": args.batch,
            "seed": args.seed,
            "within": within,
            "cross": cross,
            "verdict": verdict(arch, within, cross),
            "metrics": metrics,
        }
        (out / "d2_results.json").write_text(json.dumps(results, indent=2) + "\n")

    print("\n=== D-2 RESULT (held-out entities) ===")
    for arch, r in results.items():
        per = {
            k.removeprefix("recall/"): round(v["exact_match"], 3)
            for k, v in r["metrics"].items()
            if k.startswith("recall/")
        }
        print(f"{arch:8s} same-segment {r['within']:.3f} | cross-segment {r['cross']:.3f} | {r['verdict']}")
        print(f"         by variant/distance: {per}")


def _accuracy_on_device(
    model: Any, samples: list[Any], n_tokens: int, pad_id: int, device: str
) -> tuple[dict[str, Any], dict[str, list[int]]]:
    """``synthetic_accuracy`` builds CPU batches, so score on a CPU copy of the model's outputs."""

    class OnDevice:
        def __call__(self, ids: torch.Tensor, valid_mask: torch.Tensor) -> Any:
            res = model(ids.to(device), valid_mask=valid_mask.to(device))
            res.logits = res.logits.cpu()
            return res

    return synthetic_accuracy(OnDevice(), samples, n_tokens, pad_id)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
