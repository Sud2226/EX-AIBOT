"""Controlled efficiency benchmark: same machine, idle CPU, sequential, fixed thread count.

python scripts/benchmark_efficiency.py --out experiments/results/efficiency_cpu.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from novarq.architecture import build_model
from novarq.config import load_experiment_config

CONFIGS = ["rim0_baseline", "rim0_memory", "rim0_rim", "rim0_rim_act", "rim0_rim_nogate", "rim0_baseline_fullctx"]


def bench(name: str, threads: int, reps: int) -> dict[str, float]:
    cfg = load_experiment_config(Path("configs") / f"{name}.json")
    torch.manual_seed(0)
    model = build_model(cfg.model).eval()
    x = torch.randint(5, cfg.model.vocab_size, (16, 256))
    with torch.no_grad():
        model(x)
        t0 = time.perf_counter()
        for _ in range(reps):
            model(x)
        fwd = (time.perf_counter() - t0) / reps
        model.train()
        opt = torch.optim.AdamW(model.parameters(), 1e-4)
    t1 = time.perf_counter()
    for _ in range(reps):
        out = model(x, labels=x)
        assert out.loss is not None
        out.loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        opt.zero_grad()
    step = (time.perf_counter() - t1) / reps
    return {
        "params": model.num_parameters(),
        "threads": threads,
        "forward_tokens_per_s": 16 * 256 / fwd,
        "train_step_s_16x256": step,
        "train_tokens_per_s": 16 * 256 / step,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="experiments/results/efficiency_cpu.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    res = {n: bench(n, a.threads, a.reps) for n in CONFIGS}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    for n, r in res.items():
        print(f"{n:24s} fwd {r['forward_tokens_per_s']:>9,.0f} tok/s   train step {r['train_step_s_16x256']:.3f} s")


if __name__ == "__main__":
    main()
