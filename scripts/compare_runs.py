"""Build the matched-comparison tables (markdown + JSON) from evaluated runs.

    python scripts/compare_runs.py --split test --out experiments/results/rim0_comparison_test
    python scripts/compare_runs.py --split val  --out experiments/results/rim0_comparison_val

Reads ``<run>/eval/report_<split>.json`` and ``items_<split>.json`` for every run directory given
(default: every directory under artifacts/runs and artifacts/research_sandbox/runs with a report).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from novarq.evaluation.stats import mcnemar_exact, paired_bootstrap, seed_summary

PAIRS = [
    ("{p}-baseline-{s}", "{p}-memory-{s}"),
    ("{p}-baseline-{s}", "{p}-rim-{s}"),
    ("{p}-memory-{s}", "{p}-rim-{s}"),
]


def cross_items(items: dict[str, list[int]]) -> list[int]:
    return [v for k in sorted(items) if k.startswith("recall/") and "/within/" not in k for v in items[k]]


def load(run_dir: Path, split: str) -> tuple[dict[str, Any], dict[str, list[int]]] | None:
    r, i = run_dir / "eval" / f"report_{split}.json", run_dir / "eval" / f"items_{split}.json"
    if not r.is_file() or not i.is_file():
        return None
    return json.loads(r.read_text()), json.loads(i.read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="rim0", help="run-name prefix of the matched comparison (rim0, gpu1, ...)")
    args = ap.parse_args()
    dirs = (
        [Path(r) for r in args.runs]
        if args.runs
        else sorted(
            [*Path("artifacts/runs").glob(f"{args.prefix}-*"), *Path("artifacts/research_sandbox/runs").glob("*")]
        )
    )
    data = {d.name: x for d in dirs if (x := load(d, args.split)) is not None}
    rows = []
    for name, (rep, _items) in data.items():
        lm, syn, st = rep["language_modeling"], rep["memory_and_reasoning"], rep["stability"]
        rows.append(
            {
                "run": name,
                "arch": rep["model_config"]["architecture"],
                "params": rep["parameters"],
                "ce": lm["cross_entropy"],
                "ppl": lm["perplexity"],
                "acc": lm["next_token_accuracy"],
                "ce_seg0": lm["loss_by_segment"]["0"],
                "ce_seg1_3": sum(lm["loss_by_segment"].get(k, float("nan")) for k in ("1", "2", "3")) / 3,
                "cross_em": syn["summary"]["cross_segment_exact_match"],
                "cross_ci": syn["summary"]["cross_segment_ci95"],
                "within_em": syn["summary"]["within_segment_exact_match"],
                "arith": syn.get("reasoning/arith", {}).get("token_accuracy"),
                "order": syn.get("reasoning/order", {}).get("token_accuracy"),
                "tok_s": rep["efficiency"]["forward_tokens_per_s"],
                "stable": all(v for k, v in st.items() if isinstance(v, bool)),
                "per_variant": {k: v.get("exact_match") for k, v in syn.items() if k.startswith("recall/")},
            }
        )
    paired = []
    for seed in ("s1234", "s2025"):
        for a, b in PAIRS:
            ra, rb = a.format(p=args.prefix, s=seed), b.format(p=args.prefix, s=seed)
            if ra in data and rb in data:
                ia, ib = cross_items(data[ra][1]), cross_items(data[rb][1])
                ce_a = data[ra][0]["language_modeling"]["cross_entropy"]
                ce_b = data[rb][0]["language_modeling"]["cross_entropy"]
                paired.append(
                    {
                        "a": ra,
                        "b": rb,
                        "cross_em_diff": paired_bootstrap(ia, ib),
                        "mcnemar": mcnemar_exact(ia, ib),
                        "ce_diff_b_minus_a": ce_b - ce_a,
                    }
                )
    seeds: dict[str, Any] = {}
    for arch in ("baseline", "memory", "rim"):
        runs = [r for r in rows if r["run"] in (f"{args.prefix}-{arch}-s1234", f"{args.prefix}-{arch}-s2025")]
        if runs:
            seeds[arch] = {
                "runs": [r["run"] for r in runs],
                "ce": seed_summary([r["ce"] for r in runs]),
                "ce_seg1_3": seed_summary([r["ce_seg1_3"] for r in runs]),
                "cross_em": seed_summary([r["cross_em"] for r in runs]),
            }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(
        json.dumps({"split": args.split, "rows": rows, "paired": paired, "seeds": seeds}, indent=2) + "\n"
    )
    lines = [
        f"## {args.prefix} comparison ({args.split} split)",
        "",
        "| run | arch | params | CE | PPL | next-tok acc | CE seg0 | CE seg1-3 | cross-seg EM [95% CI] "
        "| same-seg EM | arith acc | order acc | fwd tok/s | stability |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        ci = r["cross_ci"] or [float("nan"), float("nan")]
        lines.append(
            f"| {r['run']} | {r['arch']} | {r['params']:,} | {r['ce']:.4f} | {r['ppl']:.2f} | {r['acc']:.4f} "
            f"| {r['ce_seg0']:.4f} | {r['ce_seg1_3']:.4f} | {r['cross_em']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] "
            f"| {r['within_em']:.3f} | {r['arith']:.3f} | {r['order']:.3f} | {r['tok_s']:,.0f} "
            f"| {'pass' if r['stable'] else 'FAIL'} |"
        )
    if paired:
        lines += [
            "",
            "### Paired comparisons (same items)",
            "",
            "| A | B | Δ cross-seg EM (B−A) [95% CI] | McNemar p | Δ CE (B−A, nats) |",
            "|---|---|---|---|---|",
        ]
        for p in paired:
            d = p["cross_em_diff"]
            lines.append(
                f"| {p['a']} | {p['b']} | {d['mean_diff']:+.4f} [{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}] "
                f"| {p['mcnemar']['p_value']:.3g} | {p['ce_diff_b_minus_a']:+.4f} |"
            )
    if seeds:
        lines += [
            "",
            "### Seed summary (mean ± sd)",
            "",
            "| arch | n | CE | CE seg1-3 | cross-seg EM |",
            "|---|---|---|---|---|",
        ]
        for arch, s in seeds.items():
            lines.append(
                f"| {arch} | {s['ce']['n_seeds']} | {s['ce']['mean']:.4f} ± {s['ce']['std']:.4f} "
                f"| {s['ce_seg1_3']['mean']:.4f} ± {s['ce_seg1_3']['std']:.4f} "
                f"| {s['cross_em']['mean']:.4f} ± {s['cross_em']['std']:.4f} |"
            )
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
