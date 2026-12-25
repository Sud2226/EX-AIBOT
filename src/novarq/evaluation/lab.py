"""NOVARQ EVALUATION LAB: language modelling, memory, reasoning, stability and efficiency.

All evaluations run on fixed, deterministic data:
* language modelling on the validation split (model selection) or the independent test split
  (final, confirmatory evaluation - never used for any training or tuning decision);
* synthetic recall / reasoning sets built from held-out entity combinations and the test split's
  filler text (``entity_group='heldout'``).
"""

from __future__ import annotations

import math
import resource
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from novarq.architecture.factory import build_model
from novarq.architecture.model import IGNORE_INDEX, SegmentedLanguageModel
from novarq.config import model_config_from_dict
from novarq.data.dataset import SequentialStoryDataset, collate, synthetic_to_batch
from novarq.data.prepare import load_split
from novarq.data.synthetic import SyntheticSample, SyntheticTaskBuilder, build_eval_set
from novarq.errors import CompatibilityError
from novarq.evaluation.stats import bootstrap_ci
from novarq.tokenizer import NovarqTokenizer
from novarq.training.checkpoint import load_checkpoint


@dataclass
class LoadedModel:
    model: SegmentedLanguageModel
    tokenizer: NovarqTokenizer
    checkpoint: dict[str, Any]
    path: Path


def load_model_for_eval(checkpoint_path: str | Path, tokenizer_dir: str | Path) -> LoadedModel:
    data = load_checkpoint(checkpoint_path)
    tok = NovarqTokenizer.load(tokenizer_dir)
    if data["tokenizer_fingerprint"] != tok.fingerprint:
        raise CompatibilityError("checkpoint was trained with a different tokenizer")
    cfg = model_config_from_dict(data["model_config"])
    if cfg.vocab_size != tok.vocab_size:
        raise CompatibilityError("model vocab size does not match tokenizer")
    model = build_model(cfg)
    model.load_state_dict(data["model"])
    model.eval()
    return LoadedModel(model, tok, data, Path(checkpoint_path))


@torch.no_grad()
def language_modeling(
    model: SegmentedLanguageModel,
    tokens: np.ndarray,
    offsets: np.ndarray,
    n_tokens: int,
    pad_id: int,
    max_samples: int = 2000,
    batch_size: int = 32,
    report_segment_len: int | None = None,
) -> dict[str, Any]:
    ds = SequentialStoryDataset(tokens, offsets, n_tokens, pad_id)
    idx = list(range(min(len(ds), max_samples)))
    loader = DataLoader(torch.utils.data.Subset(ds, idx), batch_size=batch_size, collate_fn=collate)
    total, count, correct = 0.0, 0, 0
    seg = report_segment_len or model.cfg.segment_len  # loss is reported per *layout* segment
    pos_loss: dict[int, float] = defaultdict(float)
    pos_count: dict[int, int] = defaultdict(int)
    for b in loader:
        out = model(b.input_ids, valid_mask=b.valid)
        mask = b.labels != IGNORE_INDEX
        lp = torch.nn.functional.cross_entropy(
            out.logits.float().transpose(1, 2), b.labels.clamp_min(0), reduction="none"
        )
        lp = lp * mask
        total += float(lp.sum())
        count += int(mask.sum())
        correct += int(((out.logits.argmax(-1) == b.labels) & mask).sum())
        # loss per segment index: does memory help later segments?
        for s in range(0, n_tokens, seg):
            k = s // seg
            pos_loss[k] += float(lp[:, s : s + seg].sum())
            pos_count[k] += int(mask[:, s : s + seg].sum())
    loss = total / max(1, count)
    return {
        "samples": len(idx),
        "tokens": count,
        "cross_entropy": loss,
        "perplexity": math.exp(min(loss, 50.0)),
        "next_token_accuracy": correct / max(1, count),
        "loss_by_segment": {str(k): pos_loss[k] / max(1, pos_count[k]) for k in sorted(pos_loss)},
    }


@torch.no_grad()
def synthetic_accuracy(
    model: SegmentedLanguageModel, samples: list[SyntheticSample], n_tokens: int, pad_id: int, batch_size: int = 32
) -> tuple[dict[str, Any], dict[str, list[int]]]:
    """Teacher-forced argmax accuracy on answer tokens. Returns aggregate metrics and per-item
    exact-match vectors (for paired statistical comparison between models)."""
    groups: dict[str, list[int]] = defaultdict(list)
    token_hits: dict[str, list[int]] = defaultdict(list)
    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        b = synthetic_to_batch(chunk, n_tokens, pad_id)
        pred = model(b.input_ids, valid_mask=b.valid).logits.argmax(-1)
        for i, s in enumerate(chunk):
            pos = torch.as_tensor(s.answer_positions)
            hits = (pred[i, pos] == b.labels[i, pos]).int().tolist()
            key = f"{s.kind}/{s.variant}/d{s.distance}" if s.kind == "recall" else f"{s.kind}/{s.variant}"
            if s.kind == "recall":
                groups[key].append(int(all(hits)))
                token_hits[key] += hits
            else:
                groups[key] += hits  # each reasoning answer token is an item
                token_hits[key] += hits
    metrics: dict[str, Any] = {}
    for key, vals in sorted(groups.items()):
        arr = np.asarray(vals, dtype=float)
        lo, hi = bootstrap_ci(arr)
        entry: dict[str, Any] = {"n": len(vals), "ci95": [lo, hi]}
        if key.startswith("recall"):
            entry["exact_match"] = float(arr.mean())
            entry["digit_accuracy"] = float(np.mean(token_hits[key]))
        else:
            entry["token_accuracy"] = float(arr.mean())
        metrics[key] = entry
    cross = [v for k, vs in groups.items() if k.startswith("recall") and "/within/" not in k for v in vs]
    within = [v for k, vs in groups.items() if "/within/" in k for v in vs]
    metrics["summary"] = {
        "cross_segment_exact_match": float(np.mean(cross)) if cross else None,
        "cross_segment_ci95": list(bootstrap_ci(np.asarray(cross, dtype=float))) if cross else None,
        "within_segment_exact_match": float(np.mean(within)) if within else None,
        "chance_exact_match": 0.001,
    }
    return metrics, dict(groups)


@torch.no_grad()
def stability_checks(model: SegmentedLanguageModel, n_tokens: int, vocab: int) -> dict[str, Any]:
    """Causality + streaming consistency + memory bound/isolation checks on random inputs."""
    g = torch.Generator().manual_seed(0)
    x = torch.randint(5, vocab, (2, n_tokens), generator=g)
    full = model(x)
    # causality: perturb the second half, earlier logits must not change
    x2 = x.clone()
    cut = n_tokens // 2 + 3
    x2[:, cut:] = torch.randint(5, vocab, (2, n_tokens - cut), generator=g)
    pert = model(x2)
    causal_max_diff = float((full.logits[:, :cut] - pert.logits[:, :cut]).abs().max())
    res: dict[str, Any] = {"causality_max_abs_diff": causal_max_diff, "causality_ok": causal_max_diff < 1e-4}
    if model.memory is not None:
        seg = model.cfg.segment_len
        state = model.initial_memory(2)
        parts = []
        for s in range(0, n_tokens, seg):
            o = model(x[:, s : s + seg], memory=state)
            state = o.memory
            parts.append(o.logits)
        stream_diff = float((torch.cat(parts, 1) - full.logits).abs().max())
        if full.memory is None:
            raise RuntimeError("memory model returned no memory state")
        res.update(
            {
                "streaming_max_abs_diff": stream_diff,
                "streaming_consistent": stream_diff < 1e-4,
                "memory_abs_max": float(full.memory.slots.abs().max()),
                "memory_bounded": bool(full.memory.slots.abs().max() <= 1.0 + 1e-5),
                "memory_state_floats": int(full.memory.slots[0].numel()),
            }
        )
        # isolation: row 1's outputs do not depend on row 0's content
        x3 = x.clone()
        x3[0] = torch.randint(5, vocab, (n_tokens,), generator=g)
        iso = float((model(x3).logits[1] - full.logits[1]).abs().max())
        res.update({"batch_isolation_max_abs_diff": iso, "batch_isolation_ok": iso < 1e-4})
    return res


@torch.no_grad()
def efficiency(
    model: SegmentedLanguageModel, n_tokens: int, vocab: int, batch_size: int = 16, reps: int = 3
) -> dict[str, Any]:
    x = torch.randint(5, vocab, (batch_size, n_tokens))
    model(x)  # warm-up
    t0 = time.perf_counter()
    for _ in range(reps):
        model(x)
    dt = (time.perf_counter() - t0) / reps
    one = torch.randint(5, vocab, (1, model.cfg.segment_len))
    t1 = time.perf_counter()
    for _ in range(reps):
        model(one)
    seg_latency = (time.perf_counter() - t1) / reps
    return {
        "forward_tokens_per_s": batch_size * n_tokens / dt,
        "segment_latency_ms": seg_latency * 1000,
        "approx_forward_flops_per_token": 2 * model.num_parameters(),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "parameters": model.num_parameters(),
    }


def build_recall_suite(
    tok: NovarqTokenizer,
    prepared_dir: str | Path,
    split: str,
    segment_len: int,
    segments: int,
    per_variant: int,
    seed: int,
) -> list[SyntheticSample]:
    tokens, _ = load_split(prepared_dir, split)
    group = "heldout" if split == "test" else "train"
    builder = SyntheticTaskBuilder(tok, np.asarray(tokens), segment_len, segments, group)
    return build_eval_set(builder, seed=seed, per_variant=per_variant)


def full_evaluation(
    checkpoint_path: str | Path,
    tokenizer_dir: str | Path,
    prepared_dir: str | Path,
    split: str = "val",
    segments: int = 4,
    segment_len: int = 64,
    per_variant: int = 200,
    lm_samples: int = 2000,
    seed: int = 777,
) -> tuple[dict[str, Any], dict[str, list[int]]]:
    """Evaluate a checkpoint. Every model is evaluated on the same 64x4-token samples, whatever its
    own segment length, so matched comparisons see identical inputs."""
    lm = load_model_for_eval(checkpoint_path, tokenizer_dir)
    n_tokens = segment_len * segments
    tokens, offsets = load_split(prepared_dir, split)
    torch.manual_seed(0)
    report: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "split": split,
        "model_config": lm.checkpoint["model_config"],
        "step": lm.checkpoint["step"],
        "parameters": lm.model.num_parameters(),
        "eval_layout": {"segment_len": segment_len, "segments": segments, "n_tokens": n_tokens},
    }
    report["language_modeling"] = language_modeling(
        lm.model, tokens, offsets, n_tokens, lm.tokenizer.pad_id, lm_samples, report_segment_len=segment_len
    )
    suite = build_recall_suite(lm.tokenizer, prepared_dir, split, segment_len, segments, per_variant, seed)
    syn, items = synthetic_accuracy(lm.model, suite, n_tokens, lm.tokenizer.pad_id)
    report["memory_and_reasoning"] = syn
    report["stability"] = stability_checks(lm.model, n_tokens, lm.tokenizer.vocab_size)
    report["efficiency"] = efficiency(lm.model, n_tokens, lm.tokenizer.vocab_size)
    if lm.model.memory is not None:
        report["memory_config"] = lm.checkpoint["model_config"]["memory"]
    return report, items
