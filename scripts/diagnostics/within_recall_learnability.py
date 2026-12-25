"""Diagnostic: is the same-segment recall task learnable by this pipeline? (2-layer baseline, recall-only data).

Result on 2026-12-25 (CPU): within-segment EM 0.0 at 250-750 steps, 0.035 at 1000, 0.965 at 1250, 0.975 at 1500
(batch 32) - an abrupt, induction-head-like transition after ~40k recall examples.
"""

import time

import numpy as np
import torch

from novarq.architecture import build_model
from novarq.config import ModelConfig
from novarq.data.dataset import synthetic_to_batch
from novarq.data.prepare import load_split
from novarq.data.synthetic import SyntheticTaskBuilder
from novarq.tokenizer import NovarqTokenizer

torch.set_num_threads(1)
torch.manual_seed(0)
tok = NovarqTokenizer.load("artifacts/tokenizer/novarq-tokenizer-1")
tr, _ = load_split("artifacts/data/tinystories_v1", "train")
b = SyntheticTaskBuilder(tok, np.asarray(tr[:2_000_000]), 64, 1, "train")
m = build_model(
    ModelConfig(architecture="baseline", vocab_size=8192, d_model=128, n_layers=2, n_heads=4, d_ff=512, segment_len=64)
)
opt = torch.optim.AdamW(m.parameters(), 3e-3)
rng = np.random.default_rng(0)
ev = [b.recall(np.random.default_rng(10_000 + i), "within") for i in range(200)]


def acc():
    m.eval()
    with torch.no_grad():
        bt = synthetic_to_batch(ev, 64, 0)
        p = m(bt.input_ids).logits.argmax(-1)
    m.train()
    return np.mean([all(p[i, s.answer_positions] == bt.labels[i, s.answer_positions]) for i, s in enumerate(ev)])


t = time.time()
for step in range(1, 1501):
    bt = synthetic_to_batch([b.recall(rng, "within") for _ in range(32)], 64, 0)
    loss = m(bt.input_ids, labels=bt.labels).loss
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 250 == 0:
        print(step, round(float(loss.detach()), 3), "within EM", acc(), round(time.time() - t), flush=True)
