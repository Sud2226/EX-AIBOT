"""Bounded adaptive computation (ACT-style halting over a shared refinement block).

Established technique: Graves 2016, "Adaptive Computation Time for Recurrent Neural
Networks" (arXiv:1603.08983); applied to transformer depth in Dehghani et al. 2018,
"Universal Transformers" (arXiv:1807.03819).

For each token t and iteration n = 1..N_max:
    x_n = Block(x_{n-1});  h_n = sigmoid(w^T LN(x_n) + b)      (h_n := 0 for n < N_min)
    N_t = min{n : sum_{i<=n} h_i >= threshold}  (or N_max)
    p_n = h_n for n < N_t,  p_{N_t} = R_t = 1 - sum_{i<N_t} h_i
    y_t = sum_n p_n x_{n,t};   ponder_t = N_t + R_t
Causality: x_{n,t} only depends on positions <= t (causal attention), and the loop always runs
at least until every token has halted, so y_t never depends on future tokens.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from novarq.architecture.layers import Block
from novarq.config import AdaptiveComputeConfig


class AdaptiveComputeBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, cfg: AdaptiveComputeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.block = Block(d_model, n_heads, d_ff, dropout)
        self.halt_norm = nn.LayerNorm(d_model)
        self.halt = nn.Linear(d_model, 1)
        nn.init.zeros_(self.halt.weight)
        nn.init.constant_(self.halt.bias, cfg.halt_bias_init)

    def forward(self, x: Tensor, max_iters: int | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        cfg = self.cfg
        n_max = cfg.max_iters if max_iters is None else max(cfg.min_iters, min(max_iters, cfg.max_iters))
        b, t, _ = x.shape
        cum = torch.zeros(b, t, device=x.device, dtype=x.dtype)
        remainder = torch.zeros_like(cum)
        n_updates = torch.zeros_like(cum)
        running = torch.ones(b, t, dtype=torch.bool, device=x.device)
        out = torch.zeros_like(x)
        state = x
        iters_run = 0
        for n in range(1, n_max + 1):
            state = self.block(state)
            iters_run = n
            if n < cfg.min_iters:
                h = torch.zeros_like(cum)
            else:
                h = torch.sigmoid(self.halt(self.halt_norm(state))).squeeze(-1)
            last = n == n_max
            will_halt = running & ((cum + h >= cfg.halt_threshold) | last)
            still = running & ~will_halt
            # p_n: h for continuing tokens, remainder for halting tokens, 0 for halted tokens
            p = torch.where(still, h, torch.zeros_like(h))
            rem_now = torch.where(will_halt, 1.0 - cum, torch.zeros_like(h))
            p = p + rem_now
            out = out + p.unsqueeze(-1) * state
            cum = cum + torch.where(still, h, torch.zeros_like(h))
            remainder = remainder + rem_now
            n_updates = n_updates + running.to(x.dtype)
            running = still
            if not bool(running.any()):
                break
        ponder = (n_updates + remainder).mean()
        stats = {
            "act_mean_iters": n_updates.mean().detach(),
            "act_max_iters": n_updates.max().detach(),
            "act_loop_iters": torch.tensor(float(iters_run)),
            "ponder": ponder,
        }
        return out, stats
