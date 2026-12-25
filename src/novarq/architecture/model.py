"""Segment-level decoder-only language models: baseline, recurrent-memory and NOVARQ RIM-1.

All three architectures share the same embedding, block and head code. Every model attends
only within a segment of ``segment_len`` tokens. Models with memory additionally carry a
bounded :class:`MemoryState` from segment s-1 into segment s of the same document.

Information flow for segment s (memory models):
    read uses M_{s-1} (built only from segments < s)  ->  predictions for segment s
    -> write produces M_s from segment s  ->  used only by segments > s.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from novarq.architecture.adaptive_compute import AdaptiveComputeBlock
from novarq.architecture.layers import Block, init_weights
from novarq.architecture.memory import AdaptiveRecurrentMemory, MemoryState
from novarq.config import ModelConfig

IGNORE_INDEX = -100


@dataclass
class ModelOutput:
    logits: Tensor
    loss: Tensor | None = None
    lm_loss: Tensor | None = None
    memory: MemoryState | None = None
    stats: dict[str, float] = field(default_factory=dict)


class SegmentedLanguageModel(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.segment_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers))
        self.memory: AdaptiveRecurrentMemory | None = (
            AdaptiveRecurrentMemory(cfg.d_model, cfg.memory) if cfg.uses_memory else None
        )
        self.act: AdaptiveComputeBlock | None = (
            AdaptiveComputeBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout, cfg.adaptive_compute)
            if cfg.adaptive_compute.enabled
            else None
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        init_weights(self, cfg.n_layers)
        if cfg.tie_embeddings:
            self.head.weight = self.tok_emb.weight
        if self.memory is not None:
            self.memory.reset_parameters()
        self.read_layer = cfg.n_layers - 1 if cfg.memory.read_layer == -1 else cfg.memory.read_layer
        self.act_max_iters_override: int | None = None

    # ------------------------------------------------------------------ helpers
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def initial_memory(self, batch_size: int, device: torch.device | None = None) -> MemoryState | None:
        if self.memory is None:
            return None
        return self.memory.initial_state(batch_size, device)

    def reset_memory(self, state: MemoryState, mask: Tensor) -> MemoryState:
        if self.memory is None:
            raise RuntimeError("model has no memory")
        return self.memory.reset(state, mask)

    def _segment_forward(
        self, ids: Tensor, memory: MemoryState | None, valid: Tensor
    ) -> tuple[Tensor, MemoryState | None, dict[str, Tensor]]:
        t = ids.shape[1]
        pos = torch.arange(t, device=ids.device)
        h = self.drop(self.tok_emb(ids) + self.pos_emb(pos)[None])
        stats: dict[str, Tensor] = {}
        for i, block in enumerate(self.blocks):
            h = block(h)
            if self.memory is not None and memory is not None and i == self.read_layer:
                h, read_stats = self.memory.read(h, memory)
                stats.update(read_stats)
        if self.act is not None:
            h, act_stats = self.act(h, self.act_max_iters_override)
            stats.update(act_stats)
        h = self.ln_f(h)
        logits = self.head(h)
        new_memory = memory
        if self.memory is not None and memory is not None:
            new_memory, write_gate = self.memory.write(h, memory, valid)
            stats["write_gate_mean"] = write_gate
        return logits, new_memory, stats

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
        memory: MemoryState | None = None,
        valid_mask: Tensor | None = None,
    ) -> ModelOutput:
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must be (B, T), got shape {tuple(input_ids.shape)}")
        b, t = input_ids.shape
        if t == 0:
            raise ValueError("input_ids must contain at least one token")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("labels must have the same shape as input_ids")
        if int(input_ids.max()) >= self.cfg.vocab_size or int(input_ids.min()) < 0:
            raise ValueError("input_ids contain ids outside the model vocabulary")
        valid = torch.ones_like(input_ids, dtype=torch.bool) if valid_mask is None else valid_mask.bool()
        seg = self.cfg.segment_len
        agg: dict[str, list[Tensor]] = {}

        if self.memory is None:
            # independent segments: batch them as (B * S, L)
            n_seg = -(-t // seg)
            pad = n_seg * seg - t
            ids = F.pad(input_ids, (0, pad), value=0) if pad else input_ids
            logits, _, _ = self._segment_forward(ids.view(b * n_seg, seg), None, valid.new_ones(b * n_seg, seg))
            logits = logits.view(b, n_seg * seg, -1)[:, :t]
            new_memory = None
        else:
            state = memory if memory is not None else self.memory.initial_state(b, input_ids.device)
            if state.batch_size != b:
                raise ValueError("memory batch size does not match input batch size")
            chunks = []
            for start in range(0, t, seg):
                seg_ids = input_ids[:, start : start + seg]
                seg_valid = valid[:, start : start + seg]
                seg_logits, state_out, stats = self._segment_forward(seg_ids, state, seg_valid)
                if state_out is None:
                    raise RuntimeError("memory model returned no memory state")
                state = state_out
                chunks.append(seg_logits)
                for k, v in stats.items():
                    agg.setdefault(k, []).append(v)
            logits = torch.cat(chunks, dim=1)
            new_memory = state
        out = ModelOutput(logits=logits, memory=new_memory)
        reduced = {k: torch.stack([x.float() for x in v]).mean() for k, v in agg.items()}
        out.stats = {k: float(v.detach()) for k, v in reduced.items()}
        if labels is not None:
            lm_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                labels.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
            loss = lm_loss
            if self.memory is not None and self.cfg.memory.write_sparsity_weight > 0:
                loss = loss + self.cfg.memory.write_sparsity_weight * reduced["write_gate_mean"]
            if self.act is not None:
                loss = loss + self.cfg.adaptive_compute.ponder_cost * reduced["ponder"]
            out.loss = loss
            out.lm_loss = lm_loss
        return out
