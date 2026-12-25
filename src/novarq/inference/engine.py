"""Local inference engine with explicit, per-session memory lifecycle.

* A checkpoint is only loaded together with the tokenizer it was trained with (fingerprint check).
* Each :class:`InferenceSession` owns its memory state; sessions never share memory.
* Tokens are processed in segments of ``segment_len``. When the current segment is full it is
  committed to memory (memory models) and a new segment starts. Baseline models simply lose
  everything outside the current segment - exactly their training-time context limit.
* No hardcoded answers and no external model fallback: every output token is sampled from the
  loaded network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from novarq.architecture.factory import build_model
from novarq.architecture.memory import MemoryState
from novarq.architecture.model import SegmentedLanguageModel
from novarq.config import model_config_from_dict
from novarq.errors import CompatibilityError
from novarq.tokenizer import NovarqTokenizer
from novarq.training.checkpoint import load_checkpoint


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 64
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    stop_at_eos: bool = True

    def validate(self) -> None:
        if not 1 <= self.max_new_tokens <= 4096:
            raise ValueError("max_new_tokens must be in [1, 4096]")
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0 (0 = greedy)")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0 (0 = disabled)")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")


def sample_next(logits: torch.Tensor, cfg: GenerationConfig, generator: torch.Generator | None = None) -> torch.Tensor:
    """Sample next-token ids from (B, V) logits with temperature, top-k and nucleus (top-p)."""
    if cfg.temperature == 0:
        return logits.argmax(-1)
    logits = logits.float() / cfg.temperature
    if cfg.top_k > 0:
        k = min(cfg.top_k, logits.shape[-1])
        kth = torch.topk(logits, k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if cfg.top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True, dim=-1)
        probs = sorted_logits.softmax(-1)
        cum = probs.cumsum(-1)
        remove = cum - probs > cfg.top_p  # keep the smallest prefix with mass >= top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    probs = logits.softmax(-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


@dataclass
class InferenceSession:
    """One conversation. Holds committed memory and the tokens of the current open segment."""

    engine: NovarqEngine
    memory: MemoryState | None = None
    segment: list[int] = field(default_factory=list)
    segments_committed: int = 0

    def reset(self) -> None:
        """Explicit memory reset (start of a new, unrelated conversation)."""
        self.memory = self.engine.model.initial_memory(1)
        self.segment = []
        self.segments_committed = 0

    def _commit(self) -> None:
        m = self.engine.model
        if m.memory is not None and self.segment:
            ids = torch.tensor([self.segment])
            with torch.no_grad():
                self.memory = m(ids, memory=self.memory).memory
            self.segments_committed += 1
        self.segment = []

    def feed(self, ids: list[int]) -> None:
        L = self.engine.model.cfg.segment_len
        for t in ids:
            if len(self.segment) == L:
                self._commit()
            self.segment.append(int(t))

    @torch.no_grad()
    def _next_logits(self) -> torch.Tensor:
        m = self.engine.model
        ids = torch.tensor([self.segment])
        logits: torch.Tensor = m(ids, memory=self.memory).logits[:, -1]
        return logits

    def generate(self, prompt: str, cfg: GenerationConfig, seed: int | None = None) -> str:
        cfg.validate()
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        tok = self.engine.tokenizer
        self.feed(tok.encode(prompt) if self.segment or self.segments_committed else tok.encode(prompt, add_bos=True))
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        out: list[int] = []
        L = self.engine.model.cfg.segment_len
        for _ in range(cfg.max_new_tokens):
            if len(self.segment) == L:
                last = self.segment[-1]
                self._commit()  # memory models write the full segment; baselines drop it
                self.segment = [last]
            nxt = int(sample_next(self._next_logits(), cfg, gen)[0])
            if cfg.stop_at_eos and nxt == tok.eos_id:
                break
            out.append(nxt)
            self.segment.append(nxt)
        return tok.decode(out)


class NovarqEngine:
    def __init__(self, model: SegmentedLanguageModel, tokenizer: NovarqTokenizer, info: dict[str, Any]) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.info = info

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, tokenizer_dir: str | Path) -> NovarqEngine:
        data = load_checkpoint(checkpoint)
        tok = NovarqTokenizer.load(tokenizer_dir)
        if data.get("tokenizer_fingerprint") != tok.fingerprint:
            raise CompatibilityError(
                "tokenizer fingerprint mismatch: this checkpoint was trained with a different "
                "tokenizer - refusing to load"
            )
        cfg = model_config_from_dict(data["model_config"])
        if cfg.vocab_size != tok.vocab_size:
            raise CompatibilityError("model vocab size != tokenizer vocab size")
        model = build_model(cfg)
        model.load_state_dict(data["model"], strict=True)
        info = {
            "model_name": cfg.model_name,
            "model_version": data.get("model_version"),
            "architecture": cfg.architecture,
            "parameters": model.num_parameters(),
            "step": data.get("step"),
            "tokens_seen": data.get("tokens_seen"),
            "trained": bool(data.get("trained")) and int(data.get("step", 0)) > 0,
            "checkpoint": str(checkpoint),
            "status_label": "EXPERIMENTAL RESEARCH CHECKPOINT (tiny model trained on children's stories)",
        }
        return cls(model, tok, info)

    def new_session(self) -> InferenceSession:
        s = InferenceSession(self)
        s.reset()
        return s

    @torch.no_grad()
    def generate_batch(self, prompts: list[str], cfg: GenerationConfig, seed: int | None = None) -> list[str]:
        """Independent sessions per prompt (memory never shared between prompts)."""
        return [self.new_session().generate(p, cfg, None if seed is None else seed + i) for i, p in enumerate(prompts)]
