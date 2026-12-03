"""Autoregressive semantic planner with context-aware chain-of-thought.

Paper reference: Sec. 3.2, Eq. (1), Appendix A.  The official planner is
Tar-7B/Qwen2.5-7B.  This module implements the same sequence format, visual
token vocabulary, CoT placement, duration conditioning, stochastic token
perturbation and sampling temperatures with a small causal transformer trained
from scratch.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .config import PlannerConfig
from .data import Subject
from .text import SPECIAL_TOKENS, TextTokenizer

SYSTEM_PROMPT = "You are a helpful assistant."
INITIAL_USER = "Generate a continuous sequence of video frames based on the following instruction:"
NEXT_USER = "Continue the video frames based on the updated instruction:"


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class Rotary1D(nn.Module):
    def __init__(self, dim: int, max_len: int, base: float = 10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def apply(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # x: [B,H,N,D], positions: [N] or [B,N]
        cos = self.cos[positions].to(x.dtype)
        sin = self.sin[positions].to(x.dtype)
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)
        if cos.ndim == 2:
            cos = cos[None, None]
            sin = sin[None, None]
        else:
            cos = cos[:, None]
            sin = sin[:, None]
        return x * cos + _rotate_half(x) * sin


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = dropout
        self.rope = Rotary1D(self.head_dim, 4096)

    def forward(self, x: torch.Tensor, past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
                use_cache: bool = False) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        b, n, _ = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        start = 0 if past_kv is None else past_kv[0].shape[2]
        pos = torch.arange(start, start + n, device=x.device)
        q = self.rope.apply(q, pos)
        k = self.rope.apply(k, pos)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v) if use_cache else None
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
        total = k.shape[2]
        mask = torch.ones(n, total, dtype=torch.bool, device=x.device).tril(diagonal=start)
        scores = scores.masked_fill(~mask[None, None], torch.finfo(scores.dtype).min)
        attn = scores.softmax(-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, -1)
        return self.out(out), new_kv


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, past_kv=None, use_cache=False):
        h, kv = self.attn(self.norm1(x), past_kv, use_cache)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, kv


class CausalTransformer(nn.Module):
    def __init__(self, vocab_size: int, config: PlannerConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(vocab_size, config.d_model)
        self.blocks = nn.ModuleList([CausalBlock(config.d_model, config.n_heads, config.dropout)
                                     for _ in range(config.n_layers)])
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, vocab_size, bias=False)
        self.head.weight = self.embed.weight  # tied embeddings

    def forward(self, input_ids: torch.Tensor, past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
                use_cache: bool = False) -> dict[str, Any]:
        x = self.embed(input_ids)
        new_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, None if past_kv is None else past_kv[i], use_cache)
            if use_cache:
                new_kv.append(kv)
        x = self.norm(x)
        logits = self.head(x)
        return {"logits": logits, "past_kv": new_kv if use_cache else None}


class SemanticPlanner(nn.Module):
    def __init__(self, config: PlannerConfig, vocab_size: int, tokenizer: TextTokenizer,
                 visual_codebook: torch.Tensor | None = None):
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer
        self.visual_offset = vocab_size
        self.vocab_size = vocab_size + config.visual_vocab
        self.model = CausalTransformer(self.vocab_size, config)
        self.visual_vocab = config.visual_vocab
        self.visual_tokens_per_chunk = config.visual_tokens_per_chunk
        if visual_codebook is not None:
            with torch.no_grad():
                self.model.embed.weight[self.visual_offset:].copy_(visual_codebook)

    # ---------- sequence construction ----------
    def _ids(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def _visual_block(self, tokens: list[int]) -> list[int]:
        return ([self.tokenizer.stoi["<vstart>"], self.tokenizer.stoi["<S2>"]]
                + [self.visual_offset + int(t) for t in tokens]
                + [self.tokenizer.stoi["<vend>"]])

    def _assistant_prefix(self) -> list[int]:
        return [self.tokenizer.stoi["<im_start>"], self.tokenizer.stoi["assistant"]]

    def build_sequence(self, sample: dict[str, Any], visual_tokens: torch.Tensor,
                       include_duration: bool | None = None,
                       perturb: bool = False, codebook: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Build one multi-event training sequence and assistant-only labels."""
        ids: list[int] = []
        labels: list[int] = []
        visual_mask: list[bool] = []

        def add(tokens: list[int], supervise: bool) -> None:
            ids.extend(tokens)
            labels.extend(tokens if supervise else [-100] * len(tokens))
            visual_mask.extend([False] * len(tokens))

        def add_visual(tokens: list[int]) -> None:
            block = self._visual_block(tokens)
            ids.extend(block)
            labels.extend(block)
            visual_mask.extend([True, True] + [True] * len(tokens) + [True])

        add([self.tokenizer.stoi["<im_start>"], self.tokenizer.stoi["system"]] + self._ids(SYSTEM_PROMPT)
            + [self.tokenizer.stoi["<im_end>"]], False)

        chunk_cursor = 0
        for m, instruction in enumerate(sample["instructions"]):
            use_duration = include_duration if include_duration is not None else (m % 2 == 0)
            user = (INITIAL_USER if m == 0 else NEXT_USER) + " " + instruction
            if use_duration:
                user += f" <duration> {8} seconds </duration>"
            add([self.tokenizer.stoi["<im_start>"], self.tokenizer.stoi["user"]] + self._ids(user)
                + [self.tokenizer.stoi["<im_end>"]], False)
            add(self._assistant_prefix(), True)
            if m > 0:
                reasoning = sample["reasonings"][m]
                add([self.tokenizer.stoi[" thinking"]] + self._ids(reasoning)
                    + [self.tokenizer.stoi["</think>"]], True)
            n_chunks = self.config.visual_tokens_per_chunk
            event_chunks = visual_tokens.shape[0] // len(sample["instructions"])
            for c in range(event_chunks):
                add_visual(visual_tokens[chunk_cursor].tolist())
                chunk_cursor += 1
            # event boundary token, supervised only when duration is provided
            if use_duration:
                add([self.tokenizer.stoi["<im_end>"]], True)

        ids_t = torch.tensor(ids, dtype=torch.long)
        labels_t = torch.tensor(labels, dtype=torch.long)
        visual_mask_t = torch.tensor(visual_mask, dtype=torch.bool)
        if perturb and codebook is not None:
            ids_t = self.perturb_visual_tokens(ids_t, visual_mask_t, codebook)
        return {"input_ids": ids_t, "labels": labels_t, "visual_mask": visual_mask_t}

    def perturb_visual_tokens(self, ids: torch.Tensor, visual_mask: torch.Tensor,
                              codebook: torch.Tensor) -> torch.Tensor:
        """Replace visual input tokens by a random top-k cosine neighbor (Appendix A)."""
        ids = ids.clone()
        code = F.normalize(codebook.float(), dim=-1)
        positions = torch.where(visual_mask)[0]
        for pos in positions.tolist():
            if torch.rand(()) > self.config.perturb_prob:
                continue
            tok = int(ids[pos]) - self.visual_offset
            if tok < 0:
                continue
            sim = code @ code[tok]
            top = sim.topk(min(self.config.perturb_topk, sim.numel())).indices
            choice = top[torch.randint(0, len(top), (1,))].item()
            ids[pos] = self.visual_offset + choice
        return ids

    # ---------- training ----------
    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.model(input_ids)
        logits = out["logits"][:, :-1]
        target = labels[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                               ignore_index=-100)
        with torch.no_grad():
            pred = logits.argmax(-1)
            mask = target.ne(-100)
            acc = (pred[mask] == target[mask]).float().mean() if mask.any() else torch.tensor(0.0)
        return {"loss": loss, "logits": out["logits"], "accuracy": acc}

    # ---------- inference ----------
    @torch.no_grad()
    def _sample(self, logits: torch.Tensor, temperature: float, top_p: float | None = None,
                allowed: torch.Tensor | None = None) -> int:
        logits = logits.float() / max(temperature, 1e-6)
        if allowed is not None:
            logits = logits.masked_fill(~allowed, -float("inf"))
        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_idx = logits.sort(descending=True)
            probs = sorted_logits.softmax(-1)
            cumulative = probs.cumsum(-1)
            keep = cumulative <= top_p
            keep[0] = True
            filtered = torch.full_like(logits, -float("inf"))
            filtered[sorted_idx[keep]] = logits[sorted_idx[keep]]
            logits = filtered
        probs = logits.softmax(-1)
        return int(torch.multinomial(probs, 1))

    @torch.no_grad()
    def generate_event(self, context_ids: list[int], n_chunks: int, with_cot: bool,
                       duration: int | None = None) -> dict[str, Any]:
        """Generate CoT text (optional) followed by n_chunks visual semantic blocks."""
        device = next(self.model.parameters()).device
        full = torch.tensor([context_ids], dtype=torch.long, device=device)
        reasoning_ids: list[int] = []
        text_allowed = torch.zeros(self.vocab_size, dtype=torch.bool, device=device)
        text_allowed[:self.visual_offset] = True
        for special in SPECIAL_TOKENS:
            if special in self.tokenizer.stoi:
                text_allowed[self.tokenizer.stoi[special]] = False
        text_allowed[self.tokenizer.stoi["</think>"]] = True
        visual_allowed = torch.zeros(self.vocab_size, dtype=torch.bool, device=device)
        visual_allowed[self.visual_offset:] = True

        if with_cot:
            full = torch.cat([full, torch.tensor([[self.tokenizer.stoi[" thinking"]]], device=device)], dim=1)
            for _ in range(self.config.reasoning_max_tokens):
                logits = self.model(full)["logits"][0, -1]
                tok = self._sample(logits, self.config.cot_temperature, allowed=text_allowed)
                if tok == self.tokenizer.stoi["</think>"]:
                    full = torch.cat([full, torch.tensor([[tok]], device=device)], dim=1)
                    break
                full = torch.cat([full, torch.tensor([[tok]], device=device)], dim=1)
                reasoning_ids.append(tok)
            else:
                full = torch.cat([full, torch.tensor([[self.tokenizer.stoi["</think>"]]], device=device)], dim=1)

        visual: list[list[int]] = []
        for _ in range(n_chunks):
            full = torch.cat([full, torch.tensor([[self.tokenizer.stoi["<vstart>"],
                                                   self.tokenizer.stoi["<S2>"]]], device=device)], dim=1)
            toks: list[int] = []
            for _ in range(self.config.visual_tokens_per_chunk):
                logits = self.model(full)["logits"][0, -1]
                tok = self._sample(logits, self.config.visual_temperature, self.config.top_p,
                                   allowed=visual_allowed)
                full = torch.cat([full, torch.tensor([[tok]], device=device)], dim=1)
                toks.append(tok - self.visual_offset)
            full = torch.cat([full, torch.tensor([[self.tokenizer.stoi["<vend>"]]], device=device)], dim=1)
            visual.append(toks)
        if duration is not None:
            full = torch.cat([full, torch.tensor([[self.tokenizer.stoi["<im_end>"]]], device=device)], dim=1)
        return {
            "context_ids": full[0].tolist(),
            "reasoning_ids": reasoning_ids,
            "reasoning": self.tokenizer.decode(reasoning_ids),
            "visual_tokens": visual,
        }

    def save(self, path: str | Path) -> None:
        torch.save({
            "config": asdict(self.config),
            "vocab_size": self.visual_offset,
            "state_dict": self.state_dict(),
            "vocab": self.tokenizer.to_dict(),
        }, path)

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "SemanticPlanner":
        payload = torch.load(path, map_location=map_location, weights_only=False)
        tokenizer = TextTokenizer.from_dict(payload["vocab"])
        model = cls(PlannerConfig(**payload["config"]), payload["vocab_size"], tokenizer)
        model.load_state_dict(payload["state_dict"])
        return model
