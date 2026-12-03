"""Semantic-guided causal DiT renderer.

Paper reference: Sec. 3.3, Eq. (2)-(5), Eq. (S1)-(S2), Algorithm 1,
Appendix B.  The official renderers are Wan2.1-1.3B / Wan2.2-5B distilled with
DMD.  This module implements the same conditioning interfaces (joint
text/semantic cross-attention, chunk-wise causal attention, sink + retrieved
memory + local KV context, compact RoPE reassignment, 4-step flow sampling)
with a small DiT trained from scratch.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .config import RendererConfig


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class Rotary1D(nn.Module):
    def __init__(self, dim: int, max_len: int = 16384, base: float = 10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def apply(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # x: [B,H,N,D]; positions: [N]
        cos = self.cos[positions].to(x.dtype)[None, None]
        sin = self.sin[positions].to(x.dtype)[None, None]
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)
        return x * cos + _rotate_half(x) * sin


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or dim
        self.half = dim // 2
        self.mlp = nn.Sequential(nn.Linear(self.half * 2, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        freqs = torch.exp(-math.log(10000.0) * torch.arange(self.half, device=t.device).float() / self.half)
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([args.cos(), args.sin()], dim=-1)
        return self.mlp(emb)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale[:, None]) + shift[:, None]


class SelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.rope = Rotary1D(self.head_dim)

    def forward(self, x: torch.Tensor, positions: torch.Tensor,
                context_kv: dict[str, torch.Tensor] | None = None,
                context_positions: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        raw_k, raw_v = k, v
        q = self.rope.apply(q, positions)
        k = self.rope.apply(k, positions)
        if context_kv is not None:
            k = torch.cat([self.rope.apply(context_kv["k"], context_positions), k], dim=2)
            v = torch.cat([context_kv["v"], v], dim=2)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
        attn = scores.softmax(-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, -1)
        return self.out(out), raw_k, raw_v


class CrossAttention(nn.Module):
    """Joint text + semantic cross-attention (Eq. S1-S2)."""

    def __init__(self, d_model: int, n_heads: int, text_dim: int, semantic_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.text_proj = nn.Linear(text_dim, d_model)
        self.sem_proj = nn.Linear(semantic_dim, d_model)
        self.k_text = nn.Linear(d_model, d_model)
        self.v_text = nn.Linear(d_model, d_model)
        self.k_sem = nn.Linear(d_model, d_model)
        self.v_sem = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.rope = Rotary1D(self.head_dim)

    def forward(self, x: torch.Tensor, text_feats: torch.Tensor, text_mask: torch.Tensor | None,
                sem_feats: torch.Tensor, sem_q_pos: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = self.q_proj(x).reshape(b, n, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        text = self.text_proj(text_feats)
        sem = self.sem_proj(sem_feats)
        lt, ls = text.shape[1], sem.shape[1]
        k_text = self.k_text(text).reshape(b, lt, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        v_text = self.v_text(text).reshape(b, lt, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        k_sem = self.k_sem(sem).reshape(b, ls, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        v_sem = self.v_sem(sem).reshape(b, ls, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        sem_pos = torch.arange(ls, device=x.device)
        q_sem = self.rope.apply(q, sem_q_pos)
        k_sem = self.rope.apply(k_sem, sem_pos)
        logits_text = q @ k_text.transpose(-1, -2) / math.sqrt(self.head_dim)
        logits_sem = q_sem @ k_sem.transpose(-1, -2) / math.sqrt(self.head_dim)
        if text_mask is not None:
            logits_text = logits_text.masked_fill(~text_mask[:, None, None, :].bool(), -float("inf"))
        logits = torch.cat([logits_text, logits_sem], dim=-1)
        attn = logits.softmax(-1)
        out = attn[..., :lt] @ v_text + attn[..., lt:] @ v_sem
        out = out.transpose(1, 2).reshape(b, n, -1)
        return self.out(out)


class DiTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, text_dim: int, semantic_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = SelfAttention(d_model, n_heads)
        self.cross_attn = CrossAttention(d_model, n_heads, text_dim, semantic_dim)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(),
                                 nn.Linear(d_model * 4, d_model))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 9 * d_model))

    def forward(self, x, t_emb, positions, sem_q_pos, text_feats, text_mask, sem_feats,
                context_kv=None, context_positions=None):
        mods = self.ada(t_emb).chunk(9, dim=-1)
        shift1, scale1, gate1, shift2, scale2, gate2, shift3, scale3, gate3 = mods
        h = modulate(self.norm1(x), shift1, scale1)
        attn, raw_k, raw_v = self.self_attn(h, positions, context_kv, context_positions)
        x = x + gate1[:, None] * attn
        h = modulate(self.norm2(x), shift2, scale2)
        x = x + gate2[:, None] * self.cross_attn(h, text_feats, text_mask, sem_feats, sem_q_pos)
        h = modulate(self.norm3(x), shift3, scale3)
        x = x + gate3[:, None] * self.mlp(h)
        return x, raw_k, raw_v


class PatchEmbed(nn.Module):
    def __init__(self, d_model: int, patch: int):
        super().__init__()
        self.patch = patch
        self.proj = nn.Conv3d(3, d_model, kernel_size=(1, patch, patch), stride=(1, patch, patch))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        h = self.proj(x)  # [B,d,T,GH,GW]
        b, d, t, gh, gw = h.shape
        return h.flatten(2).transpose(1, 2), gh, gw


class PatchUnembed(nn.Module):
    def __init__(self, d_model: int, patch: int):
        super().__init__()
        self.patch = patch
        self.proj = nn.Linear(d_model, 3 * patch * patch)

    def forward(self, tokens: torch.Tensor, t: int, gh: int, gw: int) -> torch.Tensor:
        b, n, _ = tokens.shape
        p = self.patch
        x = self.proj(tokens).reshape(b, t, gh, gw, 3, p, p)
        x = x.permute(0, 4, 1, 2, 5, 3, 6).reshape(b, 3, t, gh * p, gw * p)
        return x


def token_positions(t: int, gh: int, gw: int, chunk_pos: int = 0) -> torch.Tensor:
    n = t * gh * gw
    return chunk_pos * n + torch.arange(n)


def sem_query_positions(t: int, gh: int, gw: int, grid: int = 9) -> torch.Tensor:
    """Map video patch coordinates to the 9x9 semantic grid (spatial alignment)."""
    pos = []
    for _ in range(t):
        for y in range(gh):
            for x in range(gw):
                sy = min(grid - 1, y * grid // gh)
                sx = min(grid - 1, x * grid // gw)
                pos.append(sy * grid + sx)
    return torch.tensor(pos)


class CausalDiT(nn.Module):
    def __init__(self, config: RendererConfig):
        super().__init__()
        self.config = config
        self.patch_embed = PatchEmbed(config.d_model, config.patch_size)
        self.time_embed = TimestepEmbedding(config.d_model)
        self.blocks = nn.ModuleList([DiTBlock(config.d_model, config.n_heads, config.text_dim,
                                              config.semantic_dim) for _ in range(config.n_layers)])
        self.norm_out = nn.LayerNorm(config.d_model, elementwise_affine=False)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(config.d_model, 2 * config.d_model))
        self.unembed = PatchUnembed(config.d_model, config.patch_size)
        # Direct conditioning residuals.  The paper injects semantics through
        # cross-attention; at miniature scale an additive per-patch semantic
        # residual plus a pooled text residual makes the conditioning signal
        # strong enough to train from scratch (documented in design_notes.md).
        self.sem_add = nn.Linear(config.semantic_dim, config.d_model)
        self.text_add = nn.Linear(config.text_dim, config.d_model)

    def forward(self, x: torch.Tensor, t: torch.Tensor | float, text_feats: torch.Tensor,
                text_mask: torch.Tensor | None, sem_feats: torch.Tensor,
                context_kv: list[dict[str, torch.Tensor]] | None = None,
                context_positions: torch.Tensor | None = None,
                chunk_pos: int = 0, return_kv: bool = False) -> dict[str, Any]:
        tokens, gh, gw = self.patch_embed(x)
        b, n, _ = tokens.shape
        t_vec = torch.full((b,), float(t), device=x.device) if isinstance(t, (int, float)) else t
        temb = self.time_embed(t_vec)
        positions = token_positions(x.shape[2], gh, gw, chunk_pos).to(x.device)
        sem_pos = sem_query_positions(x.shape[2], gh, gw, 9).to(x.device)
        if text_mask is None:
            text_pool = text_feats.mean(1)
        else:
            text_pool = (text_feats * text_mask[..., None]).sum(1) / text_mask.sum(1, keepdim=True).clamp_min(1)
        h = (tokens + temb[:, None] + self.text_add(text_pool)[:, None]
             + self.sem_add(sem_feats)[:, sem_pos])
        kv_out: list[dict[str, torch.Tensor]] = []
        for i, block in enumerate(self.blocks):
            h, raw_k, raw_v = block(h, temb, positions, sem_pos, text_feats, text_mask, sem_feats,
                                    None if context_kv is None else context_kv[i], context_positions)
            if return_kv:
                kv_out.append({"k": raw_k, "v": raw_v})
        shift, scale = self.ada_out(temb).chunk(2, dim=-1)
        h = modulate(self.norm_out(h), shift, scale)
        velocity = self.unembed(h, x.shape[2], gh, gw)
        return {"velocity": velocity, "kv": kv_out if return_kv else None}

    @torch.no_grad()
    def extract_kv(self, x0: torch.Tensor, text_feats: torch.Tensor, text_mask: torch.Tensor | None,
                   sem_feats: torch.Tensor, chunk_pos: int = 0) -> list[dict[str, torch.Tensor]]:
        out = self.forward(x0, 0.0, text_feats, text_mask, sem_feats, chunk_pos=chunk_pos, return_kv=True)
        return out["kv"]

    @torch.no_grad()
    def sample_4step(self, shape: tuple[int, ...], text_feats, text_mask, sem_feats,
                     context_kv=None, context_positions=None, chunk_pos: int = 0) -> torch.Tensor:
        x = torch.randn(shape, device=text_feats.device)
        ts = shifted_timesteps(self.config.flow_shift, self.config.steps)
        for k, t in enumerate(ts):
            v = self.forward(x, t, text_feats, text_mask, sem_feats,
                             context_kv, context_positions, chunk_pos)["velocity"]
            # deterministic flow ODE step: x_{t_next} = x_t - (t - t_next) * v
            t_next = ts[k + 1] if k + 1 < len(ts) else 0.0
            x = x - (t - t_next) * v
        return x


class BidirectionalDiT(CausalDiT):
    """Bidirectional teacher used in stage-1 flow matching and distillation targets."""

    def forward(self, x, t, text_feats, text_mask, sem_feats,
                context_kv=None, context_positions=None, chunk_pos=0, return_kv=False):
        tokens, gh, gw = self.patch_embed(x)
        b, n, _ = tokens.shape
        t_vec = torch.full((b,), float(t), device=x.device) if isinstance(t, (int, float)) else t
        temb = self.time_embed(t_vec)
        positions = token_positions(x.shape[2], gh, gw, 0).to(x.device)
        sem_pos = sem_query_positions(x.shape[2], gh, gw).to(x.device)
        if text_mask is None:
            text_pool = text_feats.mean(1)
        else:
            text_pool = (text_feats * text_mask[..., None]).sum(1) / text_mask.sum(1, keepdim=True).clamp_min(1)
        h = (tokens + temb[:, None] + self.text_add(text_pool)[:, None]
             + self.sem_add(sem_feats)[:, sem_pos])
        for block in self.blocks:
            h, _, _ = block(h, temb, positions, sem_pos, text_feats, text_mask, sem_feats)
        shift, scale = self.ada_out(temb).chunk(2, dim=-1)
        h = modulate(self.norm_out(h), shift, scale)
        return {"velocity": self.unembed(h, x.shape[2], gh, gw), "kv": None}


def shifted_timesteps(shift: float, steps: int) -> list[float]:
    nominal = [1.0 - i / steps for i in range(steps)]
    return [shift * t / (1 + (shift - 1) * t) for t in nominal]


def flow_target(x0: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    eps = torch.randn_like(x0)
    t = t.view(-1, 1, 1, 1, 1)
    x_t = (1 - t) * x0 + t * eps
    return x_t, eps - x0


def semantic_descriptor(sem_feats: torch.Tensor) -> torch.Tensor:
    return F.normalize(sem_feats.mean(1), dim=-1)


def retrieve_memory(descriptors: torch.Tensor, i: int, w: int) -> int | None:
    """Eq. (5): argmax cosine over {2,...,i-w} (1-based) -> {1,...,i-w-1} (0-based)."""
    if i <= w:
        return None
    candidates = torch.arange(1, i - w, device=descriptors.device)
    if len(candidates) == 0:
        return None
    sims = descriptors[candidates] @ descriptors[i]
    return int(candidates[sims.argmax()])


def assemble_context(kv_archive: list[list[dict[str, torch.Tensor]]], descriptors: torch.Tensor,
                     i: int, w: int, n_tokens: int) -> tuple[list[dict[str, torch.Tensor]] | None, torch.Tensor | None]:
    """Build C_i = [C_sink, C_mem, C_local] with compact RoPE positions."""
    if i == 0:
        return None, None
    if i <= w:
        chunks = list(range(i))
    else:
        j = retrieve_memory(descriptors, i, w)
        chunks = [0] + ([j] if j is not None else []) + list(range(i - w, i))
    n_layers = len(kv_archive[0])
    merged = []
    for layer in range(n_layers):
        ks = [kv_archive[c][layer]["k"] for c in chunks]
        vs = [kv_archive[c][layer]["v"] for c in chunks]
        merged.append({"k": torch.cat(ks, dim=2), "v": torch.cat(vs, dim=2)})
    positions = torch.cat([torch.arange(n_tokens) + p * n_tokens for p in range(len(chunks))])
    return merged, positions


# ---------- LoRA (stage 3) ----------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, scale: float = 1.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Linear(base.in_features, rank, bias=False)
        self.B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = scale

    def forward(self, x):
        return self.base(x) + self.scale * self.B(self.A(x))


def apply_lora(module: nn.Module, rank: int, prefix: str = "blocks") -> int:
    count = 0
    for name, child in module.named_children():
        full = f"{prefix}.{name}" if prefix else name
        if full.startswith("blocks") and isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank))
            count += 1
        else:
            count += apply_lora(child, rank, full)
    return count


def lora_parameters(module: nn.Module):
    return [p for n, p in module.named_parameters() if ".A." in n or ".B." in n]


# ---------- DMD-style score distillation ----------
def velocity_to_score(x_t: torch.Tensor, t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # x_t = (1-t)x0 + t*eps, v = eps - x0  =>  eps = x_t + (1-t)v, score = -eps/t
    t = t.view(-1, 1, 1, 1, 1)
    return -(x_t + (1 - t) * v) / t.clamp_min(1e-3)


def dmd_generator_loss(x0: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor,
                       v_student: torch.Tensor, v_fake: torch.Tensor, v_real: torch.Tensor) -> torch.Tensor:
    """Score-difference distillation (DMD gradient, simplified).

    KL(p_fake || p_real) gradient is (s_fake - s_real) * dx_t/dtheta.  We
    approximate the parameter update by moving x0 toward the DMD target.
    """
    s_fake = velocity_to_score(x_t, t, v_fake).detach()
    s_real = velocity_to_score(x_t, t, v_real).detach()
    t = t.view(-1, 1, 1, 1, 1)
    target = (x0 - (s_fake - s_real) * (t ** 2)).detach()
    return F.mse_loss(x0, target)
