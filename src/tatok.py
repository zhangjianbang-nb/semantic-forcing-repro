"""TA-Tok-style text-aligned semantic tokenizer.

Paper reference: Sec. 3.2 and Appendix A.  The official TA-Tok encodes a
384x384 keyframe into a 9x9 grid of 65,536 discrete tokens whose codebook is
aligned with the LM text embedding space.  This implementation keeps the 9x9
grid and the text-alignment objective, but uses a 512-entry codebook and a small
convolutional VQ autoencoder trained from scratch on the synthetic corpus.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .config import TextConfig, TokenizerConfig
from .text import TextEncoder, TextTokenizer


class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size: int, dim: int, commitment: float = 0.25):
        super().__init__()
        self.codebook = nn.Embedding(codebook_size, dim)
        self.codebook.weight.data.uniform_(-1.0 / codebook_size, 1.0 / codebook_size)
        self.commitment = commitment

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        # z: [B, N, D].  Cosine nearest-neighbour keeps the VQ objective bounded
        # (the unnormalised L2 form diverges on small single-machine batches).
        flat = z.reshape(-1, z.shape[-1])
        z_n = F.normalize(flat, dim=-1)
        code_n = F.normalize(self.codebook.weight, dim=-1)
        dist = 2.0 - 2.0 * z_n @ code_n.t()
        idx = dist.argmin(1)
        z_q = code_n[idx].reshape_as(z)
        codebook_loss = F.mse_loss(z_q.detach(), z_n.reshape_as(z))
        commitment_loss = F.mse_loss(z_q, z_n.detach().reshape_as(z))
        loss = codebook_loss + self.commitment * commitment_loss
        z_q_st = z_n.reshape_as(z) + (z_q - z_n.reshape_as(z)).detach()
        return {"quantized": z_q_st, "indices": idx.reshape(z.shape[0], z.shape[1]), "loss": loss}


class SemanticTokenizer(nn.Module):
    def __init__(self, config: TokenizerConfig, vocab_size: int, lm_dim: int = 192):
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        c = config.hidden_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(3, c, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(c, c, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(c, config.latent_dim, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(config.latent_dim, c, 3, padding=1),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c, c, 3, padding=1),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c, 3, 3, padding=1),
            nn.Tanh(),
        )
        self.vq = VectorQuantizer(config.codebook_size, config.latent_dim, config.commitment)
        self.text_encoder = TextEncoder(vocab_size, config.text_config)
        self.image_proj = nn.Linear(config.latent_dim, config.text_dim)
        self.text_proj = nn.Linear(config.text_config.d_model, config.text_dim)
        self.code_proj = nn.Linear(config.latent_dim, config.text_dim)
        self.code_to_lm = nn.Linear(config.latent_dim, lm_dim)
        self.grid_pos = nn.Parameter(torch.zeros(1, config.grid * config.grid, config.latent_dim))
        self.feat_proj = nn.Sequential(
            nn.Linear(config.latent_dim, config.latent_dim * 2),
            nn.SiLU(),
            nn.Linear(config.latent_dim * 2, config.semantic_dim if hasattr(config, "semantic_dim") else config.latent_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(2.3026))  # ln(10)

    def encode(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encoder(images)
        z = z.flatten(2).transpose(1, 2)  # [B,81,D]
        q = self.vq(z)
        return {"indices": q["indices"], "features": q["quantized"], "vq_loss": q["loss"]}

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.vq.codebook(indices), dim=-1)  # [B,81,D]
        b = z.shape[0]
        z = z.transpose(1, 2).reshape(b, self.config.latent_dim, self.config.grid, self.config.grid)
        return self.decoder(z)

    def decode_features(self, indices: torch.Tensor) -> torch.Tensor:
        """Continuous semantic feature map S_i in R^{9x9xD} (paper Appendix B).

        The frozen reconstruction module exposes its trained codebook vectors.
        Using the codebook directly keeps the renderer's semantic conditioning
        tied to the tokenizer's reconstruction objective; the earlier
        ``feat_proj`` branch was never supervised and produced random features.
        """
        z = F.normalize(self.vq.codebook(indices), dim=-1) * math.sqrt(self.config.latent_dim)
        return z + self.grid_pos

    def forward(self, images: torch.Tensor, text_ids: torch.Tensor,
                text_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        enc = self.encode(images)
        recon = self.decode(enc["indices"])
        text = self.text_encoder(text_ids, text_mask)
        image_pooled = enc["features"].mean(1)
        image_emb = F.normalize(self.image_proj(image_pooled), dim=-1)
        text_emb = F.normalize(self.text_proj(text["pooled"]), dim=-1)
        logits = self.logit_scale.exp() * image_emb @ text_emb.t()
        labels = torch.arange(logits.shape[0], device=logits.device)
        contrastive = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        code_mean = F.normalize(self.code_proj(F.normalize(self.vq.codebook(enc["indices"]), dim=-1).mean(1)), dim=-1)
        align = F.mse_loss(code_mean, text_emb.detach())
        rec_loss = F.l1_loss(recon, images) + F.mse_loss(recon, images)
        loss = rec_loss + enc["vq_loss"] + self.config.align_weight * (contrastive + align)
        return {
            "recon": recon,
            "indices": enc["indices"],
            "features": enc["features"],
            "loss": loss,
            "rec_loss": rec_loss,
            "vq_loss": enc["vq_loss"],
            "contrastive_loss": contrastive,
            "align_loss": align,
            "logits": logits,
        }

    @torch.no_grad()
    def tokenize(self, keyframes: torch.Tensor) -> torch.Tensor:
        return self.encode(keyframes)["indices"]

    def save(self, path: str | Path, tokenizer: TextTokenizer) -> None:
        payload = {
            "config": asdict(self.config),
            "vocab_size": self.vocab_size,
            "state_dict": self.state_dict(),
            "vocab": tokenizer.to_dict(),
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> tuple["SemanticTokenizer", TextTokenizer]:
        payload = torch.load(path, map_location=map_location, weights_only=False)
        config_dict = dict(payload["config"])
        config_dict["text_config"] = TextConfig(**config_dict["text_config"])
        config = TokenizerConfig(**config_dict)
        tokenizer = TextTokenizer.from_dict(payload["vocab"])
        model = cls(config, payload["vocab_size"])
        model.load_state_dict(payload["state_dict"])
        return model, tokenizer


def reconstruction_psnr(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = F.mse_loss(recon, target, reduction="none").mean(dim=(1, 2, 3))
    return 10.0 * torch.log10(4.0 / mse.clamp_min(1e-8))
