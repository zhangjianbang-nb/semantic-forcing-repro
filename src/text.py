"""Word-level text tokenizer and a small bidirectional text encoder.

The paper uses Qwen tokenizers and a T5/CLIP-style text encoder.  The miniature
reproduction uses a deterministic word-level vocabulary built from the
synthetic corpus so checkpoints are self-contained and no external tokenizer
files are required.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch import nn

from .config import TextConfig

SPECIAL_TOKENS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<im_start>",
    "<im_end>",
    "<vstart>",
    "<vend>",
    "<S0>",
    "<S1>",
    "<S2>",
    " thinking",
    "</think>",
    "<duration>",
    "</duration>",
]

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\sA-Za-z0-9]")
_SPECIAL_PATTERN = "|".join(re.escape(t) for t in sorted(SPECIAL_TOKENS, key=len, reverse=True))
_TOKEN_RE = re.compile(f"({_SPECIAL_PATTERN}|{_WORD_RE.pattern})")


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def token_strings(text: str) -> list[str]:
    """Split text into words while keeping special tokens (e.g. <duration>) intact."""
    out: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        tok = match.group(0)
        out.append(tok if tok in SPECIAL_TOKENS else tok.lower())
    return out


class TextTokenizer:
    """Deterministic word-level tokenizer with a fixed special-token prefix."""

    def __init__(self, vocab: Sequence[str] | None = None):
        if vocab is None:
            vocab = SPECIAL_TOKENS
        self.itos = list(dict.fromkeys(vocab))
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        for tok in SPECIAL_TOKENS:
            if tok not in self.stoi:
                self.stoi[tok] = len(self.itos)
                self.itos.append(tok)

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> "TextTokenizer":
        vocab = list(SPECIAL_TOKENS)
        for text in texts:
            for word in words(text):
                if word not in vocab:
                    vocab.append(word)
        return cls(vocab)

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.stoi["<unk>"]

    def encode(self, text: str, max_length: int | None = None, add_bos: bool = False,
               add_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(tok, self.unk_id) for tok in token_strings(text)]
        if add_bos:
            ids = [self.stoi["<bos>"]] + ids
        if add_eos:
            ids = ids + [self.stoi["<eos>"]]
        if max_length is not None:
            ids = ids[:max_length]
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        out: list[str] = []
        for idx in ids:
            tok = self.itos[int(idx)]
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            if tok in {"<unk>", "<pad>"}:
                continue
            out.append(tok)
        # The corpus is lower-case; join punctuation without a preceding space.
        text = ""
        for tok in out:
            if tok in {".", ",", "!", "?", ";", ":"}:
                text += tok
            elif text:
                text += " " + tok
            else:
                text = tok
        return text

    def to_dict(self) -> dict:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, payload: dict) -> "TextTokenizer":
        return cls(payload["itos"])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "TextTokenizer":
        return cls.from_dict(json.loads(Path(path).read_text()))


class TextEncoder(nn.Module):
    """Small bidirectional encoder used for tokenizer alignment and DiT text conditioning."""

    def __init__(self, vocab_size: int, config: TextConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(vocab_size, config.d_model, padding_idx=0)
        self.pos = nn.Embedding(config.max_length, config.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_model * 4,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, n = input_ids.shape
        x = self.embed(input_ids) + self.pos(torch.arange(n, device=input_ids.device))[None]
        if attention_mask is None:
            attention_mask = input_ids.ne(0)
        # TransformerEncoder uses True = ignore.
        x = self.encoder(x, src_key_padding_mask=~attention_mask.bool())
        x = self.norm(x)
        mask = attention_mask.float().unsqueeze(-1)
        pooled = (x * mask).sum(1) / mask.sum(1).clamp_min(1.0)
        return {"token_features": x, "pooled": pooled, "mask": attention_mask}
