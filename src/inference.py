"""Streaming interactive inference (Algorithm 1).

The planner produces semantic tokens chunk-by-chunk; the causal renderer
consumes them immediately, maintains a sink + retrieved-memory + local KV
context, and decodes each chunk.  This module also exposes the ablation switches
used by the evaluation script (w/o planner, w/o CoT, w/o memory).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import DataConfig, PlannerConfig, RendererConfig
from .data import make_sample
from .planner import INITIAL_USER, NEXT_USER, SYSTEM_PROMPT, SemanticPlanner
from .renderer import (CausalDiT, apply_lora, assemble_context, retrieve_memory,
                       semantic_descriptor)
from .rewriter import PromptRewriter
from .tatok import SemanticTokenizer
from .text import TextTokenizer


@dataclass
class StreamConfig:
    device: str = "mps"
    duration: int | None = 8
    seed: int = 0
    use_planner: bool = True
    use_cot: bool = True
    use_memory: bool = True
    use_semantic: bool = True
    local_window: int = 3
    visual_temperature: float | None = None


class StreamingSemanticForcing:
    def __init__(self, tokenizer: SemanticTokenizer, planner: SemanticPlanner,
                 renderer: CausalDiT, text_tokenizer: TextTokenizer,
                 data_config: DataConfig, stream_config: StreamConfig):
        self.tokenizer = tokenizer.to(stream_config.device).eval()
        self.planner = planner.to(stream_config.device).eval()
        self.renderer = renderer.to(stream_config.device).eval()
        self.text_tokenizer = text_tokenizer
        self.data_config = data_config
        self.cfg = stream_config
        self.rewriter = PromptRewriter()

    def _text_features(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        ids = self.text_tokenizer.encode(text, max_length=64)
        ids = ids + [self.text_tokenizer.pad_id] * (64 - len(ids))
        ids_t = torch.tensor([ids], dtype=torch.long, device=self.cfg.device)
        mask = ids_t.ne(self.text_tokenizer.pad_id)
        with torch.no_grad():
            feats = self.tokenizer.text_encoder(ids_t, mask)["token_features"]
        return feats, mask

    def _initial_context(self, instruction: str) -> list[int]:
        tok = self.text_tokenizer
        ids = [tok.stoi["<im_start>"], tok.stoi["system"]] + tok.encode(SYSTEM_PROMPT)
        ids += [tok.stoi["<im_end>"], tok.stoi["<im_start>"], tok.stoi["user"]]
        ids += tok.encode(INITIAL_USER + " " + instruction)
        if self.cfg.duration:
            ids += [tok.stoi["<duration>"]] + tok.encode(str(self.cfg.duration)) + tok.encode("seconds") + [tok.stoi["</duration>"]]
        ids += [tok.stoi["<im_end>"], tok.stoi["<im_start>"], tok.stoi["assistant"]]
        return ids

    def _next_context(self, context: list[int], instruction: str) -> list[int]:
        tok = self.text_tokenizer
        ids = list(context)
        if ids and ids[-1] != tok.stoi["<im_end>"]:
            ids.append(tok.stoi["<im_end>"])
        ids += [tok.stoi["<im_start>"], tok.stoi["user"]]
        ids += tok.encode(NEXT_USER + " " + instruction)
        if self.cfg.duration:
            ids += [tok.stoi["<duration>"]] + tok.encode(str(self.cfg.duration)) + tok.encode("seconds") + [tok.stoi["</duration>"]]
        ids += [tok.stoi["<im_end>"], tok.stoi["<im_start>"], tok.stoi["assistant"]]
        return ids

    @torch.no_grad()
    def stream(self, instructions: list[str], output_dir: str | Path,
               ground_truth: dict[str, Any] | None = None) -> dict[str, Any]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        if self.cfg.visual_temperature is not None:
            self.planner.config.visual_temperature = self.cfg.visual_temperature
        self.rewriter.reset()
        context = self._initial_context(instructions[0])
        kv_archive: list[list[dict[str, torch.Tensor]]] = []
        descriptors: list[torch.Tensor] = []
        frames: list[np.ndarray] = []
        log: list[dict[str, Any]] = []
        n_tokens = (self.data_config.image_size // self.renderer.config.patch_size) ** 2 * self.data_config.chunk_frames

        for m, instruction in enumerate(instructions):
            history = instructions[:m]
            rewritten = self.rewriter.rewrite(history, instruction)
            if m > 0:
                context = self._next_context(context, instruction)
            n_chunks = self.data_config.chunks_per_event
            if self.cfg.use_planner:
                out = self.planner.generate_event(context, n_chunks, with_cot=(m > 0 and self.cfg.use_cot),
                                                  duration=self.cfg.duration)
                context = out["context_ids"]
                tokens = torch.tensor(out["visual_tokens"], dtype=torch.long, device=self.cfg.device)
                reasoning = out["reasoning"]
            else:
                # ablation: feed ground-truth semantic tokens instead of the planner
                assert ground_truth is not None
                start = m * n_chunks
                keyframes = ground_truth["keyframes"][start:start + n_chunks].to(self.cfg.device)
                tokens = self.tokenizer.tokenize(keyframes)
                reasoning = ""

            text_feats, text_mask = self._text_features(rewritten)
            for c in range(n_chunks):
                i = len(kv_archive)
                sem = self.tokenizer.decode_features(tokens[c:c + 1])
                if not self.cfg.use_semantic:
                    sem = torch.zeros_like(sem)
                desc = semantic_descriptor(sem)[0]
                all_desc = torch.stack(descriptors + [desc]) if descriptors else desc[None]
                if self.cfg.use_memory:
                    ctx_kv, ctx_pos = assemble_context(kv_archive, all_desc, i, self.cfg.local_window, n_tokens)
                else:
                    # sink + local only
                    if i == 0:
                        ctx_kv, ctx_pos = None, None
                    else:
                        chunks = [0] + list(range(max(1, i - self.cfg.local_window + 1), i))
                        ctx_kv = []
                        for layer in range(len(kv_archive[0])):
                            ctx_kv.append({
                                "k": torch.cat([kv_archive[ch][layer]["k"] for ch in chunks], dim=2),
                                "v": torch.cat([kv_archive[ch][layer]["v"] for ch in chunks], dim=2),
                            })
                        ctx_pos = torch.cat([torch.arange(n_tokens) + p * n_tokens for p in range(len(chunks))])
                chunk_pos = 0 if ctx_pos is None else ctx_pos.numel() // n_tokens
                if ctx_pos is not None:
                    ctx_pos = ctx_pos.to(self.cfg.device)
                shape = (1, 3, self.data_config.chunk_frames, self.data_config.image_size, self.data_config.image_size)
                x0 = self.renderer.sample_4step(shape, text_feats, text_mask, sem,
                                                ctx_kv, ctx_pos, chunk_pos)
                kv = self.renderer.extract_kv(x0, text_feats, text_mask, sem, chunk_pos=chunk_pos)
                kv_archive.append(kv)
                descriptors.append(desc)
                frame = ((x0[0].permute(1, 2, 3, 0).cpu().clamp(-1, 1) + 1) * 127.5).byte().numpy()
                frames.extend(list(frame))
                log.append({
                    "event": m, "chunk": c, "instruction": instruction,
                    "rewritten": rewritten, "reasoning": reasoning,
                    "retrieved": retrieve_memory(all_desc, i, self.cfg.local_window) if self.cfg.use_memory else None,
                })
            # reset rewriter action memory is not needed: history replay handles it

        video = np.stack(frames, axis=0)
        gif_path = output_dir / "stream.gif"
        images = [Image.fromarray(f).resize((128, 128), Image.NEAREST) for f in video]
        images[0].save(gif_path, save_all=True, append_images=images[1:], duration=80, loop=0)
        np.save(output_dir / "frames.npy", video)
        (output_dir / "stream_log.json").write_text(json.dumps(log, indent=2))
        return {"frames": video, "log": log, "gif": str(gif_path)}

    @classmethod
    def load(cls, checkpoint_dir: str | Path, data_config: DataConfig, stream_config: StreamConfig):
        checkpoint_dir = Path(checkpoint_dir)

        def resolve(name: str) -> Path:
            direct = checkpoint_dir / f"{name}.pt"
            if direct.exists():
                return direct
            nested = checkpoint_dir / name / f"{name}.pt"
            if nested.exists():
                return nested
            raise FileNotFoundError(f"no {name}.pt under {checkpoint_dir}")

        tokenizer, text_tokenizer = SemanticTokenizer.load(resolve("tokenizer"), map_location=stream_config.device)
        planner = SemanticPlanner.load(resolve("planner"), map_location=stream_config.device)
        renderer_payload = torch.load(resolve("renderer"), map_location=stream_config.device, weights_only=False)
        renderer_config = RendererConfig(**renderer_payload["config"])
        renderer = CausalDiT(renderer_config)
        state = renderer_payload["state_dict"]
        if any(key.endswith(".A.weight") for key in state):
            apply_lora(renderer, renderer_config.lora_rank)
        renderer.load_state_dict(state)
        renderer.to(stream_config.device)
        return cls(tokenizer, planner, renderer, text_tokenizer, data_config, stream_config)
