"""Configuration for the miniature Semantic Forcing reproduction.

The paper uses Qwen2.5-7B (Tar-7B), TA-Tok (9x9 semantic grid), and Wan2.1/2.2
renderers trained on 32 A800 GPUs.  This repository keeps the same interfaces
and algorithmic pieces but scales every component down so the full pipeline can
be trained and inspected on a single Apple-silicon machine.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TextConfig:
    max_length: int = 64
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    dropout: float = 0.0


@dataclass
class TokenizerConfig:
    image_size: int = 36          # 36 / patch 4 = 9x9, matching the paper's <S2> grid
    patch_size: int = 4
    grid: int = 9
    codebook_size: int = 512
    latent_dim: int = 128
    hidden_dim: int = 128
    text_dim: int = 128
    commitment: float = 0.25
    align_weight: float = 0.1
    text_config: TextConfig = field(default_factory=TextConfig)


@dataclass
class PlannerConfig:
    d_model: int = 192
    n_layers: int = 6
    n_heads: int = 4
    max_seq_len: int = 1024
    dropout: float = 0.0
    visual_vocab: int = 512
    visual_tokens_per_chunk: int = 81
    reasoning_max_tokens: int = 48
    cot_temperature: float = 0.6
    visual_temperature: float = 0.9
    top_p: float = 0.9
    perturb_prob: float = 0.1
    perturb_topk: int = 16


@dataclass
class RendererConfig:
    video_size: int = 32
    patch_size: int = 4
    chunk_frames: int = 4
    d_model: int = 192
    n_layers: int = 6
    n_heads: int = 4
    semantic_dim: int = 128
    text_dim: int = 128
    dropout: float = 0.0
    local_window: int = 3
    flow_shift: float = 5.0
    steps: int = 4
    lora_rank: int = 8


@dataclass
class DataConfig:
    image_size: int = 32
    tokenizer_image_size: int = 36
    chunk_frames: int = 4
    chunks_per_event: int = 2
    events: int = 3
    fps: int = 16


@dataclass
class TrainConfig:
    seed: int = 0
    device: str = "mps"
    tokenizer_steps: int = 300
    planner_steps: int = 300
    renderer_stage1_steps: int = 300
    renderer_stage2_steps: int = 200
    renderer_stage3_steps: int = 150
    batch_size: int = 8
    lr: float = 1e-3
    planner_lr: float = 1e-3
    renderer_lr: float = 1e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    log_every: int = 25
    save_every: int = 100
