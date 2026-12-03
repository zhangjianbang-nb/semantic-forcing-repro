"""Synthetic event-centric video corpus used by the miniature reproduction.

The paper's EventVid contains 2.5M single-event and 245K multi-event videos with
event boundaries, concise instructions, structured captions and context-aware
event-change descriptions.  This module generates a small, deterministic
event-centric corpus with the same annotation schema so every training stage and
streaming inference path can be exercised without external data.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from .config import DataConfig

COLORS = {
    "red": (220, 60, 55),
    "green": (60, 170, 80),
    "blue": (60, 110, 220),
    "yellow": (235, 190, 50),
    "orange": (235, 130, 45),
    "purple": (150, 80, 200),
}
SHAPES = ("ball", "cube")
ACTIONS = (
    "move_right",
    "move_left",
    "move_up",
    "move_down",
    "jump",
    "bounce",
    "appear",
    "disappear",
    "rotate",
    "slide",
)
ENVIRONMENTS = (
    "a plain white room",
    "a light gray studio",
    "a simple outdoor scene",
)


@dataclass
class Subject:
    color: str
    shape: str
    size: int
    x: float
    y: float

    @property
    def rgb(self) -> tuple[int, int, int]:
        return COLORS[self.color]

    def phrase(self) -> str:
        article = "an" if self.color[0] in "aeiou" else "a"
        return f"{article} {self.color} {self.shape}"


def _draw_subject(draw: ImageDraw.ImageDraw, subject: Subject, alpha: float, angle: float) -> None:
    if alpha <= 0.01:
        return
    r, g, b = subject.rgb
    color = (int(255 - (255 - r) * alpha), int(255 - (255 - g) * alpha), int(255 - (255 - b) * alpha))
    x, y, s = subject.x, subject.y, subject.size
    # soft shadow
    shadow = (int(210 - 20 * alpha), int(210 - 20 * alpha), int(210 - 20 * alpha))
    draw.ellipse([x - s * 0.8, y + s * 0.55, x + s * 0.8, y + s * 0.95], fill=shadow)
    if subject.shape == "ball":
        draw.ellipse([x - s, y - s, x + s, y + s], fill=color, outline=(40, 40, 40), width=1)
        draw.ellipse([x - s * 0.45, y - s * 0.55, x - s * 0.05, y - s * 0.15], fill=(255, 255, 255))
    else:
        # rotated square drawn as a polygon
        pts = []
        for dx, dy in ((-s, -s), (s, -s), (s, s), (-s, s)):
            rx = dx * math.cos(angle) - dy * math.sin(angle)
            ry = dx * math.sin(angle) + dy * math.cos(angle)
            pts.append((x + rx, y + ry))
        draw.polygon(pts, fill=color, outline=(40, 40, 40))
        draw.line([pts[0], pts[1]], fill=(255, 255, 255), width=1)


def _background(size: int, env: str, rng: random.Random) -> Image.Image:
    base = 242 if "white" in env else 225 if "gray" in env else 205
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(size):
        shade = int(base - (y / max(1, size - 1)) * 18)
        arr[y, :, :] = shade
    if "outdoor" in env:
        arr[: size // 3, :, 0] = np.clip(arr[: size // 3, :, 0].astype(int) + 8, 0, 255)
        arr[: size // 3, :, 2] = np.clip(arr[: size // 3, :, 2].astype(int) + 18, 0, 255)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.line([(0, size - 7), (size, size - 7)], fill=(190, 190, 190), width=1)
    return img


def _action_position(action: str, t: float, subject: Subject, size: int) -> tuple[float, float, float, float]:
    """Return x, y, alpha, angle for normalized event time t in [0, 1]."""
    x, y = subject.x, subject.y
    alpha, angle = 1.0, 0.0
    margin = subject.size + 2
    if action == "move_right":
        x = margin + (size - 2 * margin) * t
    elif action == "move_left":
        x = (size - margin) - (size - 2 * margin) * t
    elif action == "move_up":
        y = (size - margin) - (size - 2 * margin) * t
    elif action == "move_down":
        y = margin + (size - 2 * margin) * t
    elif action == "jump":
        x = size / 2
        y = (size - margin) - 10 * math.sin(math.pi * t)
    elif action == "bounce":
        x = margin + (size - 2 * margin) * t
        y = (size - margin) - 8 * abs(math.sin(math.pi * 2 * t))
    elif action == "appear":
        alpha = min(1.0, t * 2.5)
        x = size / 2
    elif action == "disappear":
        alpha = max(0.0, 1.0 - t * 2.5)
        x = size / 2
    elif action == "rotate":
        x = size / 2
        angle = math.pi * 2 * t
    elif action == "slide":
        x = margin + (size - 2 * margin) * t
        y = size * 0.65
    return x, y, alpha, angle


def _render_event(subject: Subject, action: str, frames: int, size: int, env: str,
                  rng: random.Random) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for i in range(frames):
        t = i / max(1, frames - 1)
        img = _background(size, env, rng)
        draw = ImageDraw.Draw(img)
        x, y, alpha, angle = _action_position(action, t, subject, size)
        subject.x, subject.y = x, y
        _draw_subject(draw, subject, alpha, angle)
        out.append(np.asarray(img).copy())
    return out


def _instruction(subject: Subject, action: str) -> str:
    phrases = {
        "move_right": f"{subject.phrase()} moves to the right",
        "move_left": f"{subject.phrase()} moves to the left",
        "move_up": f"{subject.phrase()} moves upward",
        "move_down": f"{subject.phrase()} moves downward",
        "jump": f"{subject.phrase()} jumps up and down",
        "bounce": f"{subject.phrase()} bounces across the scene",
        "appear": f"{subject.phrase()} appears in the center",
        "disappear": f"{subject.phrase()} disappears from the scene",
        "rotate": f"{subject.phrase()} rotates in place",
        "slide": f"{subject.phrase()} slides across the floor",
    }
    return phrases[action]


def _caption(subject: Subject, action: str, env: str, previous: Subject | None) -> str:
    last = "the center"
    if previous is not None:
        last = f"the {previous.color} {previous.shape}"
    return (
        f"[Overall] {_instruction(subject, action)}. "
        f"[Subject 1] {subject.phrase()}, last seen near {last}, {action.replace('_', ' ')}s. "
        f"[Environment] {env}. [Camera] Unspecified."
    )


def _reasoning(previous: Subject, subject: Subject, action: str) -> str:
    same = previous.color == subject.color and previous.shape == subject.shape
    if same:
        return (
            f"The {subject.color} {subject.shape} continues from the previous state. "
            f"It then {action.replace('_', ' ')}s. No new subject appears."
        )
    return (
        f"The {previous.color} {previous.shape} remains in the scene. "
        f"A new {subject.color} {subject.shape} appears and {action.replace('_', ' ')}s. "
        f"The environment stays unchanged."
    )


def _resize(frame: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray(frame).resize((size, size), Image.BILINEAR))


def make_sample(config: DataConfig, rng: random.Random, multi_event: bool) -> dict[str, Any]:
    size = config.image_size
    env = rng.choice(ENVIRONMENTS)
    events = config.events if multi_event else 1
    frames: list[np.ndarray] = []
    instructions: list[str] = []
    captions: list[str] = []
    reasonings: list[str] = []
    event_ids: list[int] = []
    subjects: list[Subject] = []
    previous: Subject | None = None
    current: Subject | None = None

    for m in range(events):
        if m == 0:
            color = rng.choice(list(COLORS))
            shape = rng.choice(SHAPES)
            subject = Subject(color, shape, rng.randint(4, 6), size * 0.25, size * 0.65)
        elif m == 1 and rng.random() < 0.65 and current is not None:
            subject = Subject(current.color, current.shape, current.size, current.x, current.y)
        else:
            color = rng.choice([c for c in COLORS if current is None or c != current.color])
            shape = rng.choice(SHAPES)
            subject = Subject(color, shape, rng.randint(4, 6), size * 0.5, size * 0.5)
        action = rng.choice(ACTIONS)
        if m == 0 and action in {"disappear", "rotate"}:
            action = "move_right"
        event_frames = _render_event(subject, action, config.chunks_per_event * config.chunk_frames,
                                     size, env, rng)
        frames.extend(event_frames)
        instructions.append(_instruction(subject, action))
        captions.append(_caption(subject, action, env, previous))
        reasonings.append("" if previous is None else _reasoning(previous, subject, action))
        event_ids.extend([m] * config.chunks_per_event)
        subjects.append(subject)
        previous, current = current, subject

    arr = np.stack(frames, axis=0)  # T,H,W,3
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
    keyframes = []
    for c in range(tensor.shape[0] // config.chunk_frames):
        start = c * config.chunk_frames
        mid = start + config.chunk_frames // 2
        frame = arr[mid]
        keyframes.append(torch.from_numpy(_resize(frame, config.tokenizer_image_size))
                         .permute(2, 0, 1).float().div(127.5).sub(1.0))
    return {
        "frames": tensor,
        "keyframes": torch.stack(keyframes),
        "instructions": instructions,
        "captions": captions,
        "reasonings": reasonings,
        "event_ids": event_ids,
        "subjects": [s.__dict__ for s in subjects],
        "environment": env,
    }


class SyntheticEventDataset(Dataset):
    def __init__(self, config: DataConfig, num_samples: int, multi_event: bool, seed: int = 0):
        self.config = config
        self.num_samples = num_samples
        self.multi_event = multi_event
        self.seed = seed
        self.samples = [make_sample(config, random.Random(seed * 100003 + i), multi_event)
                        for i in range(num_samples)]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.samples[index]


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "frames": torch.stack([b["frames"] for b in batch]),
        "keyframes": torch.stack([b["keyframes"] for b in batch]),
        "event_ids": [b["event_ids"] for b in batch],
        "instructions": [b["instructions"] for b in batch],
        "captions": [b["captions"] for b in batch],
        "reasonings": [b["reasonings"] for b in batch],
        "subjects": [b["subjects"] for b in batch],
        "environments": [b["environment"] for b in batch],
    }
    return out


def corpus_texts(config: DataConfig) -> list[str]:
    """Collect every template text so the tokenizer covers the full corpus."""
    texts: list[str] = []
    for env in ENVIRONMENTS:
        for color in COLORS:
            for shape in SHAPES:
                subject = Subject(color, shape, 5, 0, 0)
                for action in ACTIONS:
                    texts.append(_instruction(subject, action))
                    texts.append(_caption(subject, action, env, None))
                    texts.append(_caption(subject, action, env, subject))
                    texts.append(_reasoning(subject, subject, action))
                    other = Subject("blue", "cube", 5, 0, 0)
                    texts.append(_reasoning(subject, other, action))
    texts.extend([
        "You are a helpful assistant.",
        "system", "user", "assistant",
        "Generate a continuous sequence of video frames based on the following instruction:",
        "Continue the video frames based on the updated instruction:",
        "Optional duration:", "seconds", "Unspecified.",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
    ])
    return texts
