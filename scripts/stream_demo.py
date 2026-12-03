"""Generate a streaming demo and a ground-truth comparison sheet.

Example:
    python scripts/stream_demo.py --out demo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DataConfig
from src.data import SyntheticEventDataset
from src.inference import StreamConfig, StreamingSemanticForcing


def to_image(frame: np.ndarray, size: int = 128) -> Image.Image:
    return Image.fromarray(frame).resize((size, size), Image.NEAREST)


def comparison_sheet(gen: np.ndarray, gt: torch.Tensor, path: Path) -> None:
    import torch  # noqa: F401  (kept for type clarity)

    gt_np = ((gt.permute(0, 2, 3, 1).cpu().clamp(-1, 1) + 1) * 127.5).byte().numpy()
    n_chunks = len(gen) // 4
    cell = 128
    sheet = Image.new("RGB", (cell * n_chunks, cell * 2 + 24), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 2), "ground truth", fill=(0, 0, 0))
    draw.text((4, cell + 26), "generated (planner -> renderer)", fill=(0, 0, 0))
    for c in range(n_chunks):
        mid = c * 4 + 2
        sheet.paste(to_image(gt_np[mid], cell), (c * cell, 24))
        sheet.paste(to_image(gen[mid], cell), (c * cell, cell + 48))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs")
    parser.add_argument("--out", default="demo")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--use-cot", action="store_true", default=True)
    parser.add_argument("--no-cot", dest="use_cot", action="store_false")
    parser.add_argument("--visual-temperature", type=float, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_config = DataConfig()
    dataset = SyntheticEventDataset(data_config, 1, True, seed=99)
    sample = dataset.samples[args.sample]

    engine = StreamingSemanticForcing.load(
        args.checkpoint, data_config,
        StreamConfig(device=args.device, duration=8, seed=0, use_cot=args.use_cot,
                     visual_temperature=args.visual_temperature))
    result = engine.stream(sample["instructions"], out_dir, ground_truth=None)
    comparison_sheet(result["frames"], sample["frames"], out_dir / "comparison.png")
    (out_dir / "instructions.json").write_text(json.dumps({
        "instructions": sample["instructions"],
        "captions": sample["captions"],
        "reasonings": sample["reasonings"],
    }, indent=2, ensure_ascii=False))
    print(json.dumps({"gif": result["gif"], "comparison": str(out_dir / "comparison.png"),
                      "frames": result["frames"].shape}))


if __name__ == "__main__":
    main()
