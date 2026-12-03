"""Evaluate the miniature Semantic Forcing pipeline and its ablations.

Metrics
-------
* planner token accuracy: free-running generated semantic tokens vs. TA-Tok
  tokens of the ground-truth keyframes;
* PSNR / temporal consistency of streamed frames vs. ground-truth frames;
* memory retrieval statistics.

Ablations: w/o planner (ground-truth semantic tokens), w/o CoT, w/o memory,
w/o semantic conditioning.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DataConfig
from src.data import SyntheticEventDataset
from src.inference import StreamConfig, StreamingSemanticForcing
from src.renderer import retrieve_memory, semantic_descriptor


def psnr_uint8(gen: np.ndarray, gt: torch.Tensor) -> float:
    if gt.ndim == 4:
        return float(np.mean([psnr_uint8(gen[t], gt[t]) for t in range(gt.shape[0])]))
    gt_np = ((gt.permute(1, 2, 0).cpu().clamp(-1, 1) + 1) * 127.5).byte().numpy()
    mse = ((gen.astype(np.float64) - gt_np.astype(np.float64)) ** 2).mean()
    return float(10.0 * math.log10(255.0 ** 2 / max(mse, 1e-8)))


def temporal_consistency(frames: np.ndarray) -> float:
    if len(frames) < 2:
        return 0.0
    return float(np.abs(np.diff(frames.astype(np.float32), axis=0)).mean() / 255.0)


@torch.no_grad()
def planner_rollout(engine: StreamingSemanticForcing, sample: dict, use_cot: bool):
    device = engine.cfg.device
    gt_tokens = engine.tokenizer.tokenize(sample["keyframes"].to(device)).cpu()
    context = engine._initial_context(sample["instructions"][0])
    gen_tokens, reasonings = [], []
    for m, instruction in enumerate(sample["instructions"]):
        if m > 0:
            context = engine._next_context(context, instruction)
        out = engine.planner.generate_event(context, engine.data_config.chunks_per_event,
                                             with_cot=(m > 0 and use_cot),
                                             duration=engine.cfg.duration)
        context = out["context_ids"]
        gen_tokens.append(torch.tensor(out["visual_tokens"], dtype=torch.long))
        reasonings.append(out["reasoning"])
    gen = torch.cat(gen_tokens, dim=0)
    correct = (gen == gt_tokens).float()
    return {
        "token_accuracy": float(correct.mean()),
        "first_chunk_accuracy": float(correct[::engine.data_config.chunks_per_event].mean()),
        "later_chunk_accuracy": float(correct[1::engine.data_config.chunks_per_event].mean()),
        "reasonings": reasonings,
    }


def retrieval_stats(engine: StreamingSemanticForcing, sample: dict):
    device = engine.cfg.device
    tokens = engine.tokenizer.tokenize(sample["keyframes"].to(device))
    descs = []
    retrieved = []
    for c in range(tokens.shape[0]):
        desc = semantic_descriptor(engine.tokenizer.decode_features(tokens[c:c + 1]))[0]
        descs.append(desc)
        if len(descs) > 1:
            retrieved.append(retrieve_memory(torch.stack(descs), c, engine.cfg.local_window))
    valid = [r for r in retrieved if r is not None]
    return {
        "retrievals": retrieved,
        "n_retrieved": len(valid),
        "same_event": float(np.mean([r // engine.data_config.chunks_per_event ==
                                     (i + 1) // engine.data_config.chunks_per_event
                                     for i, r in enumerate(retrieved) if r is not None]))
        if valid else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs")
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", default="runs/eval")
    args = parser.parse_args()

    data_config = DataConfig()
    val_ds = SyntheticEventDataset(data_config, args.num_samples, True, seed=99)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"configs": {}, "planner": {}, "retrieval": []}

    configs = {
        "full": dict(use_planner=True, use_cot=True, use_memory=True, use_semantic=True),
        "gt_tokens": dict(use_planner=False, use_cot=False, use_memory=True, use_semantic=True),
        "no_cot": dict(use_planner=True, use_cot=False, use_memory=True, use_semantic=True),
        "no_memory": dict(use_planner=True, use_cot=True, use_memory=False, use_semantic=True),
        "no_semantic": dict(use_planner=True, use_cot=True, use_memory=True, use_semantic=False),
    }

    # Planner token accuracy (does not render)
    for use_cot in (True, False):
        engine = StreamingSemanticForcing.load(
            args.checkpoint, data_config,
            StreamConfig(device=args.device, duration=8, use_cot=use_cot, use_planner=True))
        rows = [planner_rollout(engine, sample, use_cot) for sample in val_ds.samples]
        results["planner"][f"cot_{use_cot}"] = {
            "token_accuracy": float(np.mean([r["token_accuracy"] for r in rows])),
            "first_chunk_accuracy": float(np.mean([r["first_chunk_accuracy"] for r in rows])),
            "later_chunk_accuracy": float(np.mean([r["later_chunk_accuracy"] for r in rows])),
            "sample_reasonings": rows[0]["reasonings"],
        }
        print(json.dumps({"planner": results["planner"][f"cot_{use_cot}"]}, ensure_ascii=False))

    for name, switches in configs.items():
        engine = StreamingSemanticForcing.load(
            args.checkpoint, data_config,
            StreamConfig(device=args.device, duration=8, seed=0, **switches))
        psnrs, consistencies, logs = [], [], []
        for idx, sample in enumerate(val_ds.samples):
            result = engine.stream(sample["instructions"], out_dir / name / str(idx),
                                   ground_truth=sample if not switches["use_planner"] else None)
            psnrs.append(psnr_uint8(result["frames"], sample["frames"]))
            consistencies.append(temporal_consistency(result["frames"]))
            logs.append(result["log"])
        results["configs"][name] = {
            "switches": switches,
            "psnr": float(np.mean(psnrs)),
            "temporal_consistency": float(np.mean(consistencies)),
            "samples": len(psnrs),
        }
        print(json.dumps({"config": name, **results["configs"][name]}))

    engine = StreamingSemanticForcing.load(
        args.checkpoint, data_config,
        StreamConfig(device=args.device, duration=8, use_planner=True))
    results["retrieval"] = [retrieval_stats(engine, sample) for sample in val_ds.samples]

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps({"saved": str(out_dir / "metrics.json")}))


if __name__ == "__main__":
    main()
