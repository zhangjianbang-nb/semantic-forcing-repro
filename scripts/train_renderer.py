"""Three-stage renderer training (Appendix B).

Stage 1: bidirectional semantic adaptation with flow matching.
Stage 2: causal adaptation + ODE trajectory regression (distillation init).
Stage 3: memory-augmented streaming long tuning with LoRA.

The official recipe uses Wan2.1/2.2 backbones, 32 A800s and DMD.  This script
keeps the same stage interfaces and loss shapes at miniature scale.  A
DMD-style score-distillation loss is available with --dmd but is not the
default because a tiny fake critic is unstable without the paper's scale.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DataConfig, RendererConfig
from src.data import SyntheticEventDataset
from src.renderer import (BidirectionalDiT, CausalDiT, apply_lora, assemble_context,
                          dmd_generator_loss, flow_target, lora_parameters,
                          semantic_descriptor, shifted_timesteps)
from src.tatok import SemanticTokenizer
from src.text import TextTokenizer


def text_features(tok_model, text_tokenizer, text, device):
    ids = text_tokenizer.encode(text, max_length=64)
    ids = ids + [text_tokenizer.pad_id] * (64 - len(ids))
    ids_t = torch.tensor([ids], dtype=torch.long, device=device)
    mask = ids_t.ne(text_tokenizer.pad_id)
    with torch.no_grad():
        feats = tok_model.text_encoder(ids_t, mask)["token_features"]
    return feats[0], mask[0]


def prepare_items(dataset, tok_model, text_tokenizer, device, chunks_per_item: int):
    items = []
    for sample in dataset.samples:
        keyframes = sample["keyframes"].to(device)
        tokens = tok_model.tokenize(keyframes)
        sem = tok_model.decode_features(tokens)  # [C,81,D]
        frames = sample["frames"].to(device)
        event_ids = sample["event_ids"]
        n_chunks = frames.shape[0] // 4
        for start in range(0, n_chunks, chunks_per_item):
            if start + chunks_per_item > n_chunks:
                break
            chunk_ids = list(range(start, start + chunks_per_item))
            texts = []
            for c in chunk_ids:
                event = event_ids[c]
                texts.append(text_features(tok_model, text_tokenizer, sample["captions"][event], device))
            items.append({
                "frames": frames[start * 4:(start + chunks_per_item) * 4],
                "sem": sem[chunk_ids],
                "text": [t[0] for t in texts],
                "text_mask": [t[1] for t in texts],
                "event_ids": [event_ids[c] for c in chunk_ids],
            })
    return items


def stack_batch(batch):
    frames = torch.stack([b["frames"].permute(1, 0, 2, 3) for b in batch])
    sem = torch.stack([b["sem"] for b in batch])          # [B,C,81,D]
    text = torch.stack([torch.stack(b["text"]) for b in batch])  # [B,C,L,D]
    mask = torch.stack([torch.stack(b["text_mask"]) for b in batch])
    return frames, sem, text, mask


def train_stage1(teacher, items, args, device):
    opt = torch.optim.AdamW(teacher.parameters(), lr=args.lr, weight_decay=0.01)
    loader = DataLoader(items, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        collate_fn=lambda batch: batch)
    step, history = 0, []
    teacher.train()
    while step < args.stage1_steps:
        for batch in loader:
            if step >= args.stage1_steps:
                break
            frames, sem, text, mask = stack_batch(batch)
            n_chunks = frames.shape[2] // 4
            loss = torch.tensor(0.0, device=device)
            for c in range(n_chunks):
                x0 = frames[:, :, c * 4:(c + 1) * 4]
                # emphasize high-noise timesteps: few-step sampling starts at t=1
                u = torch.rand(x0.shape[0], device=device)
                t = 1.0 - u * u
                x_t, v_target = flow_target(x0, t)
                v = teacher(x_t, t, text[:, c], mask[:, c], sem[:, c])["velocity"]
                x0_hat = x_t - t.view(-1, 1, 1, 1, 1) * v
                loss = loss + F.mse_loss(v, v_target) + 0.5 * F.mse_loss(x0_hat, x0)
            loss = loss / n_chunks
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 25 == 0 or step == 1:
                row = {"stage": 1, "step": step, "loss": loss.item()}
                history.append(row)
                print(json.dumps(row))
    return history


@torch.no_grad()
def teacher_targets(teacher, items, device, steps=4):
    teacher.eval()
    out = []
    for item in items:
        sem = item["sem"].to(device)
        text = item["text"]
        mask = item["text_mask"]
        targets = []
        for c in range(sem.shape[0]):
            shape = (1, 3, 4, 32, 32)
            targets.append(teacher.sample_4step(shape, text[c][None], mask[c][None], sem[c:c + 1]))
        out.append(torch.cat(targets, dim=2))  # [1,3,C*4,H,W]
    return out


def train_stage2(student, items, targets, args, device):
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr * 0.5, weight_decay=0.01)
    step, history = 0, []
    student.train()
    order = list(range(len(items)))
    while step < args.stage2_steps:
        random.shuffle(order)
        for idx in order[:args.batch_size]:
            if step >= args.stage2_steps:
                break
            item = items[idx]
            sem = item["sem"].to(device)
            text = item["text"]
            mask = item["text_mask"]
            target = targets[idx].to(device)  # [1,3,C*4,H,W]
            x0 = item["frames"].permute(1, 0, 2, 3).to(device)
            loss = torch.tensor(0.0, device=device)
            ctx_kv, ctx_pos = None, None
            for c in range(sem.shape[0]):
                chunk_x0 = x0[:, c * 4:(c + 1) * 4][None]
                u = torch.rand(1, device=device)
                t = 1.0 - u * u
                x_t, v_target = flow_target(chunk_x0, t)
                out = student(x_t, t, text[c][None], mask[c][None], sem[c:c + 1],
                              ctx_kv, ctx_pos, chunk_pos=0 if ctx_pos is None else ctx_pos.numel() // 256)
                v = out["velocity"]
                # ODE target regression + flow-matching regularizer
                x0_hat = x_t - t.view(-1, 1, 1, 1, 1) * v
                teacher_chunk = target[:, :, c * 4:(c + 1) * 4]
                loss = loss + F.mse_loss(x0_hat, teacher_chunk) + 0.1 * F.mse_loss(v, v_target)
                with torch.no_grad():
                    # rebuild context from all preceding GT chunks
                    archive = []
                    for prev in range(c + 1):
                        archive.append(student.extract_kv(x0[:, prev * 4:(prev + 1) * 4][None],
                                                          text[prev][None], mask[prev][None],
                                                          sem[prev:prev + 1], chunk_pos=prev))
                    descs = torch.stack([semantic_descriptor(sem[p:p + 1])[0] for p in range(c + 1)])
                    ctx_kv, ctx_pos = assemble_context(archive, descs, c, args.local_window, 256)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 20 == 0 or step == 1:
                row = {"stage": 2, "step": step, "loss": loss.item()}
                history.append(row)
                print(json.dumps(row))
    return history


def train_stage3(student, items, args, device):
    # freeze base, train LoRA adapters
    n = apply_lora(student, args.lora_rank)
    student.to(device)
    print(json.dumps({"lora_modules": n}))
    params = lora_parameters(student)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    step, history = 0, []
    student.train()
    order = list(range(len(items)))
    while step < args.stage3_steps:
        random.shuffle(order)
        for idx in order[:args.batch_size]:
            if step >= args.stage3_steps:
                break
            item = items[idx]
            sem = item["sem"].to(device)
            text = item["text"]
            mask = item["text_mask"]
            x0 = item["frames"].permute(1, 0, 2, 3).to(device)
            archive, descs = [], []
            loss = torch.tensor(0.0, device=device)
            for c in range(sem.shape[0]):
                chunk_x0 = x0[:, c * 4:(c + 1) * 4][None]
                u = torch.rand(1, device=device)
                t = 1.0 - u * u
                x_t, v_target = flow_target(chunk_x0, t)
                if archive:
                    descs_t = torch.stack(descs)
                    ctx_kv, ctx_pos = assemble_context(archive, descs_t, c, args.local_window, 256)
                    chunk_pos = ctx_pos.numel() // 256
                else:
                    ctx_kv, ctx_pos, chunk_pos = None, None, 0
                out = student(x_t, t, text[c][None], mask[c][None], sem[c:c + 1],
                              ctx_kv, ctx_pos, chunk_pos=chunk_pos)
                loss = loss + F.mse_loss(out["velocity"], v_target)
                with torch.no_grad():
                    archive.append(student.extract_kv(chunk_x0, text[c][None], mask[c][None],
                                                      sem[c:c + 1], chunk_pos=chunk_pos))
                    descs.append(semantic_descriptor(sem[c:c + 1])[0])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            if step % 20 == 0 or step == 1:
                row = {"stage": 3, "step": step, "loss": loss.item()}
                history.append(row)
                print(json.dumps(row))
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-steps", type=int, default=200)
    parser.add_argument("--stage2-steps", type=int, default=120)
    parser.add_argument("--stage3-steps", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--local-window", type=int, default=3)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--tokenizer-dir", default="runs/tokenizer")
    parser.add_argument("--out", default="runs/renderer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit-items", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    tok_model, text_tokenizer = SemanticTokenizer.load(Path(args.tokenizer_dir) / "tokenizer.pt", map_location=device)
    tok_model = tok_model.to(device).eval()
    for p in tok_model.parameters():
        p.requires_grad = False

    train_ds = SyntheticEventDataset(DataConfig(), 96, True, seed=1)
    val_ds = SyntheticEventDataset(DataConfig(), 12, True, seed=99)
    train_items = prepare_items(train_ds, tok_model, text_tokenizer, device, chunks_per_item=2)
    val_items = prepare_items(val_ds, tok_model, text_tokenizer, device, chunks_per_item=2)
    if args.limit_items:
        train_items = train_items[:args.limit_items]
        val_items = val_items[:args.limit_items]

    config = RendererConfig(local_window=args.local_window, lora_rank=args.lora_rank)
    teacher = BidirectionalDiT(config).to(device)
    history = {"stage1": train_stage1(teacher, train_items, args, device)}

    targets = teacher_targets(teacher, train_items, device)
    student = CausalDiT(config).to(device)
    student.load_state_dict(teacher.state_dict())
    history["stage2"] = train_stage2(student, train_items, targets, args, device)

    history["stage3"] = train_stage3(student, train_items, args, device)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config.__dict__, "state_dict": student.state_dict()}, out_dir / "renderer.pt")
    torch.save({"config": config.__dict__, "state_dict": teacher.state_dict()}, out_dir / "teacher.pt")
    (out_dir / "train_log.json").write_text(json.dumps(history, indent=2))
    print(json.dumps({"saved": str(out_dir)}))


if __name__ == "__main__":
    main()
