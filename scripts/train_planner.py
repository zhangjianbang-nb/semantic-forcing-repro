"""Train the autoregressive semantic planner (Eq. 1, Appendix A)."""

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

from src.config import DataConfig, PlannerConfig
from src.data import SyntheticEventDataset, collate, corpus_texts
from src.planner import SemanticPlanner
from src.tatok import SemanticTokenizer
from src.text import TextTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--tokenizer-dir", default="runs/tokenizer")
    parser.add_argument("--out", default="runs/planner")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    data_config = DataConfig()
    tok_model, text_tokenizer = SemanticTokenizer.load(Path(args.tokenizer_dir) / "tokenizer.pt", map_location=device)
    tok_model = tok_model.to(device).eval()
    for p in tok_model.parameters():
        p.requires_grad = False
    codebook = tok_model.vq.codebook.weight.detach()
    codebook_lm = tok_model.code_to_lm(codebook).detach()

    train_ds = SyntheticEventDataset(data_config, 256, True, seed=1)
    val_ds = SyntheticEventDataset(data_config, 24, True, seed=99)

    @torch.no_grad()
    def encode_sample(sample):
        keyframes = sample["keyframes"].to(device)
        return tok_model.tokenize(keyframes).cpu()

    train_tokens = [encode_sample(s) for s in train_ds.samples]
    val_tokens = [encode_sample(s) for s in val_ds.samples]

    planner = SemanticPlanner(PlannerConfig(), len(text_tokenizer), text_tokenizer,
                              visual_codebook=codebook_lm.to(device)).to(device)
    opt = torch.optim.AdamW(planner.parameters(), lr=args.lr, weight_decay=0.01)
    history = []
    step = 0
    planner.train()
    order = list(range(len(train_ds)))
    random.shuffle(order)
    cursor = 0
    while step < args.steps:
        batch_idx = []
        while len(batch_idx) < args.batch_size:
            if cursor >= len(order):
                random.shuffle(order)
                cursor = 0
            batch_idx.append(order[cursor])
            cursor += 1
        seqs = []
        for idx in batch_idx:
            sample = train_ds.samples[idx]
            seqs.append(planner.build_sequence(
                sample, train_tokens[idx],
                include_duration=bool(random.getrandbits(1)),
                perturb=True, codebook=codebook.cpu(),
            ))
        max_len = max(len(s["input_ids"]) for s in seqs)
        input_ids = torch.full((len(seqs), max_len), text_tokenizer.pad_id, dtype=torch.long)
        labels = torch.full((len(seqs), max_len), -100, dtype=torch.long)
        for i, s in enumerate(seqs):
            n = len(s["input_ids"])
            input_ids[i, :n] = s["input_ids"]
            labels[i, :n] = s["labels"]
        input_ids, labels = input_ids.to(device), labels.to(device)
        out = planner(input_ids, labels)
        align = F.mse_loss(planner.model.embed.weight[planner.visual_offset:], codebook_lm.to(device).detach())
        loss = out["loss"] + 0.01 * align
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 25 == 0 or step == 1:
            row = {"step": step, "loss": out["loss"].item(), "accuracy": out["accuracy"].item(),
                   "align": align.item()}
            history.append(row)
            print(json.dumps(row))

    # teacher-forced validation
    planner.eval()
    accs = []
    with torch.no_grad():
        for sample, tokens in zip(val_ds.samples, val_tokens):
            seq = planner.build_sequence(sample, tokens, include_duration=True, perturb=False)
            out = planner(seq["input_ids"][None].to(device), seq["labels"][None].to(device))
            accs.append(out["accuracy"].item())
    metrics = {"teacher_forced_accuracy": sum(accs) / len(accs)}

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    planner.save(out_dir / "planner.pt")
    (out_dir / "train_log.json").write_text(json.dumps({"history": history, "metrics": metrics}, indent=2))
    print(json.dumps({"metrics": metrics}))


if __name__ == "__main__":
    main()
