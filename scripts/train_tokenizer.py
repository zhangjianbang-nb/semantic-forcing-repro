"""Train the TA-Tok-style semantic tokenizer on the synthetic corpus."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DataConfig, TokenizerConfig, TrainConfig
from src.data import SyntheticEventDataset, corpus_texts
from src.tatok import SemanticTokenizer, reconstruction_psnr
from src.text import TextTokenizer


class ChunkTextDataset(Dataset):
    def __init__(self, config: DataConfig, num_samples: int, multi_event: bool, seed: int):
        self.base = SyntheticEventDataset(config, num_samples, multi_event, seed)
        self.items = []
        for sample in self.base.samples:
            n_chunks = sample["keyframes"].shape[0]
            chunks_per_event = n_chunks // len(sample["instructions"])
            for c in range(n_chunks):
                event = c // chunks_per_event
                self.items.append((sample["keyframes"][c], sample["instructions"][event]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate(batch):
    images = torch.stack([b[0] for b in batch])
    texts = [b[1] for b in batch]
    return images, texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", default="runs/tokenizer")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    data_config = DataConfig()
    tokenizer_config = TokenizerConfig()
    text_tokenizer = TextTokenizer.from_texts(corpus_texts(data_config))
    train_ds = ChunkTextDataset(data_config, 512, True, seed=1)
    val_ds = ChunkTextDataset(data_config, 64, True, seed=99)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate, drop_last=True)

    model = SemanticTokenizer(tokenizer_config, len(text_tokenizer)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    step = 0
    history = []
    model.train()
    while step < args.steps:
        for images, texts in train_loader:
            if step >= args.steps:
                break
            images = images.to(device)
            ids = [text_tokenizer.encode(t, max_length=64) for t in texts]
            max_len = max(len(x) for x in ids)
            ids = torch.tensor([x + [text_tokenizer.pad_id] * (max_len - len(x)) for x in ids], device=device)
            mask = ids.ne(text_tokenizer.pad_id)
            out = model(images, ids, mask)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 25 == 0 or step == 1:
                with torch.no_grad():
                    psnr = reconstruction_psnr(out["recon"], images).mean().item()
                row = {
                    "step": step, "loss": out["loss"].item(), "rec": out["rec_loss"].item(),
                    "vq": out["vq_loss"].item(), "contrastive": out["contrastive_loss"].item(),
                    "align": out["align_loss"].item(), "psnr": psnr,
                }
                history.append(row)
                print(json.dumps(row))

    # validation: reconstruction and image->text Recall@1
    model.eval()
    psnrs, recalls = [], []
    with torch.no_grad():
        for images, texts in val_loader:
            images = images.to(device)
            ids = [text_tokenizer.encode(t, max_length=64) for t in texts]
            max_len = max(len(x) for x in ids)
            ids = torch.tensor([x + [text_tokenizer.pad_id] * (max_len - len(x)) for x in ids], device=device)
            mask = ids.ne(text_tokenizer.pad_id)
            out = model(images, ids, mask)
            psnrs.append(reconstruction_psnr(out["recon"], images).mean().item())
            logits = out["logits"]
            pred = logits.argmax(-1)
            recalls.append((pred == torch.arange(len(pred), device=device)).float().mean().item())
    metrics = {"psnr": sum(psnrs) / len(psnrs), "recall@1": sum(recalls) / len(recalls)}

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "tokenizer.pt", text_tokenizer)
    text_tokenizer.save(out_dir / "vocab.json")
    (out_dir / "train_log.json").write_text(json.dumps({"history": history, "metrics": metrics}, indent=2))
    print(json.dumps({"metrics": metrics}))


if __name__ == "__main__":
    main()
