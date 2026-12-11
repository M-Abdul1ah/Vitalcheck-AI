"""Train a character-level BiGRU (RNN) for DermaVC-Text.

The word-level BiGRU memorises the templated train/val split and drops to
~0.67 on the locked, paraphrased test split. Character n-grams share surface
forms across paraphrases, so this variant is the RNN candidate for the paper.

The locked test split is only touched once, after early stopping on val.

Usage:
    venv/Scripts/python.exe scripts/train_rnn_char_text.py --epochs 15
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "text_dataset"
OUT = ROOT / "models" / "text_models" / "model_r_bigru_char.pt"
RESULTS = ROOT / "training" / "results" / "text_results"
MAX_LEN = 160


def encode(rows: pd.DataFrame, char2id: dict, label2id: dict):
    data = []
    for text, label in zip(rows["text"], rows["label"]):
        ids = [char2id.get(c, 1) for c in str(text).lower()[:MAX_LEN]]
        data.append((ids or [1], label2id[label]))
    return data


def collate(batch):
    maxlen = max(len(ids) for ids, _ in batch)
    x = torch.tensor([ids + [0] * (maxlen - len(ids)) for ids, _ in batch])
    mask = torch.tensor([[1] * len(ids) + [0] * (maxlen - len(ids)) for ids, _ in batch])
    y = torch.tensor([label for _, label in batch])
    return x, mask, y


class CharBiGRU(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden: int, num_classes: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * 4, num_classes)

    def forward(self, x, mask):
        out, _ = self.gru(self.embedding(x))
        lengths = mask.sum(1).unsqueeze(-1).clamp(min=1)
        mean = (out * mask.unsqueeze(-1)).sum(1) / lengths
        maxpool = out.masked_fill(mask.unsqueeze(-1) == 0, -1e4).max(1).values
        return self.head(self.dropout(torch.cat([mean, maxpool], dim=-1)))


@torch.no_grad()
def predict(model, rows, char2id, label2id, batch_size=128):
    loader = torch.utils.data.DataLoader(
        encode(rows, char2id, label2id), batch_size=batch_size, collate_fn=collate
    )
    model.eval()
    preds = []
    for x, mask, _ in loader:
        preds.extend(model(x, mask).argmax(-1).tolist())
    inv = {v: k for k, v in label2id.items()}
    return [inv[i] for i in preds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--patience", type=int, default=4)
    args = ap.parse_args()

    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    torch.set_num_threads(4)

    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "val.csv")
    test = pd.read_csv(DATA / "test.csv")
    label2id = {label: i for i, label in enumerate(sorted(train["label"].unique()))}
    counter = Counter()
    for text in train["text"]:
        counter.update(str(text).lower())
    char2id = {"<pad>": 0, "<unk>": 1, **{c: i + 2 for i, (c, _) in enumerate(counter.most_common(254))}}
    loader = torch.utils.data.DataLoader(
        encode(train, char2id, label2id),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(7),
        collate_fn=collate,
    )

    model = CharBiGRU(len(char2id), 64, 128, len(label2id), 0.4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, mask, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x, mask), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.item())
        preds = predict(model, val, char2id, label2id)
        acc = accuracy_score(val["label"], preds)
        f1 = f1_score(val["label"], preds, average="macro")
        history.append({"epoch": epoch, "loss": round(running / len(loader), 4), "val_acc": round(acc, 4), "val_macro_f1": round(f1, 4)})
        print(f"epoch {epoch}/{args.epochs} loss={running/len(loader):.4f} val_acc={acc:.4f} val_f1={f1:.4f} elapsed={time.time()-t0:.0f}s", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().clone() for k, v in model.state_dict().items()})
        if epoch - best_epoch >= args.patience:
            print(f"early stop at epoch {epoch}", flush=True)
            break

    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    torch.save(
        {
            "state_dict": model.state_dict(),
            "char2id": char2id,
            "label2id": label2id,
            "config": {"embed_dim": 64, "hidden": 128, "max_len": MAX_LEN, "dropout": 0.4},
        },
        str(OUT),
    )

    val_preds = predict(model, val, char2id, label2id)
    test_preds = predict(model, test, char2id, label2id)
    t1 = time.time()
    _ = predict(model, test, char2id, label2id, batch_size=1)
    ms = (time.time() - t1) / len(test) * 1000
    metrics = {
        "model": "Model R - Character BiGRU",
        "best_epoch": best_epoch,
        "val_acc": round(accuracy_score(val["label"], val_preds), 4),
        "val_macro_f1": round(f1_score(val["label"], val_preds, average="macro"), 4),
        "test_acc": round(accuracy_score(test["label"], test_preds), 4),
        "test_macro_f1": round(f1_score(test["label"], test_preds, average="macro"), 4),
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "ms_per_query_cpu": round(ms, 1),
        "per_language": {},
        "history": history,
    }
    for lang in ["en", "roman", "ur"]:
        ix = test.index[test["language"] == lang]
        metrics["per_language"][lang] = round(accuracy_score(test.loc[ix, "label"], [test_preds[i] for i in ix]), 4)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "rnn_char_bigru_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("FINAL", json.dumps({k: v for k, v in metrics.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
