"""Train a character n-gram BiGRU for DermaVC-Text.

Word BiGRU (0.67) and character BiGRU (0.59) overfit the templated train split
and transfer poorly to the paraphrased locked test split. Character 3-grams
share most surface forms with unseen paraphrases, the same property that makes
the TF-IDF baseline strong, while still being a genuine recurrent model.

Usage:
    venv/Scripts/python.exe scripts/train_rnn_ngram_text.py --epochs 20
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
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
OUT = ROOT / "models" / "text_models" / "model_r_bigru_ngram.pt"
RESULTS = ROOT / "training" / "results" / "text_results"
MAX_LEN = 120


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def ngrams(text: str, n: int = 3):
    s = normalize(text)
    padded = " " * (n - 1) + s + " " * (n - 1)
    return [padded[i : i + n] for i in range(len(padded) - n + 1)][:MAX_LEN]


def encode(rows: pd.DataFrame, vocab: dict, label2id: dict, drop: float = 0.0):
    data = []
    for text, label in zip(rows["text"], rows["label"]):
        grams = ngrams(text)
        if drop:
            grams = [g for g in grams if random.random() > drop] or grams[:1]
        ids = [vocab.get(g, 1) for g in grams]
        data.append((ids or [1], label2id[label]))
    return data


def collate(batch):
    maxlen = max(len(ids) for ids, _ in batch)
    x = torch.tensor([ids + [0] * (maxlen - len(ids)) for ids, _ in batch])
    mask = torch.tensor([[1] * len(ids) + [0] * (maxlen - len(ids)) for ids, _ in batch])
    y = torch.tensor([label for _, label in batch])
    return x, mask, y


class NgramBiGRU(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden, num_classes, dropout):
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
def predict(model, rows, vocab, label2id, batch_size=128):
    loader = torch.utils.data.DataLoader(encode(rows, vocab, label2id), batch_size=batch_size, collate_fn=collate)
    model.eval()
    preds = []
    for x, mask, _ in loader:
        preds.extend(model(x, mask).argmax(-1).tolist())
    inv = {v: k for k, v in label2id.items()}
    return [inv[i] for i in preds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=5)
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
        counter.update(ngrams(text))
    vocab = {"<pad>": 0, "<unk>": 1, **{g: i + 2 for i, (g, c) in enumerate(counter.most_common(16000)) if c >= 2}}
    loader = torch.utils.data.DataLoader(
        encode(train, vocab, label2id, drop=0.08),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(7),
        collate_fn=collate,
    )

    model = NgramBiGRU(len(vocab), 64, 128, len(label2id), 0.4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_f1, best_state, best_epoch, history = -1.0, None, 0, []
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
        preds = predict(model, val, vocab, label2id)
        acc, f1 = accuracy_score(val["label"], preds), f1_score(val["label"], preds, average="macro")
        history.append({"epoch": epoch, "loss": round(running / len(loader), 4), "val_acc": round(acc, 4), "val_macro_f1": round(f1, 4)})
        print(f"epoch {epoch}/{args.epochs} loss={running/len(loader):.4f} val_acc={acc:.4f} val_f1={f1:.4f} elapsed={time.time()-t0:.0f}s", flush=True)
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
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
            "vocab": vocab,
            "label2id": label2id,
            "config": {"embed_dim": 64, "hidden": 128, "max_len": MAX_LEN, "dropout": 0.4, "analyzer": "char3"},
        },
        str(OUT),
    )
    val_preds, test_preds = predict(model, val, vocab, label2id), predict(model, test, vocab, label2id)
    t1 = time.time()
    _ = predict(model, test, vocab, label2id, batch_size=1)
    ms = (time.time() - t1) / len(test) * 1000
    metrics = {
        "model": "Model R - Character 3-gram BiGRU",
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
    with open(RESULTS / "rnn_ngram_bigru_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("FINAL", json.dumps({k: v for k, v in metrics.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
