"""Fine-tune the multilingual MiniLM classifier (Model C v2).

Starts from the existing DermaVC-Text transformer checkpoint and retrains it on
the 28-class, three-language symptom dataset with a proper schedule. The best
checkpoint on validation macro-F1 is written to models/text_models/model_c_v2
and evaluated once on the locked test split.

Usage:
    venv/Scripts/python.exe scripts/train_text_transformer_v2.py --epochs 10
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "models" / "text_models" / "model_c_reproducible_best"
DATA = ROOT / "data" / "text_dataset"
OUT = ROOT / "models" / "text_models" / "model_c_v2"
RESULTS = ROOT / "training" / "results" / "text_results"


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv")


def make_loader(rows: pd.DataFrame, tok, max_len: int, batch_size: int, shuffle: bool):
    label_list = sorted(rows["label"].unique())
    label2id = {label: i for i, label in enumerate(label_list)}
    texts = rows["text"].astype(str).tolist()
    labels = [label2id[label] for label in rows["label"]]
    enc = tok(texts, truncation=True, max_length=max_len, padding=False)
    items = [
        ({k: v[i] for k, v in enc.items()}, labels[i])
        for i in range(len(texts))
    ]

    def collate(batch):
        maxlen = max(len(x[0]["input_ids"]) for x in batch)
        input_ids, attention_mask, token_type_ids, y = [], [], [], []
        for ids, label in batch:
            pad = maxlen - len(ids["input_ids"])
            input_ids.append(ids["input_ids"] + [tok.pad_token_id] * pad)
            attention_mask.append(ids.get("attention_mask", [1] * len(ids["input_ids"])) + [0] * pad)
            token_type_ids.append(ids.get("token_type_id", [0] * len(ids["input_ids"])) + [0] * pad)
            y.append(label)
        return (
            torch.tensor(input_ids),
            torch.tensor(attention_mask),
            torch.tensor(token_type_ids),
            torch.tensor(y),
        )

    generator = torch.Generator().manual_seed(1234) if shuffle else None
    return torch.utils.data.DataLoader(
        items,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=collate,
    ), label2id


@torch.no_grad()
def predict(model, rows: pd.DataFrame, tok, label2id: dict, max_len: int, batch_size: int):
    loader, _ = make_loader(rows, tok, max_len, batch_size, shuffle=False)
    model.eval()
    preds, probs = [], []
    for input_ids, attention_mask, token_type_ids, _ in loader:
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        p = torch.softmax(out.logits, dim=-1)
        probs.extend(p.cpu().numpy())
        preds.extend(p.argmax(-1).cpu().numpy())
    inv = {v: k for k, v in label2id.items()}
    return [inv[i] for i in preds], np.asarray(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--train-layers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=4)
    args = ap.parse_args()

    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    torch.set_num_threads(4)

    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    tok = AutoTokenizer.from_pretrained(str(BASE))
    model = AutoModelForSequenceClassification.from_pretrained(str(BASE))
    # Freeze the pretrained embedding table and all but the last few encoder
    # layers: backpropagating through all 12 layers is far too slow on CPU and
    # overfits a 2k-row training split. The final layers and classifier adapt.
    for param in model.bert.embeddings.parameters():
        param.requires_grad_(False)
    layers = list(model.bert.encoder.layer)
    for layer in layers[: max(0, len(layers) - args.train_layers)]:
        for param in layer.parameters():
            param.requires_grad_(False)
    model.train()

    train_loader, label2id = make_loader(train, tok, args.max_len, args.batch_size, shuffle=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs

    def lr_at(step: int) -> float:
        warmup = max(1, int(total_steps * 0.08))
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    history = []
    t0 = time.time()
    step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for input_ids, attention_mask, token_type_ids, y in train_loader:
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            optimizer.zero_grad(set_to_none=True)
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=y,
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            running += float(out.loss.item())
            step += 1

        preds, _ = predict(model, val, tok, label2id, args.max_len, args.batch_size)
        acc = accuracy_score(val["label"], preds)
        f1 = f1_score(val["label"], preds, average="macro")
        history.append({"epoch": epoch, "train_loss": round(running / steps_per_epoch, 4), "val_acc": round(acc, 4), "val_macro_f1": round(f1, 4)})
        print(f"epoch {epoch}/{args.epochs} loss={running/steps_per_epoch:.4f} val_acc={acc:.4f} val_f1={f1:.4f} elapsed={time.time()-t0:.0f}s", flush=True)

        if f1 > best_f1:
            best_f1 = f1
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().clone() for k, v in model.state_dict().items()})

        if epoch - best_epoch >= args.patience:
            print(f"early stop at epoch {epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUT), safe_serialization=True)
    tok.save_pretrained(str(OUT))
    with open(OUT / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)

    val_preds, _ = predict(model, val, tok, label2id, args.max_len, args.batch_size)
    test_preds, _ = predict(model, test, tok, label2id, args.max_len, args.batch_size)
    t1 = time.time()
    _ = predict(model, test, tok, label2id, args.max_len, 1)
    ms = (time.time() - t1) / len(test) * 1000

    metrics = {
        "model": "Model C v2 - fine-tuned multilingual MiniLM",
        "best_epoch": best_epoch,
        "val_acc": round(accuracy_score(val["label"], val_preds), 4),
        "val_macro_f1": round(f1_score(val["label"], val_preds, average="macro"), 4),
        "test_acc": round(accuracy_score(test["label"], test_preds), 4),
        "test_macro_f1": round(f1_score(test["label"], test_preds, average="macro"), 4),
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "trainable_params_M": round(sum(p.numel() for p in trainable) / 1e6, 2),
        "ms_per_query_cpu": round(ms, 1),
        "history": history,
        "per_language": {},
    }
    for lang in ["en", "roman", "ur"]:
        ix = test.index[test["language"] == lang]
        metrics["per_language"][lang] = round(accuracy_score(test.loc[ix, "label"], [test_preds[i] for i in ix]), 4)

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "v2_transformer_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("FINAL", json.dumps({k: v for k, v in metrics.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
