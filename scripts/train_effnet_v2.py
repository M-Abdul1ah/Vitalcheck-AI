"""Retrain DermaVC-Net (EfficientNet-B0, 7 classes) on HAM10000 + MSLDv2.0.

CPU-friendly, time-bounded. Saves a plain state_dict compatible with
src/skin_model.py, plus metrics and a calibration policy.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


class CSVDataset(Dataset):
    def __init__(self, csv_path: Path, root: Path, transform, max_per_class: int | None = None, seed: int = 7):
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8", newline="")))
        if max_per_class:
            rng = random.Random(seed)
            by_class: dict[str, list[dict]] = {}
            for row in rows:
                by_class.setdefault(row["dx"], []).append(row)
            rows = []
            for dx, items in sorted(by_class.items()):
                rng.shuffle(items)
                rows.extend(items[:max_per_class])
        self.items = [(root / row["path"], CLASS_TO_IDX[row["dx"]]) for row in rows]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as img:
            image = img.convert("RGB")
        return self.transform(image), label


def make_model(pretrained: bool, train_last_stage: bool):
    try:
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
    except TypeError:
        model = models.efficientnet_b0(pretrained=pretrained)
    in_features = model.classifier[1].in_features
    model.classifier = torch.nn.Sequential(torch.nn.Dropout(p=0.3), torch.nn.Linear(in_features, len(CLASSES)))
    if train_last_stage:
        for name, param in model.features.named_parameters():
            param.requires_grad = name.startswith("8.") or name.startswith("7.")
    else:
        for param in model.parameters():
            param.requires_grad = False
        for param in model.classifier.parameters():
            param.requires_grad = True
    return model


def predict_logits(model, loader, device):
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            logits.append(model(x.to(device)).cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def best_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.arange(0.5, 4.01, 0.1):
        z = logits / t
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        nll = -np.mean(np.log(p[np.arange(len(labels)), labels] + 1e-12))
        if nll < best_nll:
            best_t, best_nll = float(t), float(nll)
    return best_t


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-per-class", type=int, default=800)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--pretrained", type=int, default=1)
    parser.add_argument("--train-last-stage", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = ROOT / "data" / "vision_v2"
    splits = ROOT / "training" / "splits_v2"

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = CSVDataset(splits / "train.csv", data_root, train_tf, args.max_per_class, args.seed)
    val_ds = CSVDataset(splits / "val.csv", data_root, eval_tf, args.max_per_class, args.seed)
    test_ds = CSVDataset(splits / "test.csv", data_root, eval_tf, args.max_per_class, args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"data: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}", flush=True)

    model = make_model(bool(args.pretrained), bool(args.train_last_stage)).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    criterion = torch.nn.CrossEntropyLoss()
    best_val = 0.0
    best_state = None
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
        vl, vy = predict_logits(model, val_loader, device)
        val_acc = float((vl.argmax(1) == vy).mean())
        print(f"epoch {epoch}/{args.epochs} loss {running / len(train_loader):.4f} val_acc {val_acc:.4f} elapsed {time.time()-started:.0f}s", flush=True)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    tl, ty = predict_logits(model, test_loader, device)
    vl, vy = predict_logits(model, val_loader, device)
    temp = best_temperature(vl, vy)
    temp_logits = tl / temp
    test_acc = float((temp_logits.argmax(1) == ty).mean())
    mel_idx = CLASS_TO_IDX["mel"]
    mel_prob = np.exp(temp_logits[:, mel_idx] - temp_logits.max(1, keepdims=True))
    mel_prob /= mel_prob.sum(1, keepdims=True)
    auc = float(roc_auc_score((ty == mel_idx).astype(int), mel_prob[:, mel_idx]))
    print(f"FINAL test_acc {test_acc:.4f} auc {auc:.4f} temp {temp:.4f} elapsed {time.time()-started:.0f}s", flush=True)

    models_dir = ROOT / "models"
    out = models_dir / "C_effnet_finetune_seed7_v2.pt"
    torch.save(best_state, out)
    results = ROOT / "training" / "results"
    metrics = {
        "source": "HAM10000 + MSLDv2.0 (HF ahmed-ai/skin-lesions-classification-dataset)",
        "classes": CLASSES,
        "train_images": len(train_ds),
        "val_images": len(val_ds),
        "test_images": len(test_ds),
        "test_acc": round(test_acc, 4),
        "melanoma_auc": round(auc, 4),
        "temperature": round(temp, 6),
        "epochs": args.epochs,
        "max_per_class": args.max_per_class,
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "seconds": round(time.time() - started, 1),
    }
    (results / "vision_v2_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    policy = {
        "temperature": round(temp, 6),
        "melanoma_threshold": 0.25,
        "min_confidence": 0.5,
        "min_margin": 0.10,
        "max_entropy": 1.70,
    }
    (results / "final_policy_v2.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
