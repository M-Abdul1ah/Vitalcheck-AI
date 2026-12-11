"""Measure parameter counts and GFLOPs for both deployed models.

Reports DermaVC-Net (vision) and DermaVC-Text (TF-IDF, RNN, Transformer) in a
single CSV, so the paper can compare them on cost as well as accuracy.

Usage:
    venv/Scripts/python.exe scripts/model_complexity.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "training" / "results" / "model_complexity.csv"
torch.set_num_threads(4)


def flops_of(fn) -> float:
    from torch.utils.flop_counter import FlopCounterMode

    counter = FlopCounterMode(display=False)
    with counter:
        fn()
    return float(counter.get_total_flops())


def measure_torch(name: str, model, forward, note: str) -> dict:
    model.eval()
    with torch.no_grad():
        _ = forward()  # warm up
        flops = flops_of(forward)
        t0 = time.perf_counter()
        for _ in range(5):
            _ = forward()
        ms = (time.perf_counter() - t0) / 5 * 1000
    return {
        "model": name,
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "GFLOPs": round(flops / 1e9, 4),
        "latency_ms": round(ms, 1),
        "input": note,
    }


def measure_tfidf(model_type: str = "tfidf") -> dict:
    from src.text_model import TextModel

    tm = TextModel(model_type)
    pipe = tm.pipeline
    steps = list(getattr(pipe, "named_steps", {}).values())
    clf = next((s for s in steps if hasattr(s, "coef_")), None)
    vec = next((s for s in steps if hasattr(s, "vocabulary_")), None)
    params = int(getattr(clf, "coef_", np.zeros((1, 1))).size + getattr(clf, "intercept_", np.zeros(1)).size)
    # sparse matmul + dense linear layer: 2 * nnz * classes multiply-adds
    X = vec.transform(["itchy dry red patches on my elbows and knees"])
    flops = 2 * int(X.nnz) * int(clf.coef_.shape[0])
    text = "itchy dry red patches on my elbows and knees"
    t0 = time.perf_counter()
    for _ in range(20):
        tm.predict(text)
    ms = (time.perf_counter() - t0) / 20 * 1000
    return {
        "model": "DermaVC-Text A (TF-IDF + LR)",
        "params_M": round(params / 1e6, 4),
        "GFLOPs": round(flops / 1e9, 6),
        "latency_ms": round(ms, 2),
        "input": "one symptom sentence (sparse features)",
    }


def measure_rnn() -> dict | None:
    from src.text_model import MODEL_R_NGRAM_PATH, MODEL_R_CHAR_PATH, MODEL_R_WORD_PATH, TextModel

    path = next(
        (p for p in (MODEL_R_NGRAM_PATH, MODEL_R_CHAR_PATH, MODEL_R_WORD_PATH) if p.exists()),
        None,
    )
    if path is None:
        return None
    tm = TextModel("rnn")
    text = "itchy dry red patches on my elbows"
    if tm.rnn_analyzer == "char3":
        import re

        padded = "  " + re.sub(r"\s+", " ", text.lower()).strip() + "  "
        ids = [tm.rnn_vocab.get(padded[i : i + 3], 1) for i in range(len(padded) - 2)][: tm.rnn_max_len]
        note, name = "120 padded character trigrams", "DermaVC-Text R (char 3-gram BiGRU)"
    else:
        ids = [tm.rnn_vocab.get(c, 1) for c in text][: tm.rnn_max_len]
        note, name = "40-character symptom text", "DermaVC-Text R (BiGRU)"
    ids = ids or [1]
    x = torch.tensor([ids])
    mask = torch.ones_like(x)
    row = measure_torch(name, tm.rnn, lambda: tm.rnn(x, mask), note)
    return row


def measure_transformer() -> dict | None:
    from src.text_model import TextModel

    try:
        tm = TextModel("transformer")
    except Exception:
        return None
    text = "itchy dry red patches on my elbows and knees"
    inp = tm.tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    row = measure_torch(
        "DermaVC-Text C (MiniLM)", tm.transformer, lambda: tm.transformer(**inp), "64-token symptom text"
    )
    return row


def measure_vision() -> dict | None:
    from src.skin_model import SkinModel

    try:
        sm = SkinModel()
    except Exception:
        return None
    x = torch.rand(1, 3, 224, 224)
    return measure_torch("DermaVC-Net (EfficientNet-B0)", sm.model, lambda: sm.model(x), "1 x 3 x 224 x 224 image")


def main():
    rows = []
    for fn in (measure_vision, measure_tfidf, measure_rnn, measure_transformer):
        try:
            row = fn()
            if row:
                rows.append(row)
                print(json.dumps(row), flush=True)
        except Exception as e:  # keep the CSV complete even if one model is unavailable
            print(f"skip {fn.__name__}: {str(e)[:200]}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "params_M", "GFLOPs", "latency_ms", "input"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
