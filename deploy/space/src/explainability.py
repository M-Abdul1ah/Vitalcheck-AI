"""
Explainability layer for DermaVC-Text.

Answers "why did the model pick this condition?" in words the user can check.
Three methods are supported:

* ``attention_rollout`` - transformer: follow attention from [CLS] through all
  layers and rank the input words by how much they contributed.
* ``linear`` - TF-IDF + logistic regression: rank words by coefficient times
  tf-idf weight for the predicted class.
* ``occlusion`` - any model: remove one word at a time and measure the drop in
  the predicted class probability.

Never used for safety decisions; it only explains a prediction already made.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable

WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _words(text: str) -> list[str]:
    return [w for w in WORD_RE.findall(text or "") if w.strip()]


def _rank(terms: dict[str, float], limit: int = 6) -> list[dict[str, Any]]:
    cleaned = {k.strip(): max(0.0, float(v)) for k, v in terms.items() if k.strip()}
    if not cleaned or max(cleaned.values()) <= 0:
        return []
    top = max(cleaned.values())
    ordered = sorted(cleaned.items(), key=lambda kv: kv[1], reverse=True)[:limit]
    return [{"term": word, "score": round(score / top, 3)} for word, score in ordered]


def attention_rollout(text: str, model: Any, tokenizer: Any, top_label: str | None = None, limit: int = 6):
    """Rank words by attention rollout from the [CLS] token (transformer only)."""
    import torch

    torch.set_num_threads(2)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, return_attention_mask=True)
    with torch.no_grad():
        out = model(**inputs, output_attentions=True)
    attns = getattr(out, "attentions", None)
    if not attns:
        raise ValueError("model did not return attention weights")
    seq = int(attns[0].shape[-1])
    rollout = torch.eye(seq)
    for layer in attns:
        a = layer[0].mean(dim=0)                       # average attention heads
        identity = torch.eye(seq) / seq
        a = 0.5 * a + 0.5 * identity                  # residual connection
        a = a / (a.sum(dim=1, keepdim=True) + 1e-12)
        rollout = rollout @ a
    importance = rollout[0].numpy()

    ids = inputs["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(ids)
    special = {
        tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token,
        "[PAD]", "[CLS]", "[SEP]", "<s>", "</s>", "<pad>",
    }
    word_scores: dict[str, float] = {}
    current = ""
    for token, weight in zip(tokens, importance):
        if token in special:
            continue
        # Both WordPiece (##) and SentencePiece (no marker after the first
        # piece) continue the previous word.
        continuation = token.startswith("##") or not token.startswith("\u2581")
        clean = token[2:] if token.startswith("##") else token
        clean = clean.replace("\u2581", " ").strip()
        if not clean:
            continue
        if continuation and current:
            current += clean
        else:
            if current:
                word_scores[current] = max(word_scores.get(current, 0.0), float(weight))
            current = clean
    if current:
        word_scores[current] = max(word_scores.get(current, 0.0), float(importance[len(tokens) - 1]))
    return {"method": "attention_rollout", "label": top_label, "terms": _rank(word_scores, limit)}


def linear_coefficients(text: str, pipeline: Any, top_label: str | None = None, limit: int = 6):
    """Rank words by logistic-regression weight for the predicted class."""
    steps = getattr(pipeline, "named_steps", {}) or {}
    clf = None
    vec = None
    for step in steps.values():
        if hasattr(step, "coef_") and clf is None:
            clf = step
        if hasattr(step, "get_feature_names_out") and hasattr(step, "transform") and vec is None:
            vec = step
    if clf is None or vec is None:
        raise ValueError("not a vectorizer + linear classifier pipeline")
    classes = list(getattr(clf, "classes_", []))
    if top_label in classes:
        row = clf.coef_[classes.index(top_label)]
    else:
        row = clf.coef_[0]
    names = list(vec.get_feature_names_out())
    index = {name: i for i, name in enumerate(names)}
    X = vec.transform([text]).tocoo()
    weights: dict[str, float] = {}
    for word in _words(text):
        low = word.lower()
        for col, value in zip(X.col, X.data):
            name = names[col]
            if (
                low == name
                or (low in name and len(name) <= len(low) + 4)
                or (len(name) <= len(low) and name in low)  # char n-gram vectorizer
            ):
                weights[word] = weights.get(word, 0.0) + float(row[col] * value)
    return {"method": "linear_coefficients", "label": top_label, "terms": _rank(weights, limit)}


def occlusion(text: str, score_fn: Callable[[str], float], top_label: str | None = None, limit: int = 6):
    """Rank words by the drop in predicted-class probability when the word is removed."""
    words = _words(text)
    if not words:
        return {"method": "occlusion", "label": top_label, "terms": []}
    try:
        base = float(score_fn(text))
    except Exception:
        return {"method": "occlusion", "label": top_label, "terms": []}
    drops: dict[str, float] = {}
    for word in dict.fromkeys(words):
        variant = re.sub(r"\b" + re.escape(word) + r"\b", " ", text, count=1)
        try:
            drops[word] = max(0.0, base - float(score_fn(variant)))
        except Exception:
            continue
    return {"method": "occlusion", "label": top_label, "terms": _rank(drops, limit)}


def explain(
    text: str,
    *,
    model_type: str = "",
    model: Any = None,
    tokenizer: Any = None,
    pipeline: Any = None,
    score_fn: Callable[[str], float] | None = None,
    top_label: str | None = None,
    limit: int = 6,
) -> dict[str, Any]:
    """Try the cheapest faithful method first; always return a safe empty result on failure."""
    empty = {"method": "none", "label": top_label, "terms": []}
    try:
        if model_type == "transformer" and model is not None and tokenizer is not None:
            return attention_rollout(text, model, tokenizer, top_label, limit)
        if model_type == "tfidf" and pipeline is not None:
            return linear_coefficients(text, pipeline, top_label, limit)
        if score_fn is not None:
            return occlusion(text, score_fn, top_label, limit)
    except Exception:
        return empty
    return empty


def summary(explanation: dict[str, Any], lang: str = "en") -> str:
    """One-line, human-readable list of the contributing words."""
    terms = explanation.get("terms") or []
    if not terms:
        return ""
    words = ", ".join(item["term"] for item in terms[:4])
    if lang == "ur":
        return f"اہم الفاظ: {words}"
    return f"Key words behind this answer: {words}"
