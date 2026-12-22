"""Transparent, information-only confidence score for an answered message.

The score is a communication aid, not a medical urgency rating and not a
diagnosis. It is derived only from signals already present in the pipeline
result; it never adds a new clinical rule.
"""

from __future__ import annotations

from typing import Any, Mapping

DISCLAIMER = {
    "en": "Information only — not a medical diagnosis or an urgency rating.",
    "ur": "صرف معلومات — یہ طبی تشخیص یا فورییت کی درجہ بندی نہیں۔",
}

LABELS = {
    "en": {"high": "high", "moderate": "moderate", "low": "low"},
    "ur": {"high": "زیادہ", "moderate": "درمیانہ", "low": "کم"},
}


def _prediction_confidence(msg: Mapping[str, Any]) -> float:
    pred = msg.get("text_pred") or {}
    for key in ("confidence", "probability"):
        value = pred.get(key)
        if isinstance(value, (int, float)):
            return max(0.0, min(1.0, float(value)))
    return 0.0


def triage_confidence(msg: Mapping[str, Any] | None, lang: str = "en") -> dict[str, Any]:
    """Return a bounded score, plain-language label, reasons, and disclaimer."""
    msg = msg or {}
    lang = "ur" if lang == "ur" else "en"
    score = 0.30
    reasons: list[str] = []

    conf = _prediction_confidence(msg)
    if conf >= 0.85:
        score += 0.30
        reasons.append("model_confidence_high")
    elif conf >= 0.60:
        score += 0.18
        reasons.append("model_confidence_moderate")
    else:
        score += 0.05
        reasons.append("model_confidence_limited")

    gaps = msg.get("gaps") or []
    if not gaps:
        score += 0.15
        reasons.append("intake_complete")
    elif len(gaps) <= 1:
        score -= 0.05
        reasons.append("one_detail_missing")
    else:
        score -= 0.18
        reasons.append("details_missing")

    if msg.get("sources"):
        score += 0.20
        reasons.append("knowledge_base_source")
    else:
        score -= 0.05
        reasons.append("no_knowledge_base_source")

    if msg.get("context_used"):
        score += 0.15
        reasons.append("earlier_context")

    if msg.get("vision"):
        score += 0.10
        reasons.append("photo_analysis")

    score = round(max(0.05, min(0.99, score)), 2)
    if score >= 0.75:
        label = "high"
    elif score >= 0.50:
        label = "moderate"
    else:
        label = "low"

    return {
        "score": score,
        "label": label,
        "label_text": LABELS[lang][label],
        "reasons": reasons,
        "disclaimer": DISCLAIMER[lang],
    }
