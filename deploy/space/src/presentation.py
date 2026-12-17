"""Pure helpers for answer-card presentation.

These functions contain no Streamlit imports so they can be tested directly.
The UI uses them to build the explanation summary, evidence badge, model badge
and the four-step pipeline strip under each answer.
"""

from __future__ import annotations

from typing import Any


def explanation_terms(explanation: dict[str, Any] | None, limit: int = 3) -> list[tuple[str, float]]:
    """Return the highest-scoring explanation terms as (term, score) pairs."""
    terms = (explanation or {}).get("terms") or []
    ranked = sorted(terms, key=lambda item: float(item.get("score", 0.0)), reverse=True)
    return [(str(item.get("term", "")), float(item.get("score", 0.0))) for item in ranked[:limit]]


def evidence_strength(msg: dict[str, Any]) -> str:
    """Classify the displayed evidence as strong, moderate or weak."""
    terms = explanation_terms(msg.get("explanation"), limit=99)
    sources = msg.get("sources") or []
    text_pred = msg.get("text_pred") or {}
    try:
        confidence = float(text_pred.get("probability", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    if len(terms) >= 2 and len(sources) >= 1 and (confidence >= 0.5 or not text_pred):
        return "strong"
    if terms or sources:
        return "moderate"
    return "weak"


def model_badge(msg: dict[str, Any]) -> str:
    """Name the model that produced the visible answer or explanation."""
    method = str((msg.get("explanation") or {}).get("method") or "").lower()
    if "linear" in method:
        return "DermaVC-Text A (TF-IDF)"
    if "attention" in method:
        return "DermaVC-Text C (Transformer)"
    if "occlusion" in method:
        return "DermaVC-Text R (BiGRU)"
    if msg.get("vision"):
        return "DermaVC-Net (EfficientNet-B0)"
    if msg.get("text_pred"):
        return "DermaVC-Text"
    return "Rules + knowledge base"


def model_compare(msg: dict[str, Any]) -> list[dict[str, str]]:
    """Return the three evaluated text models and why Model A stays in production."""
    return [
        {
            "key": "A",
            "name": "DermaVC-Text A (TF-IDF)",
            "metric": "0.9946 locked test",
            "params": "0.264M",
            "status": "production",
            "reason": (
                "Model A stays in production: it scored 0.9946 on the locked human test set, "
                "beating C (0.9402) and R (0.6413), and it is a 0.264M-parameter CPU model."
            ),
        },
        {
            "key": "C",
            "name": "DermaVC-Text C v2 (Transformer)",
            "metric": "0.9402 locked test",
            "params": "117.7M",
            "status": "evaluated",
            "reason": "Model C v2 scored 0.9402 and adds attention evidence, but it is much heavier at 117.7M parameters.",
        },
        {
            "key": "R",
            "name": "DermaVC-Text R (char3 BiGRU)",
            "metric": "0.6413 locked test",
            "params": "0.469M",
            "status": "evaluated",
            "reason": "Model R scored 0.6413 on the paraphrased locked test; its high validation score came from memorised templates.",
        },
    ]


def urgency_level(msg: dict[str, Any]) -> str:
    """Return a display-only urgency label: emergency, doctor_soon, self_care or info."""
    content = str(msg.get("content") or "")
    if msg.get("kind") == "alert" or "Rescue 1122" in content or "crisis line" in content.lower():
        return "emergency"
    vision = msg.get("vision") or {}
    if vision.get("melanoma_flag"):
        return "doctor_soon"
    text_pred = msg.get("text_pred") or {}
    if text_pred:
        try:
            confidence = float(text_pred.get("probability", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        if confidence < 0.5:
            return "doctor_soon"
    if msg.get("kind") == "info" or not (msg.get("sources") or []):
        return "info"
    return "self_care"


def workflow_steps(msg: dict[str, Any]) -> list[dict[str, str]]:
    """Summarize the existing pipeline result as four display steps."""
    vision = msg.get("vision") or {}
    sources = msg.get("sources") or []
    gate = "FLAG" if vision.get("melanoma_flag") else "PASS"
    model = "USED" if (msg.get("text_pred") or msg.get("explanation") or vision) else "SKIP"
    found = str(len(sources)) if sources else "NONE"
    output = "READY" if msg.get("content") else "EMPTY"
    return [
        {"key": "gate", "status": gate},
        {"key": "model", "status": model},
        {"key": "sources", "status": found},
        {"key": "output", "status": output},
    ]
