"""Structured symptom intake fields shared by the chat UI and the pipeline.

This module is deliberately free of Streamlit imports so the same fields can be
used by tests, the deployed Space, and any future non-web client.
"""

from __future__ import annotations

from typing import Any, Mapping

FIELDS: list[dict[str, Any]] = [
    {
        "key": "site",
        "en": "Body area",
        "ur": "جسم کا حصہ",
        "options_en": ["face", "scalp", "arm / hand", "leg / foot", "trunk", "other"],
        "options_ur": ["چہرہ", "سر کی جلد", "ہاتھ", "ٹانگ", "دھڑ", "دیگر"],
    },
    {
        "key": "duration",
        "en": "Duration",
        "ur": "مدت",
        "options_en": ["today", "1-3 days", "4-7 days", "1-4 weeks", "longer"],
        "options_ur": ["آج", "1-3 دن", "4-7 دن", "1-4 ہفتے", "زیادہ عرصہ"],
    },
    {
        "key": "appearance",
        "en": "Appearance",
        "ur": "ظاہری شکل",
        "options_en": ["red", "dark / brown", "white / pale", "bumps", "blisters", "scaly / dry", "sore / ulcer"],
        "options_ur": ["سرخ", "گہرا / بھورا", "سفید / پیلا", "دانے", "چھالے", "خشک / چھلکی", "زخم"],
    },
    {
        "key": "sensation",
        "en": "Feeling",
        "ur": "احساس",
        "options_en": ["itch", "pain", "burning", "tingling", "none"],
        "options_ur": ["خارش", "درد", "جلن", "جھنجھناہٹ", " کوئی احساس نہیں"],
    },
    {
        "key": "spread",
        "en": "Spread",
        "ur": "پھیلاؤ",
        "options_en": ["same", "spreading", "coming and going"],
        "options_ur": ["ویسا ہی", "پھیل رہا ہے", "آتا جاتا ہے"],
    },
    {
        "key": "fever",
        "en": "Fever / unwell",
        "ur": "بخار / ناخوشی",
        "options_en": ["no", "mild", "high"],
        "options_ur": ["نہیں", "ہلکا", "زیادہ"],
    },
]

EMPTY_VALUES = {"", "-", "n/a", "na", "none", "unknown", "not sure", "درج نہیں", "معلوم نہیں"}


def _present(value: Any) -> bool:
    if value is None:
        return False
    text = str(value).strip().lower()
    return bool(text) and text not in EMPTY_VALUES


def _label(field: dict[str, Any], lang: str) -> str:
    if lang == "ur":
        return f"{field['key']} ({field['ur']})"
    return field["key"]


def build_intake_prompt(answers: Mapping[str, Any] | None, lang: str = "en") -> str:
    """Turn structured form answers into a short, model-friendly text prefix."""
    answers = answers or {}
    parts = []
    for field in FIELDS:
        if not _present(answers.get(field["key"])):
            continue
        parts.append(f"{_label(field, lang)}: {str(answers[field['key']]).strip()}")
    if not parts:
        return ""
    header = "Structured symptom intake" if lang == "ur" else "Structured symptom intake"
    return f"{header}: " + "; ".join(parts)


def parse_intake_prompt(text: str) -> dict[str, str]:
    """Recover structured answers from a prompt produced by build_intake_prompt."""
    prefix = "Structured symptom intake:"
    if not text or not text.startswith(prefix):
        return {}
    answers: dict[str, str] = {}
    for part in text[len(prefix):].strip().split("; "):
        if ": " not in part:
            continue
        raw_key, value = part.split(": ", 1)
        key = raw_key.split(" (", 1)[0].strip()
        if key:
            answers[key] = value.strip()
    return answers


def intake_completeness(answers: Mapping[str, Any] | None, lang: str = "en") -> dict[str, Any]:
    """Return how many intake fields are filled and which ones are still missing."""
    answers = answers or {}
    answered = [f["key"] for f in FIELDS if _present(answers.get(f["key"]))]
    missing = [f["key"] for f in FIELDS if not _present(answers.get(f["key"]))]
    total = len(FIELDS)
    return {
        "answered": len(answered),
        "total": total,
        "missing": missing,
        "percent": round((len(answered) / total) * 100) if total else 0,
    }
