"""Identify missing clinical details without inventing a diagnosis.

The questions produced here are used as a small "gap panel" beside the answer.
They are prompts for the user, not clinical instructions or triage decisions.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

QUESTIONS: dict[str, dict[str, str]] = {
    "site": {
        "en": "Where on your body is the problem?",
        "ur": "مسئلہ جسم کے کس حصے میں ہے؟",
    },
    "duration": {
        "en": "How long have you had it?",
        "ur": "یہ کتنے عرصے سے ہے؟",
    },
    "appearance": {
        "en": "What does it look like: red, dark, pale, bumps, blisters, or scales?",
        "ur": "یہ کیسا لگتا ہے: سرخ، گہرا، پیلا، دانے، چھالے یا خشک تہہ؟",
    },
    "sensation": {
        "en": "Does it itch, hurt, burn, or have no feeling?",
        "ur": "کیا خارش، درد، جلن ہے یا کوئی احساس نہیں؟",
    },
    "spread": {
        "en": "Is it staying the same, spreading, or coming and going?",
        "ur": "کیا یہ ویسا ہی ہے، پھیل رہا ہے، یا آتا جاتا ہے؟",
    },
    "fever": {
        "en": "Do you have a fever or feel unwell?",
        "ur": "کیا بخار ہے یا خود کو ناخوش محسوس کرتے ہیں؟",
    },
}

# Detect a detail already present in free text so we do not ask for it twice.
DETECTORS: dict[str, re.Pattern[str]] = {
    "site": re.compile(
        r"\b(face|scalp|arm|arms|hand|hands|leg|legs|foot|feet|elbow|elbows|knee|knees|"
        r"back|chest|neck|stomach|lip|lips|eye|eyes|skin|body|groin)\b|"
        r"چہرہ|سر|ہاتھ|ٹانگ|کہنی|گھٹنے|پیٹ|سینے|گردن|جلد|جسم",
        re.I,
    ),
    "duration": re.compile(
        r"\b\d+\s*(?:-|–)?\s*(?:day|days|week|weeks|month|months|year|years|hour|hours)\b|"
        r"\b(?:today|yesterday|since|for)\b|"
        r"\d+\s*(?:دن|ہفتے|مہینے|سال)|آج|کل سے",
        re.I,
    ),
    "appearance": re.compile(
        r"\b(red|dark|brown|black|white|pale|bump|bumps|blister|blisters|scale|scaly|"
        r"dry|rash|patch|patches|spot|spots|sore|ulcer|peel|peeling|pus|swollen)\b|"
        r"سرخ|گہرا|بھورا|سیاہ|سفید|پیلا|دانہ|دانے|چھالا|چھالے|خشک|دھبہ|دھبے|زخم|سوجن",
        re.I,
    ),
    "sensation": re.compile(
        r"\b(itch|itchy|itchiness|pain|painful|burn|burning|tingle|tingling|numb|no feeling|sore)\b|"
        r"خارش|درد|جلن|جھنجھنا|بے حس",
        re.I,
    ),
    "spread": re.compile(
        r"\b(spread|spreading|grew|growing|comes and goes|coming and going|same size|stable)\b|"
        r"پھیل|بڑھ|آتا جاتا|ویسا ہی",
        re.I,
    ),
    "fever": re.compile(
        r"\b(fever|temperature|unwell|sick|chills)\b|بخار|ناخوش|سردی لگ",
        re.I,
    ),
}

# Ordered so the most decision-relevant questions appear first.
ORDER = ("site", "duration", "appearance", "sensation", "spread", "fever")


def _has_answer(answers: Mapping[str, Any], key: str) -> bool:
    value = answers.get(key)
    if value is None:
        return False
    text = str(value).strip().lower()
    return bool(text) and text not in {"", "-", "none", "unknown", "not sure", "درج نہیں", "معلوم نہیں"}


def find_missing_information(
    prompt: str,
    answers: Mapping[str, Any] | None = None,
    lang: str = "en",
) -> list[dict[str, str]]:
    """Return localized questions for details missing from text or structured answers."""
    answers = answers or {}
    text = prompt or ""
    lang = "ur" if lang == "ur" else "en"
    gaps: list[dict[str, str]] = []
    for key in ORDER:
        if _has_answer(answers, key):
            continue
        if DETECTORS[key].search(text):
            continue
        gaps.append({"key": key, "question": QUESTIONS[key][lang]})
    return gaps
