"""
Deterministic, clinically grounded follow-up questions in English and Urdu.
Helps users clarify unclear symptoms or prepare useful details for a doctor visit
without needing an external LLM.
"""

GENERAL_QUESTIONS = {
    "en": [
        "Where on your body is the skin issue located, and has it spread to other areas?",
        "How long have you had it, and did it start suddenly or gradually?",
        "Is it itchy, painful, warm to the touch, oozing, or bleeding?",
    ],
    "ur": [
        "جلد کا یہ مسئلہ جسم کے کس حصے پر ہے، اور کیا یہ دوسری جگہوں پر پھیل رہا ہے؟",
        "یہ مسئلہ کتنے عرصے سے ہے، اور کیا یہ اچانک شروع ہوا یا آہستہ آہستہ؟",
        "کیا اس میں خارش، درد، گرماہٹ، رطوبت یا خون آتا ہے؟",
    ],
}

MOLE_QUESTIONS = {
    "en": [
        "Has the spot or mole changed recently in size, shape, or colour (the ABCDE signs)?",
        "Does it itch, hurt, crust over, or bleed easily?",
        "How long have you noticed it, and does it look different from your other moles?",
    ],
    "ur": [
        "کیا یہ تل یا دھبہ حال ہی میں سائز، شکل یا رنگ میں بدلا ہے (ABCDE علامات)؟",
        "کیا اس میں خارش، درد، کھرنڈ یا آسانی سے خون آتا ہے؟",
        "آپ نے اسے کب سے دیکھا ہے، اور کیا یہ آپ کے باقی تلوں سے مختلف لگتا ہے؟",
    ],
}

CATEGORY_QUESTIONS = {
    "infectious": {
        "labels": {"ringworm", "scabies", "impetigo", "fungal_infection", "scalp_lice", "warts", "cold_sores", "boils", "folliculitis"},
        "en": [
            "Has anyone else at home had similar itching, spots, or skin marks recently?",
            "Does the itching feel noticeably worse at night or in warm, moist skin folds?",
            "Have you noticed pus, spreading redness, or a fever?",
        ],
        "ur": [
            "کیا گھر میں کسی اور کو بھی حال ہی میں ایسی خارش یا دانے ہوئے ہیں؟",
            "کیا خارش رات کے وقت یا پسینے والی تہوں میں زیادہ محسوس ہوتی ہے؟",
            "کیا پیپ، پھیلتی ہوئی سرخی یا بخار بھی ہے؟",
        ],
    },
    "inflammatory": {
        "labels": {"eczema", "psoriasis", "contact_dermatitis", "hives", "dry_skin", "heat_rash", "sunburn", "insect_bites"},
        "en": [
            "Did this appear after touching a new soap, cream, jewellery, detergent, or heat/sun exposure?",
            "Do the patches come and go in flare-ups, or stay in the same spot?",
            "Are the affected areas cracking, oozing, or accompanied by swelling elsewhere?",
        ],
        "ur": [
            "کیا یہ کسی نئے صابن، کریم، زیور، کپڑے دھونے کے پاؤڈر، گرمی یا دھوپ کے بعد شروع ہوا؟",
            "کیا یہ نشان بار بار ابھرتے اور کم ہوتے ہیں، یا ایک ہی جگہ رہتے ہیں؟",
            "کیا متاثرہ جلد پھٹ رہی ہے، رطوبت نکل رہی ہے یا کہیں اور سوجن ہے؟",
        ],
    },
    "urgent_check": {
        "labels": {"cellulitis"},
        "en": [
            "Is the red, swollen area expanding over hours or feeling hot and increasingly painful?",
            "Do you have a fever, chills, or feel generally unwell?",
            "Did it start around a cut, scratch, insect bite, or cracked skin?",
        ],
        "ur": [
            "کیا سرخ اور سوجا ہوا حصہ گھنٹوں میں پھیل رہا ہے یا گرم اور زیادہ دردناک محسوس ہو رہا ہے؟",
            "کیا آپ کو بخار، سردی لگنا یا عمومی کمزوری محسوس ہو رہی ہے؟",
            "کیا یہ کسی کٹ، خراش، کیڑے کے کاٹنے یا پھٹی جلد کے پاس سے شروع ہوا؟",
        ],
    },
    "pigment_acne": {
        "labels": {"acne", "melasma", "vitiligo", "keratosis_pilaris", "dandruff"},
        "en": [
            "Are there deep painful lumps, scarring, or rapidly spreading patches?",
            "How long have these changes been present, and do they worsen with sun exposure or stress?",
            "Is there any pain, hair loss, or skin irritation in the area?",
        ],
        "ur": [
            "کیا جلد کے اندر گہرے دردناک دانے، نشانات یا تیزی سے پھیلتے دھبے ہیں؟",
            "یہ تبدیلیاں کتنے عرصے سے ہیں، اور کیا دھوپ یا تناؤ سے بڑھتی ہیں؟",
            "کیا اس جگہ درد، بال گرنا یا جلد میں جلن محسوس ہوتی ہے؟",
        ],
    },
}


def suggest_followups(
    top_label: str | None = None,
    confident: bool = True,
    mole_advice: bool = False,
    lang: str = "en",
    limit: int = 3,
) -> list[str]:
    """Return up to `limit` short clarifying questions in the requested language."""
    lang = "ur" if lang == "ur" else "en"
    if mole_advice or top_label == "melanoma_warning_signs":
        return list(MOLE_QUESTIONS[lang][:limit])
    if not confident or not top_label:
        return list(GENERAL_QUESTIONS[lang][:limit])
    for group in CATEGORY_QUESTIONS.values():
        if top_label in group["labels"]:
            return list(group[lang][:limit])
    return list(GENERAL_QUESTIONS[lang][:limit])
