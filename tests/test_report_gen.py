from src.report_gen import build_report

SAMPLE = [
    {"role": "user", "content": "Itchy red scaly patches on my elbows"},
    {"role": "assistant", "kind": "answer",
     "content": "- Possible causes: eczema or psoriasis\n- Self-care tip: keep skin moisturized\n- When to see a doctor: if it spreads",
     "sources": [{"title": "Eczema (atopic dermatitis)", "text": "..."}]},
    {"role": "user", "content": "میرے سینے میں درد ہے"},
    {"role": "assistant", "kind": "alert", "content": "⚠️ یہ طبی ایمرجنسی ہو سکتی ہے۔ Rescue 1122 پر کال کریں۔"},
]


def _photo():
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (800, 600), (200, 90, 80)).save(buf, "JPEG")
    return buf.getvalue()


def test_report_is_a_pdf_in_both_languages():
    for lang in ("en", "ur"):
        pdf = build_report(SAMPLE, lang)
        assert pdf.startswith(b"%PDF") and len(pdf) > 2000


def test_photo_makes_report_bigger():
    with_photo = [dict(SAMPLE[0], photo=_photo())] + SAMPLE[1:]
    assert len(build_report(with_photo, "en")) > len(build_report(SAMPLE, "en"))


def test_broken_photo_does_not_crash():
    broken = [dict(SAMPLE[0], photo=b"not a photo")] + SAMPLE[1:]
    assert build_report(broken, "en").startswith(b"%PDF")


def test_vision_analysis_included_in_report():
    vision = {
        "top": [
            {"code": "nv", "label_en": "Common mole", "label_ur": "عام تل", "probability": 0.85},
            {"code": "bkl", "label_en": "Benign keratosis", "label_ur": "بے ضرر کیراٹوسس", "probability": 0.10},
            {"code": "mel", "label_en": "Melanoma", "label_ur": "میلانوما", "probability": 0.05},
        ],
        "confident": True,
        "min_confidence": 0.5,
        "mel_probability": 0.05,
        "melanoma_flag": False,
        "mole_advice": True,
        "model": "DermaVC-Net v1.0 (EfficientNetB0, seed 7)",
        "heatmap_png": _photo(),
    }
    with_vision = [
        dict(SAMPLE[0], photo=_photo()),
        dict(SAMPLE[1], vision=vision),
    ]
    for lang in ("en", "ur"):
        pdf = build_report(with_vision, lang)
        assert pdf.startswith(b"%PDF")
        assert len(pdf) > len(build_report(SAMPLE, lang))


def test_vision_melanoma_warning_and_unclear_report():
    mel_alert = {
        "top": [
            {"code": "nv", "label_en": "Common mole", "label_ur": "عام تل", "probability": 0.45},
            {"code": "mel", "label_en": "Melanoma", "label_ur": "میلانوما", "probability": 0.35},
            {"code": "bcc", "label_en": "Basal cell carcinoma", "label_ur": "بیسل سیل کارسنوما", "probability": 0.20},
        ],
        "confident": False,
        "min_confidence": 0.5,
        "mel_probability": 0.35,
        "melanoma_flag": True,
        "mole_advice": True,
        "model": "DermaVC-Net v1.0",
    }
    msgs = [SAMPLE[0], dict(SAMPLE[1], vision=mel_alert)]
    for lang in ("en", "ur"):
        pdf = build_report(msgs, lang)
        assert pdf.startswith(b"%PDF")


def test_text_prediction_included_in_report():
    text_pred = {
        "top": [
            {"label": "eczema", "display_en": "Eczema (Atopic Dermatitis)", "display_ur": "ایگزیما (خارش اور سوزش زدہ جلد)", "prob": 0.88, "kb_title": "Eczema (atopic dermatitis)"},
            {"label": "psoriasis", "display_en": "Psoriasis", "display_ur": "سورائیسس (چنبل)", "prob": 0.08, "kb_title": "Psoriasis"},
        ],
        "top_label": "eczema",
        "top_prob": 0.88,
        "is_clinical": True,
        "kb_title": "Eczema (atopic dermatitis)",
    }
    with_text = [
        SAMPLE[0],
        dict(SAMPLE[1], text_pred=text_pred),
    ] + SAMPLE[2:]
    for lang in ("en", "ur"):
        pdf = build_report(with_text, lang)
        assert pdf.startswith(b"%PDF")
        assert len(pdf) > len(build_report(SAMPLE, lang))


def test_text_prediction_real_schema_included_in_report():
    text_pred = {
        "top": [
            {"label": "eczema", "name": "Eczema (Atopic Dermatitis)", "name_ur": "ایگزیما (خارش اور سوزش زدہ جلد)", "probability": 0.88, "kb_title": "Eczema (atopic dermatitis)"},
            {"label": "psoriasis", "name": "Psoriasis (Scaly Plaques)", "name_ur": "سورائسس (چنبل، چاندی جیسے چھلکے)", "probability": 0.08, "kb_title": "Psoriasis"},
        ],
        "top_label": "eczema",
        "probability": 0.88,
        "is_clinical": True,
        "kb_title": "Eczema (atopic dermatitis)",
    }
    with_text = [
        SAMPLE[0],
        dict(SAMPLE[1], text_pred=text_pred),
    ] + SAMPLE[2:]
    for lang in ("en", "ur"):
        pdf = build_report(with_text, lang)
        assert pdf.startswith(b"%PDF")
        assert len(pdf) > len(build_report(SAMPLE, lang))

