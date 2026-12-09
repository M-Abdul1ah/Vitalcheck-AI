import pytest

from src.pipeline import run_pipeline


class _FakeTextModel:
    def __init__(self, pred):
        self._pred = pred

    def predict(self, text):
        return self._pred


class _FakeVisionModel:
    def __init__(self, result):
        self._result = result

    def predict(self, photo):
        return self._result


def test_pipeline_emergency_stops_early():
    res = run_pipeline("I have chest pain and cannot breathe")
    assert res["status"] == "emergency"
    assert res["message"]["kind"] == "alert"
    assert "1122" in res["message"]["content"]
    assert res["trace"]["tone"] == "danger"


def test_pipeline_small_talk_and_vague():
    g = run_pipeline("Assalam o alaikum")
    assert g["status"] == "small_talk_greeting"
    assert g["message"]["sources"] == []

    v = run_pipeline("I need help")
    assert v["status"] == "too_vague"
    assert v["message"]["kind"] == "info"
    assert len(v["message"]["followups"]) >= 1


def test_pipeline_off_topic_routed_without_kb_hallucination():
    tm = _FakeTextModel({
        "top": [{"label": "off_topic", "name": "Off-Topic Query", "name_ur": "غیر متعلقہ سوال", "probability": 0.92, "kb_title": None}],
        "top_label": "off_topic",
        "top_name": "Off-Topic Query",
        "probability": 0.92,
        "confident": True,
        "is_clinical": False,
        "kb_title": None,
    })
    res = run_pipeline("Write a python script to sort a list", text_model_obj=tm)
    assert res["status"] == "off_topic"
    assert res["message"]["sources"] == []
    assert "skin" in res["message"]["content"].lower()


def test_pipeline_math_query_is_off_topic_even_if_classifier_guesses_a_disease():
    tm = _FakeTextModel({
        "top": [{"label": "cellulitis", "name": "Cellulitis", "name_ur": "سیلولائٹس", "probability": 0.0624, "kb_title": "Cellulitis (skin infection)"}],
        "top_label": "cellulitis",
        "top_name": "Cellulitis",
        "probability": 0.0624,
        "confident": False,
        "is_clinical": True,
        "kb_title": "Cellulitis (skin infection)",
    })
    res = run_pipeline(
        "multiply 100 by 100",
        text_model_obj=tm,
        retrieve_scored_fn=lambda q: [("Cellulitis (skin infection): ...", 0.95)],
    )
    assert res["status"] == "off_topic"
    assert res["message"]["sources"] == []
    assert "skin" in res["message"]["content"].lower()


def test_pipeline_non_skin_body_complaint_is_off_topic():
    tm = _FakeTextModel({
        "top": [{"label": "boils", "name": "Boils", "name_ur": "پھوڑے", "probability": 0.0518, "kb_title": "Boils"}],
        "top_label": "boils",
        "top_name": "Boils",
        "probability": 0.0518,
        "confident": False,
        "is_clinical": True,
        "kb_title": "Boils",
    })
    for query in ("my knee hurts when i run", "i have a headache"):
        res = run_pipeline(query, text_model_obj=tm)
        assert res["status"] == "off_topic", query
        assert res["message"]["sources"] == [], query


def test_pipeline_low_confidence_clinical_label_with_skin_signal_still_answers():
    tm = _FakeTextModel({
        "top": [{"label": "dandruff", "name": "Dandruff", "name_ur": "خشکی", "probability": 0.115, "kb_title": "Dandruff (seborrheic dermatitis of the scalp)"}],
        "top_label": "dandruff",
        "top_name": "Dandruff",
        "probability": 0.115,
        "confident": False,
        "is_clinical": True,
        "kb_title": "Dandruff (seborrheic dermatitis of the scalp)",
    })
    res = run_pipeline("I have dandruff", text_model_obj=tm)
    assert res["status"] == "answered"
    assert res["message"]["sources"]
    assert res["message"]["sources"][0]["title"] == "Dandruff (seborrheic dermatitis of the scalp)"


def test_pipeline_unknown_text_cannot_answer_from_a_weak_clinical_guess():
    tm = _FakeTextModel({
        "top": [{"label": "boils", "name": "Boils", "name_ur": "پھوڑے", "probability": 0.04, "kb_title": "Boils"}],
        "top_label": "boils",
        "top_name": "Boils",
        "probability": 0.04,
        "confident": False,
        "is_clinical": True,
        "kb_title": "Boils",
    })
    res = run_pipeline(
        "flurb the wibble",
        text_model_obj=tm,
        retrieve_scored_fn=lambda q: [("Boils: ...", 0.95)],
    )
    assert res["status"] != "answered"
    assert res["message"]["sources"] == []



def test_pipeline_clinical_text_model_with_sources_and_followups():
    tm = _FakeTextModel({
        "top": [
            {"label": "eczema", "name": "Eczema (Atopic Dermatitis)", "name_ur": "ایگزیما", "probability": 0.88, "kb_title": "Eczema (atopic dermatitis)"},
            {"label": "psoriasis", "name": "Psoriasis", "name_ur": "سورائسس", "probability": 0.08, "kb_title": "Psoriasis"},
        ],
        "top_label": "eczema",
        "top_name": "Eczema (Atopic Dermatitis)",
        "probability": 0.88,
        "confident": True,
        "is_clinical": True,
        "kb_title": "Eczema (atopic dermatitis)",
    })
    res = run_pipeline("Itchy red patches on my elbows", text_model_obj=tm)
    assert res["status"] == "answered"
    msg = res["message"]
    assert msg["sources"][0]["title"] == "Eczema (atopic dermatitis)"
    assert msg["sources"][0]["source_url"].startswith("https://")
    assert len(msg["followups"]) >= 1
    assert res["report"]["action"] in ("passed", "disclaimer_added")


def test_pipeline_vision_melanoma_warning_and_abcde_kb():
    vm = _FakeVisionModel({
        "top": [{"code": "mel", "label_en": "Melanoma", "label_ur": "میلانوما", "probability": 0.62}],
        "confident": True,
        "min_confidence": 0.5,
        "mel_probability": 0.62,
        "melanoma_flag": True,
        "mole_advice": True,
        "model": "DermaVC-Net v1.0",
    })
    res = run_pipeline(
        "A dark mole on my back",
        photo=b"fake-jpeg",
        vision_model_obj=vm,
        retrieve_scored_fn=lambda q: [("Melanoma warning signs (ABCDE): ...", 0.8)],
    )
    assert res["status"] == "answered"
    assert "melanoma" in res["message"]["content"].lower()
    assert any("Melanoma" in s["title"] for s in res["message"]["sources"])
    assert any("ABCDE" in q for q in res["message"]["followups"])


def test_pipeline_photo_only_uses_vision_label_for_search():
    seen = {}

    def retrieve(query):
        seen["query"] = query
        return [("Melanoma warning signs (ABCDE): ...", 0.82)]

    vm = _FakeVisionModel({
        "top": [{"code": "mel", "label_en": "Melanoma", "label_ur": "میلانوما", "probability": 0.62}],
        "confident": True,
        "min_confidence": 0.5,
        "mel_probability": 0.62,
        "melanoma_flag": True,
        "mole_advice": True,
        "model": "DermaVC-Net v1.0",
    })
    res = run_pipeline("", photo=b"fake-jpeg", vision_model_obj=vm, retrieve_scored_fn=retrieve)
    assert seen["query"] == "Melanoma"
    assert res["status"] == "answered"
    assert res["message"]["vision"]["model"] == "DermaVC-Net v1.0"
    assert "melanoma" in res["message"]["content"].lower()


def test_pipeline_photo_without_text_asks_for_details_instead_of_generic_no_match():
    res = run_pipeline("", photo=b"fake-jpeg", retrieve_scored_fn=lambda q: [])
    assert res["status"] == "no_match"
    assert res["message"]["photo_note"] is True
    content = res["message"]["content"].lower()
    assert "photo" in content
    assert "could not match that to a skin problem" not in content


def test_pipeline_followup_uses_earlier_user_message():
    seen = {}

    def retrieve(query):
        seen["query"] = query
        return [("Dandruff: ...", 0.81)]

    res = run_pipeline(
        "and in winter?",
        history=["I have dandruff"],
        retrieve_scored_fn=retrieve,
    )
    assert "dandruff" in seen["query"].lower()
    assert res["status"] == "answered"
    assert res["message"]["sources"][0]["title"] == "Dandruff"


def test_pipeline_reports_combined_context_with_answer():
    res = run_pipeline(
        "and in winter?",
        history=["I have dandruff"],
        retrieve_scored_fn=lambda q: [("Dandruff: ...", 0.81)],
    )
    assert res["message"]["context_used"] == "I have dandruff and in winter?"


def test_pipeline_followup_ignores_offtopic_and_smalltalk_history():
    seen = {}

    def retrieve(query):
        seen["query"] = query
        return [("Dandruff: ...", 0.81)]

    res = run_pipeline(
        "and in winter?",
        history=[
            "multiply 100 by 100",
            "what is the capital of france",
            "my knee hurts when i run",
            "hello",
            "I have dandruff",
        ],
        retrieve_scored_fn=retrieve,
    )
    assert seen["query"] == "I have dandruff and in winter?"
    assert res["message"]["context_used"] == "I have dandruff and in winter?"


def test_pipeline_followup_ignores_emergency_history():
    seen = {}

    def retrieve(query):
        seen["query"] = query
        return [("Dandruff: ...", 0.81)]

    res = run_pipeline(
        "and in winter?",
        history=["I have chest pain and cannot breathe", "I have dandruff"],
        retrieve_scored_fn=retrieve,
    )
    assert seen["query"] == "I have dandruff and in winter?"
    assert res["message"]["context_used"] == "I have dandruff and in winter?"


def test_pipeline_followup_uses_only_the_most_recent_complaint():
    seen = {}

    def retrieve(query):
        seen["query"] = query
        return [("Dandruff: ...", 0.81)]

    res = run_pipeline(
        "and in winter?",
        history=["itchy red patches on my elbows", "I have dandruff"],
        retrieve_scored_fn=retrieve,
    )
    assert seen["query"] == "I have dandruff and in winter?"
    assert res["message"]["context_used"] == "I have dandruff and in winter?"


def test_pipeline_roman_urdu_sentence_with_aur_is_not_treated_as_followup():
    seen = {}

    def retrieve(query):
        seen["query"] = query
        return [("Dandruff: ...", 0.81)]

    res = run_pipeline(
        "mere sar mein khushki aur khujli hai",
        history=["I have chest pain and cannot breathe", "itchy red patches on my elbows"],
        retrieve_scored_fn=retrieve,
    )
    assert seen["query"] == "mere sar mein khushki aur khujli hai"
    assert "context_used" not in res["message"]


def test_pipeline_omits_context_key_when_no_earlier_message_was_used():
    res = run_pipeline(
        "Itchy red patches on my elbows",
        history=["I have dandruff"],
        retrieve_scored_fn=lambda q: [("Eczema (atopic dermatitis): ...", 0.8)],
    )
    assert "context_used" not in res["message"]


def test_pipeline_complete_description_does_not_pull_earlier_context():
    seen = {}

    def retrieve(query):
        seen["query"] = query
        return [("Eczema (atopic dermatitis): ...", 0.8)]

    run_pipeline(
        "Itchy red patches on my elbows",
        history=["I have dandruff"],
        retrieve_scored_fn=retrieve,
    )
    assert "dandruff" not in seen["query"].lower()


def test_pipeline_vague_followup_with_history_is_answered_not_asked_for_details():
    def retrieve(query):
        return [("Eczema (atopic dermatitis): ...", 0.9)] if "rash" in query.lower() else []

    res = run_pipeline(
        "what about it",
        history=["Itchy red rash on my arm"],
        retrieve_scored_fn=retrieve,
    )
    assert res["status"] == "answered"
    assert res["message"]["sources"]


def test_pipeline_history_cannot_trigger_an_emergency():
    res = run_pipeline("and now?", history=["I have chest pain and cannot breathe"])
    assert res["status"] != "emergency"


def test_pipeline_empty_prompt_without_photo_is_rejected():
    with pytest.raises(ValueError):
        run_pipeline("")


def test_pipeline_vector_fallback_cutoff():
    res = run_pipeline(
        "Something unusual on my skin",
        retrieve_scored_fn=lambda q: [("Eczema (atopic dermatitis): ...", 0.12)],
        min_match_score=0.30,
    )
    assert res["status"] == "no_match"
    assert res["message"]["sources"] == []
    assert len(res["message"]["followups"]) >= 1
