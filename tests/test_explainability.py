"""Regression tests for the explainability layer and the upgraded models."""

import pytest

from src import explainability
from src.skin_model import interpret
from src.text_model import (
    MODEL_C_V2_PATH,
    MODEL_R_CHAR_PATH,
    MODEL_R_NGRAM_PATH,
    MODEL_R_WORD_PATH,
    TextModel,
)

NO_RNN = not any(p.exists() for p in (MODEL_R_NGRAM_PATH, MODEL_R_CHAR_PATH, MODEL_R_WORD_PATH))
rnn_required = pytest.mark.skipif(NO_RNN, reason="BiGRU checkpoint is not present")
transformer_required = pytest.mark.skipif(
    not (MODEL_C_V2_PATH / "model.safetensors").exists(),
    reason="fine-tuned transformer checkpoint is not present",
)


def test_explain_returns_safe_empty_result_without_a_model():
    result = explainability.explain("itchy red patches", top_label="eczema")
    assert result == {"method": "none", "label": "eczema", "terms": []}
    assert explainability.summary(result) == ""


def test_linear_explanation_names_input_words():
    tm = TextModel("tfidf")
    result = tm.explain("itchy dry red patches on my elbows", "eczema")
    assert result["method"] == "linear_coefficients"
    assert result["terms"]
    assert all(0 <= item["score"] <= 1 for item in result["terms"])
    assert explainability.summary(result, "en").startswith("Key words")


@transformer_required
def test_transformer_attention_explanation():
    tm = TextModel("transformer")
    out = tm.predict("itchy dry red patches on my elbows")
    explanation = tm.explain("itchy dry red patches on my elbows", out["top_label"])
    assert explanation["method"] == "attention_rollout"
    assert explanation["terms"]
    assert all(0 <= item["score"] <= 1 for item in explanation["terms"])


@rnn_required
def test_rnn_checkpoint_loads_and_predicts():
    tm = TextModel("rnn")
    assert tm.model_type == "rnn"
    out = tm.predict("itchy dry red patches inside my elbows")
    assert out["top"] and out["top_label"] in tm.inv_mapping.values()
    assert 0 <= out["probability"] <= 1


@rnn_required
def test_explanation_survives_rnn_model():
    tm = TextModel("rnn")
    out = tm.predict("itchy dry red patches on my elbows")
    explanation = tm.explain("itchy dry red patches on my elbows", out["top_label"])
    assert explanation["method"] in {"occlusion", "none"}
    assert isinstance(explanation["terms"], list)


def test_vision_quality_can_force_abstention():
    logits = [4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    classes = ["nev", "mel", "bcc", "akiec", "df", "vasc", "bow"]
    policy = {
        "temperature": 1.0,
        "min_confidence": 0.5,
        "min_margin": 0.1,
        "max_entropy": 1.7,
        "melanoma_threshold": 0.25,
    }
    sharp = interpret(logits, classes, policy)
    assert sharp["confident"] is True
    blurry = interpret(logits, classes, policy, quality={"blurry": True, "bl": 12.0, "skin_fraction": 0.8})
    assert blurry["confident"] is False
    assert blurry["abstain_reason"] == "blurry"
    not_skin = interpret(logits, classes, policy, quality={"not_skin_like": True, "skin_fraction": 0.01})
    assert not_skin["abstain_reason"] == "not_skin_like"


def test_image_quality_check_flags_a_blank_picture():
    from io import BytesIO

    from PIL import Image

    from src.skin_model import assess_image

    buf = BytesIO()
    Image.new("RGB", (160, 160), (180, 180, 180)).save(buf, format="JPEG")
    q = assess_image(buf.getvalue())
    assert q["blurry"] is True
    assert set(q) >= {"blur", "blurry", "skin_fraction", "not_skin_like"}
