import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.presentation import evidence_strength, explanation_terms, model_badge, model_compare, urgency_level, workflow_steps


def test_explanation_terms_returns_top_three_ranked():
    explanation = {
        "method": "linear_coefficients",
        "terms": [
            {"term": "itchy", "score": 0.56},
            {"term": "dry", "score": 0.54},
            {"term": "elbows", "score": 0.44},
            {"term": "red", "score": 0.35},
        ],
    }
    assert explanation_terms(explanation) == [
        ("itchy", 0.56),
        ("dry", 0.54),
        ("elbows", 0.44),
    ]


def test_evidence_strength_uses_terms_sources_and_confidence():
    strong = {
        "text_pred": {"probability": 0.8},
        "explanation": {"terms": [{"term": "a", "score": 1.0}, {"term": "b", "score": 0.5}]},
        "sources": [{"title": "x"}, {"title": "y"}],
    }
    moderate = {
        "text_pred": {"probability": 0.4},
        "explanation": {"terms": [{"term": "a", "score": 1.0}]},
        "sources": [{"title": "x"}],
    }
    weak = {"text_pred": {"probability": 0.2}, "explanation": {}, "sources": []}
    assert evidence_strength(strong) == "strong"
    assert evidence_strength(moderate) == "moderate"
    assert evidence_strength(weak) == "weak"


def test_model_badge_maps_explanation_methods():
    assert model_badge({"explanation": {"method": "linear_coefficients"}}) == "DermaVC-Text A (TF-IDF)"
    assert model_badge({"explanation": {"method": "attention_rollout"}}) == "DermaVC-Text C (Transformer)"
    assert model_badge({"explanation": {"method": "occlusion"}}) == "DermaVC-Text R (BiGRU)"
    assert model_badge({"vision": {"confident": True}}) == "DermaVC-Net (EfficientNet-B0)"


def test_workflow_steps_reports_four_pipeline_stages():
    msg = {
        "content": "answer",
        "sources": [{"title": "x"}],
        "text_pred": {"probability": 0.8},
        "vision": {},
    }
    steps = workflow_steps(msg)
    assert len(steps) == 4
    assert [step["key"] for step in steps] == ["gate", "model", "sources", "output"]
    assert steps[0]["status"] == "PASS"
    assert steps[1]["status"] == "USED"
    assert steps[2]["status"] == "1"
    assert steps[3]["status"] == "READY"


def test_urgency_level_marks_emergency_alert():
    msg = {"kind": "alert", "content": "Call Rescue 1122 now."}
    assert urgency_level(msg) == "emergency"


def test_urgency_level_marks_melanoma_or_low_confidence_as_doctor_soon():
    assert urgency_level({"vision": {"melanoma_flag": True}}) == "doctor_soon"
    assert urgency_level({"text_pred": {"probability": 0.3}}) == "doctor_soon"


def test_urgency_level_marks_grounded_answer_as_self_care():
    msg = {
        "content": "General information only.",
        "text_pred": {"probability": 0.8},
        "sources": [{"title": "Eczema"}],
    }
    assert urgency_level(msg) == "self_care"


def test_urgency_level_marks_non_clinical_turn_as_info():
    assert urgency_level({"kind": "info", "content": "I can only help with skin questions."}) == "info"


def test_model_compare_lists_three_text_models():
    rows = model_compare({})
    assert [row["key"] for row in rows] == ["A", "C", "R"]
    assert rows[0]["status"] == "production"
    assert "0.9946" in rows[0]["metric"]


def test_model_compare_explains_production_choice():
    rows = model_compare({})
    assert "0.9946" in rows[0]["reason"]
    assert "0.9402" in rows[1]["reason"]
