from src.triage import triage_confidence


def test_high_confidence_when_model_and_evidence_agree():
    result = triage_confidence(
        {
            "status": "answered",
            "text_pred": {"confidence": 0.98, "is_clinical": True, "confident": True},
            "context_used": True,
            "gaps": [],
        },
        lang="en",
    )
    assert result["score"] >= 0.8
    assert result["label"] == "high"
    assert "not a medical diagnosis" in result["disclaimer"].lower()


def test_low_confidence_with_gaps_and_no_evidence():
    result = triage_confidence(
        {
            "status": "answered",
            "text_pred": {"confidence": 0.52, "is_clinical": True, "confident": False},
            "context_used": False,
            "gaps": [{"key": "site"}, {"key": "duration"}],
        },
        lang="en",
    )
    assert result["score"] < 0.65
    assert result["label"] in {"low", "moderate"}


def test_urdu_triage_disclaimer_mentions_diagnosis():
    result = triage_confidence({}, lang="ur")
    assert "طبی تشخیص" in result["disclaimer"]
