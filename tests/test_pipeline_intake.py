from src.pipeline import run_pipeline


class _FakeTextModel:
    def __init__(self):
        self.pred = {
            "top": [{"label": "eczema", "name": "Eczema", "name_ur": "ایگزیما", "probability": 0.88, "kb_title": None}],
            "top_label": "eczema",
            "top_name": "Eczema",
            "probability": 0.88,
            "confident": True,
            "is_clinical": True,
            "kb_title": None,
        }

    def predict(self, text):
        return self.pred


def test_pipeline_uses_structured_answers_and_attaches_gap_triage():
    seen = {}

    def retrieve(query):
        seen["query"] = query
        return [("Eczema (atopic dermatitis): ...", 0.94)]

    result = run_pipeline(
        "itchy patches",
        answers={"site": "elbows", "duration": "3 days"},
        text_model_obj=_FakeTextModel(),
        retrieve_scored_fn=retrieve,
    )

    assert "site: elbows" in seen["query"]
    assert isinstance(result["message"].get("gaps"), list)
    triage = result["message"].get("triage")
    assert isinstance(triage, dict)
    assert 0.0 <= triage["score"] <= 1.0
    assert triage["label"] in {"high", "moderate", "low"}


def test_pipeline_does_not_triage_emergency_messages():
    result = run_pipeline("I want to kill myself", answers={"site": "arm"})
    assert result["status"] == "emergency"
    assert "triage" not in result["message"]
