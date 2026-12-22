from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "views" / "home.py").read_text(encoding="utf-8")


def test_explanation_summary_is_wired_into_answer_card():
    assert "from src.presentation import" in SRC
    assert "explanation_terms" in SRC
    assert '"why_terms"' in SRC
    assert "explanation_terms(explanation" in SRC
    assert "st.progress" in SRC


def test_evidence_badge_is_wired_into_answer_card():
    assert "evidence_strength" in SRC
    assert '"evidence"' in SRC
    assert "render_answer_strip" in SRC


def test_model_badge_is_wired_into_answer_card():
    assert "model_badge" in SRC
    assert '"model_used"' in SRC


def test_pipeline_strip_is_wired_into_answer_card():
    assert "workflow_steps" in SRC
    assert '"pipeline"' in SRC


def test_urgency_chip_is_wired_into_answer_card():
    assert "urgency_level" in SRC
    assert '"urgency"' in SRC
    assert '"level_emergency"' in SRC


def test_model_compare_is_wired_into_answer_card():
    assert "model_compare" in SRC
    assert '"model_compare_title"' in SRC
    assert '"production_why"' in SRC


def test_demo_query_buttons_include_off_topic_and_emergency_examples():
    assert "What is the capital of France?" in SRC
    assert "I have severe chest pain and cannot breathe" in SRC
    assert "فرانس کا دارالحکومت کیا ہے؟" in SRC
    assert "میرے سینے میں شدید درد ہے اور سانس نہیں آ رہی" in SRC


def test_followup_hint_bandit_is_wired_into_answer_card():
    assert "from src.bandit import" in SRC
    assert "bandit_choose" in SRC
    assert "bandit_reward" in SRC
    assert "HINT_INDEX" in SRC
    assert '"hint_title"' in SRC
    assert '"hint_helpful"' in SRC


def test_structured_intake_form_is_wired_into_chat():
    assert "from src.intake import" in SRC
    assert "build_intake_prompt" in SRC
    assert "intake_completeness" in SRC
    assert '"intake_title"' in SRC
    assert "st.selectbox" in SRC
    assert "args=(build_intake_prompt" in SRC
    assert "on_click=set_pending" in SRC


def test_gap_and_triage_panels_are_wired_into_answer_card():
    assert "render_gaps" in SRC
    assert "render_triage" in SRC
    assert '"gap_title"' in SRC
    assert '"triage_title"' in SRC
    assert "triage[\"disclaimer\"]" in SRC
