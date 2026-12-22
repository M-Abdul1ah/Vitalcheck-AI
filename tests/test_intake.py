from src.intake import FIELDS, build_intake_prompt, intake_completeness, parse_intake_prompt


def test_build_intake_prompt_includes_only_answered_fields():
    prompt = build_intake_prompt(
        {"site": "elbows", "duration": "3 days", "appearance": ""},
        lang="en",
    )
    assert "site: elbows" in prompt
    assert "duration: 3 days" in prompt
    assert "appearance:" not in prompt


def test_intake_prompt_is_localized():
    prompt = build_intake_prompt({"site": "چہرہ"}, lang="ur")
    assert "جسم کا حصہ" in prompt
    assert "چہرہ" in prompt


def test_intake_completeness_counts_missing_fields():
    result = intake_completeness({"site": "elbows", "duration": "3 days"})
    assert result["answered"] == 2
    assert result["total"] == len(FIELDS)
    assert "appearance" in result["missing"]


def test_intake_prompt_round_trips_to_answers():
    answers = {"site": "elbows", "duration": "3 days"}
    parsed = parse_intake_prompt(build_intake_prompt(answers))
    assert parsed == answers
