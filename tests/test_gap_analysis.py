from src.gap_analysis import find_missing_information


def test_find_missing_information_detects_only_omitted_fields():
    gaps = find_missing_information("problem on my arm for 2 days", {}, lang="en")
    keys = {gap["key"] for gap in gaps}
    assert "appearance" in keys
    assert "fever" in keys
    assert "site" not in keys
    assert "duration" not in keys


def test_structured_answers_suppress_matching_gap_questions():
    gaps = find_missing_information(
        "itchy rash",
        {"appearance": "red", "fever": "no"},
        lang="en",
    )
    keys = {gap["key"] for gap in gaps}
    assert "appearance" not in keys
    assert "fever" not in keys


def test_gap_questions_are_localized():
    gaps = find_missing_information("خارش ہے", {}, lang="ur")
    assert gaps
    assert any("جسم" in gap["question"] for gap in gaps)
