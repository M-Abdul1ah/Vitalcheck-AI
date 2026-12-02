from src.followup import suggest_followups
from src.output_check import apply_output_check


def test_followups_pass_output_check_in_both_languages():
    labels = [
        None,
        "eczema",
        "ringworm",
        "cellulitis",
        "acne",
        "melanoma_warning_signs",
    ]
    for lang in ("en", "ur"):
        for lbl in labels:
            for confident in (True, False):
                qs = suggest_followups(top_label=lbl, confident=confident, lang=lang)
                assert 1 <= len(qs) <= 3
                for q in qs:
                    _, report = apply_output_check(q)
                    assert report["action"] != "blocked", f"Unsafe follow-up: {q}"


def test_mole_advice_uses_abcde_questions():
    qs = suggest_followups(top_label="eczema", confident=True, mole_advice=True, lang="en")
    assert any("ABCDE" in q for q in qs)
