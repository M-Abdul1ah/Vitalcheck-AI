from src import kb


def test_all_24_kb_entries_have_sources():
    entries = kb.load_kb_entries()
    assert len(entries) == 24
    for title_key, item in entries.items():
        assert item["title"]
        assert item["text"]
        assert item["source_name"], f"Missing source_name for {title_key}"
        assert item["source_url"].startswith("https://"), f"Missing source_url for {title_key}"


def test_lookup_titles_preserves_order_and_deduplicates():
    sources = kb.lookup_titles(["Eczema (atopic dermatitis)", "Psoriasis", "Eczema (atopic dermatitis)"])
    assert [s["title"] for s in sources] == ["Eczema (atopic dermatitis)", "Psoriasis"]
    assert sources[0]["source_name"] == "NHS - Atopic eczema"


def test_build_answer_handles_empty_and_nonempty():
    assert "could not match" in kb.build_answer([], lang="en").lower()
    assert "نہیں ملا" in kb.build_answer([], lang="ur")
    sources = kb.lookup_titles(["Acne"])
    ans_en = kb.build_answer(sources, lang="en")
    ans_ur = kb.build_answer(sources, lang="ur")
    assert "**Acne**" in ans_en
    assert "**Acne**" in ans_ur
    assert "عمومی معلومات" in ans_ur
