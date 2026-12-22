import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "presentation" / "VitalCheck_AI_Presentation.pptx"
FIGURES = ROOT / "docs" / "figures"


def test_paper_figure_document_uses_sequential_numbering():
    text = (ROOT / "docs" / "PAPER_FIGURES.md").read_text(encoding="utf-8")
    assert "Fig. 1." in text
    assert "Fig. 2." in text
    assert "Fig. 3." in text


def test_generated_figure_assets_exist():
    for name in (
        "architecture.png",
        "architecture.drawio",
        "confusion_matrix.png",
        "confusion_matrix.csv",
        "per_class_metrics.csv",
    ):
        path = FIGURES / name
        assert path.exists(), name
        assert path.stat().st_size > 0, name


def test_deck_has_three_sequential_figures_and_current_test_count():
    with ZipFile(DECK) as zf:
        names = set(zf.namelist())
        assert "ppt/slides/slide5.xml" in names
        assert "ppt/media/image3.png" in names
        slide_texts = []
        for name in sorted(n for n in names if n.startswith("ppt/slides/slide") and n.endswith(".xml")):
            root = ET.fromstring(zf.read(name))
            slide_texts.extend(node.text or "" for node in root.iter() if node.tag.endswith("}t"))
    all_text = "\n".join(slide_texts)
    assert "Fig. 1." in all_text
    assert "Fig. 2." in all_text
    assert "Fig. 3." in all_text
    assert "498" not in slide_texts
    assert "526" in slide_texts


def test_deck_slide5_table_i_replaces_all_flow_bullets():
    with ZipFile(DECK) as zf:
        root = ET.fromstring(zf.read("ppt/slides/slide5.xml"))
    texts = [node.text or "" for node in root.iter() if node.tag.endswith("}t")]
    assert not any(
        phrase in text
        for text in texts
        for phrase in ("Text path", "Photo path", "Retrieval:", "Output filter", "Answer card", "Bandit")
    )
    metric_rows = [text for text in texts if text.startswith("- ") and "| F1 " in text]
    assert len(metric_rows) == 6
    assert all("P " in row and "R " in row and "n=" in row for row in metric_rows)
