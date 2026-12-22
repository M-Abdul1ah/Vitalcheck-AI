"""Update the Better Version deck with the generated figures and IEEE captions.

Run after `scripts/generate_paper_figures.py`.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.report_figures import FIGURE_CAPTIONS  # noqa: E402

DECK = ROOT / "presentation" / "VitalCheck_AI_Presentation.pptx"
FIGURES = ROOT / "docs" / "figures"


def _read_all(path: Path) -> dict[str, bytes]:
    with ZipFile(path) as zf:
        return {name: zf.read(name) for name in zf.namelist()}


def _write_all(path: Path, parts: dict[str, bytes]) -> None:
    tmp = path.with_suffix(".pptx.tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as zf:
        for name, data in parts.items():
            zf.writestr(name, data)
    tmp.replace(path)


def _text(parts: dict[str, bytes], name: str) -> str:
    return parts[name].decode("utf-8")


def _set_text(parts: dict[str, bytes], name: str, text: str) -> None:
    parts[name] = text.encode("utf-8")


def main() -> None:
    parts = _read_all(DECK)

    # Fig. 1: swap in the editable six-layer architecture render.
    parts["ppt/media/image1.png"] = (FIGURES / "architecture.png").read_bytes()

    slide2 = _text(parts, "ppt/slides/slide2.xml")
    slide2 = slide2.replace(
        "Fig. 1 - full system architecture; v2 extends DermaVC-Net in place and the validated baseline stays active.",
        FIGURE_CAPTIONS["fig1"],
    )
    _set_text(parts, "ppt/slides/slide2.xml", slide2)

    # Fig. 2: normalize the two existing captions to IEEE form.
    slide3 = _text(parts, "ppt/slides/slide3.xml")
    slide3 = slide3.replace(
        "Fig. 2 - dual inputs, guarded retrieval, explainability and answer card",
        "Fig. 2. Dual inputs, guarded retrieval, explainability and the answer card.",
    )
    slide3 = slide3.replace(
        "Fig. 2 - model and data flow; v2 extends the existing vision model in place, and the validated baseline stays active.",
        "The validated baseline stays active; vision v2 was evaluated but not deployed.",
    )
    _set_text(parts, "ppt/slides/slide3.xml", slide3)

    # Current test count on the conclusion slide.
    slide4 = _text(parts, "ppt/slides/slide4.xml").replace(">498<", ">526<").replace(">505<", ">526<").replace(">525<", ">526<")
    _set_text(parts, "ppt/slides/slide4.xml", slide4)

    # Table I snapshot: six highest-support classes from the generated CSV.
    with (FIGURES / "per_class_metrics.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    top = sorted(rows, key=lambda r: int(r["support"]), reverse=True)[:6]
    metric_lines = [
        f"- {r['label']}: P {r['precision']} | R {r['recall']} | F1 {r['f1']} | n={r['support']}"
        for r in top
    ]

    original_bullets = [
        "- Text path: intent guard -&gt; TF-IDF / Transformer / BiGRU -&gt; ranked terms",
        "- Photo path: quality + 4-view TTA -&gt; EfficientNet-B0 -&gt; Grad-CAM",
        "- Retrieval: exact KB lookup, ChromaDB fallback (skin-signal gated)",
        "- Output filter blocks medicines, doses and definitive diagnosis",
        "- Answer card: urgency, evidence, model, compare and four-step strip",
        "- Bandit highlights one follow-up hint from helpful-click feedback",
    ]
    slide5 = slide3.replace("Model &amp; Evidence Flow", "Evaluation Evidence")
    slide5 = slide5.replace(
        "Fig. 2. Dual inputs, guarded retrieval, explainability and the answer card.",
        "Fig. 3. Confusion matrix and Table I snapshot for DermaVC-Text.",
    )
    slide5 = slide5.replace(
        "The validated baseline stays active; vision v2 was evaluated but not deployed.",
        "All 28 classes are listed in docs/figures/per_class_metrics.csv.",
    )
    slide5 = slide5.replace("What the flow shows", "Table I â€” per-class metrics (top 6 by support)")
    for old, new in zip(original_bullets, metric_lines):
        slide5 = slide5.replace(old, new)
    _set_text(parts, "ppt/slides/slide5.xml", slide5)

    rels5 = _text(parts, "ppt/slides/_rels/slide3.xml.rels").replace("image2.png", "image3.png")
    _set_text(parts, "ppt/slides/_rels/slide5.xml.rels", rels5)
    parts["ppt/media/image3.png"] = (FIGURES / "confusion_matrix.png").read_bytes()

    pres_rels = _text(parts, "ppt/_rels/presentation.xml.rels")
    if "slides/slide5.xml" not in pres_rels:
        pres_rels = pres_rels.replace(
            "</Relationships>",
            '<Relationship Id="rId11" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide5.xml"/></Relationships>',
        )
    _set_text(parts, "ppt/_rels/presentation.xml.rels", pres_rels)

    presentation = _text(parts, "ppt/presentation.xml")
    if 'id="260"' not in presentation:
        presentation = presentation.replace(
            "</p:sldIdLst>",
            '<p:sldId id="260" r:id="rId11"/></p:sldIdLst>',
        )
    _set_text(parts, "ppt/presentation.xml", presentation)

    content_types = _text(parts, "[Content_Types].xml")
    if "/ppt/slides/slide5.xml" not in content_types:
        content_types = content_types.replace(
            "</Types>",
            '<Override PartName="/ppt/slides/slide5.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/></Types>',
        )
    _set_text(parts, "[Content_Types].xml", content_types)

    _write_all(DECK, parts)
    print(f"Updated {DECK.relative_to(ROOT)} with 5 slides and figures Fig. 1-Fig. 3")


if __name__ == "__main__":
    main()

