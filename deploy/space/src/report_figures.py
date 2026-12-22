"""Generate paper/deck figures without adding a heavyweight plotting dependency.

The drawings are intentionally simple and editable: the PNG files are for the
slide deck, while the Draw.io XML is the source for the architecture diagram.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

FIGURE_CAPTIONS = {
    "fig1": (
        "Fig. 1. Six-layer architecture of VitalCheck AI â€” Better Version. The "
        "emergency gate can stop the flow before any model runs; text and photo "
        "branches merge before grounded retrieval and the output check."
    ),
    "fig2": (
        "Fig. 2. Model and evidence flow. DermaVC-Text and DermaVC-Net feed a "
        "knowledge-base retrieval stage; explainability, urgency, and an output "
        "filter are composed into the answer card."
    ),
    "fig3": (
        "Fig. 3. Confusion matrix of DermaVC-Text on the locked human-authored "
        "test set. Class indices follow Table I in docs/figures/per_class_metrics.csv."
    ),
}

_LAYERS = [
    ("User & Input", "text, photo, structured intake"),
    ("Safety First", "emergency / self-harm gate"),
    ("Understanding", "intent, vagueness, skin signal"),
    ("Models", "DermaVC-Text + DermaVC-Net"),
    ("Evidence", "KB titles + ChromaDB fallback"),
    ("Output", "filter, urgency, PDF, feedback"),
]

_FONT = ImageFont.load_default()


def _arrow(draw: ImageDraw.ImageDraw, x1: int, y: int, x2: int, fill: str) -> None:
    draw.line((x1, y, x2 - 10, y), fill=fill, width=4)
    draw.polygon([(x2, y), (x2 - 14, y - 7), (x2 - 14, y + 7)], fill=fill)


def render_architecture_png(path: str | Path) -> Path:
    """Draw the six-layer architecture as a presentation-ready PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1600, 1050
    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    draw.text((40, 30), "VitalCheck AI â€” Better Version", fill="#0E2230", font=_FONT)
    draw.text((40, 58), "Safety-first dermatology guidance: six-layer architecture", fill="#5A6B72", font=_FONT)

    box_w, box_h, gap, start_x, y = 220, 190, 40, 40, 170
    colors = ["#E5F2F2", "#FBECED", "#F4F7F8", "#E5F2F2", "#FCF2DE", "#E5F2F2"]
    for i, ((title, subtitle), color) in enumerate(zip(_LAYERS, colors)):
        x = start_x + i * (box_w + gap)
        draw.rounded_rectangle((x, y, x + box_w, y + box_h), radius=16, fill=color, outline="#11808A", width=3)
        draw.text((x + 18, y + 30), f"{i + 1}. {title}", fill="#0E2230", font=_FONT)
        draw.text((x + 18, y + 70), subtitle, fill="#5A6B72", font=_FONT)
        if i < len(_LAYERS) - 1:
            _arrow(draw, x + box_w + 4, y + box_h // 2, x + box_w + gap - 4, "#11808A")

    sx = start_x + 1 * (box_w + gap) + box_w // 2
    draw.line((sx, y + box_h, sx, y + box_h + 90), fill="#C23B43", width=4)
    draw.rounded_rectangle(
        (sx - 150, y + box_h + 90, sx + 150, y + box_h + 180),
        radius=12,
        fill="#FBECED",
        outline="#C23B43",
        width=3,
    )
    draw.text((sx - 118, y + box_h + 115), "Emergency stop", fill="#8B1E25", font=_FONT)
    draw.text((sx - 118, y + box_h + 140), "Rescue 1122 / crisis line", fill="#8B1E25", font=_FONT)

    draw.text((40, 620), "Branch detail", fill="#0E2230", font=_FONT)
    draw.text((60, 660), "Text: intake form + typed symptoms -> intent guard -> DermaVC-Text (28 classes)", fill="#5A6B72", font=_FONT)
    draw.text((60, 695), "Photo: 5 MB / format check -> EXIF strip -> quality gate -> EfficientNet-B0 + Grad-CAM", fill="#5A6B72", font=_FONT)
    draw.text((60, 730), "Merge: text label + photo label + retrieved KB chunks -> grounded answer + follow-ups", fill="#5A6B72", font=_FONT)
    draw.text((60, 765), "Output: rule-based filter -> urgency chip -> evidence/model strip -> PDF -> feedback bandit", fill="#5A6B72", font=_FONT)

    draw.text((40, 850), "Evidence: locked 184-row human test set, 526 pytest checks, safety eval 79/79 + 30/30", fill="#5A6B72", font=_FONT)
    draw.text((40, 895), "Source: docs/figures/architecture.drawio (editable Draw.io XML)", fill="#5A6B72", font=_FONT)
    img.save(path)
    return path


def render_confusion_matrix_png(
    matrix: Sequence[Sequence[int]],
    labels: Sequence[str],
    path: str | Path,
) -> Path:
    """Draw a readable confusion matrix; indices map to the CSV metric table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(matrix)
    cell = 34
    left, top = 170, 100
    width = max(760, left + n * cell + 60)
    height = max(520, top + n * cell + 90)
    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    draw.text((30, 25), "DermaVC-Text confusion matrix - locked human test set", fill="#0E2230", font=_FONT)
    draw.text((30, 52), "Rows = true class, columns = predicted class", fill="#5A6B72", font=_FONT)

    values = [int(v) for row in matrix for v in row]
    maximum = max(values, default=1) or 1
    for r, row in enumerate(matrix):
        for c, value in enumerate(row):
            ratio = min(1.0, max(0.0, int(value) / maximum))
            green = int(245 - 95 * ratio)
            blue = int(248 - 70 * ratio)
            fill = (232, green, blue)
            x0, y0 = left + c * cell, top + r * cell
            draw.rectangle((x0, y0, x0 + cell, y0 + cell), fill=fill, outline="#FFFFFF", width=1)
            text = str(value)
            bbox = draw.textbbox((0, 0), text, font=_FONT)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text((x0 + (cell - tw) / 2, y0 + (cell - th) / 2 - 2), text, fill="#0E2230", font=_FONT)

    for i, label in enumerate(labels[:n]):
        short = label if n <= 14 else label[:14]
        draw.text((left - 10, top + i * cell + 9), f"{i}: {short}", fill="#0E2230", font=_FONT)
        if n <= 14:
            draw.text((left + i * cell + 8, top - 22), str(i), fill="#0E2230", font=_FONT)

    draw.text(
        (30, height - 45),
        "Class indices follow docs/figures/per_class_metrics.csv; diagonal cells are correct predictions.",
        fill="#5A6B72",
        font=_FONT,
    )
    img.save(path)
    return path


def write_drawio(path: str | Path) -> Path:
    """Write an editable Draw.io source for Fig. 1."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    vertices = []
    edges = []
    box_w, gap, start_x, y = 220, 100, 80, 120
    for i, (title, subtitle) in enumerate(_LAYERS):
        x = start_x + i * (box_w + gap)
        vertices.append(
            f'<mxCell id="n{i}" value="{html.escape(title)}&#10;{html.escape(subtitle)}" '
            f'style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E5F2F2;strokeColor=#11808A;" '
            f'vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{box_w}" height="120" as="geometry"/></mxCell>'
        )
        if i:
            edges.append(
                f'<mxCell id="e{i}" style="edgeStyle=orthogonalEdgeStyle;html=1;strokeColor=#11808A;" '
                f'edge="1" parent="1" source="n{i - 1}" target="n{i}"><mxGeometry relative="1" as="geometry"/></mxCell>'
            )

    vertices.append(
        '<mxCell id="stop" value="Emergency stop&#10;Rescue 1122 / crisis line" '
        'style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FBECED;strokeColor=#C23B43;" '
        'vertex="1" parent="1"><mxGeometry x="300" y="360" width="240" height="100" as="geometry"/></mxCell>'
    )
    edges.append(
        '<mxCell id="estop" value="emergency detected" style="edgeStyle=orthogonalEdgeStyle;html=1;strokeColor=#C23B43;dashed=1;" '
        'edge="1" parent="1" source="n1" target="stop"><mxGeometry relative="1" as="geometry"/></mxCell>'
    )
    vertices.append(
        '<mxCell id="feedback" value="Feedback bandit&#10;follow-up hints" '
        'style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FCF2DE;strokeColor=#B7791F;" '
        'vertex="1" parent="1"><mxGeometry x="800" y="360" width="240" height="100" as="geometry"/></mxCell>'
    )
    edges.append(
        '<mxCell id="fb" value="helpful click" style="edgeStyle=orthogonalEdgeStyle;html=1;strokeColor=#B7791F;dashed=1;" '
        'edge="1" parent="1" source="n5" target="feedback"><mxGeometry relative="1" as="geometry"/></mxCell>'
    )

    xml = (
        '<mxfile host="app.diagrams.net" agent="VitalCheck AI" version="24.0.0">'
        '<diagram id="vitalcheck-architecture" name="Fig. 1">'
        '<mxGraphModel dx="1422" dy="762" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1600" pageHeight="1050" math="0" shadow="0">'
        '<root><mxCell id="0"/><mxCell id="1" parent="0"/>'
        + "".join(vertices + edges)
        + "</root></mxGraphModel></diagram></mxfile>"
    )
    path.write_text(xml, encoding="utf-8")
    return path
