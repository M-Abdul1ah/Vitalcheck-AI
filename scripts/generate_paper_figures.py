"""Generate the figures and per-class metrics used by the paper and slide deck.

Run from the repository root: `venv\\Scripts\\python.exe scripts/generate_paper_figures.py`
"""

from __future__ import annotations

import csv
import sys
import warnings
from pathlib import Path

import joblib
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.report_figures import FIGURE_CAPTIONS, render_architecture_png, render_confusion_matrix_png, write_drawio  # noqa: E402
from src.text_model import LABELS, MODEL_A_PATH  # noqa: E402

TEST_CSV = ROOT / "data" / "text_dataset" / "test.csv"
OUT = ROOT / "docs" / "figures"

warnings.filterwarnings("ignore", category=InconsistentVersionWarning)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    with TEST_CSV.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    texts = [row["text"] for row in rows]
    y_true = [row["label"] for row in rows]

    pipe = joblib.load(MODEL_A_PATH)
    y_pred = list(pipe.predict(texts))

    labels = list(LABELS.keys())
    precision, recall, per_f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    metrics_csv = OUT / "per_class_metrics.csv"
    with metrics_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "label", "display_name", "precision", "recall", "f1", "support"])
        for i, label in enumerate(labels):
            writer.writerow([
                i,
                label,
                LABELS[label][0],
                f"{precision[i]:.4f}",
                f"{recall[i]:.4f}",
                f"{per_f1[i]:.4f}",
                int(support[i]),
            ])

    cm_csv = OUT / "confusion_matrix.csv"
    with cm_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["true\\predicted"] + labels)
        for i, row in enumerate(matrix):
            writer.writerow([labels[i]] + [int(v) for v in row])

    render_architecture_png(OUT / "architecture.png")
    write_drawio(OUT / "architecture.drawio")
    render_confusion_matrix_png(matrix, [LABELS[label][0] for label in labels], OUT / "confusion_matrix.png")

    doc = ROOT / "docs" / "PAPER_FIGURES.md"
    doc.write_text(
        "# Paper figures and tables (Better Version)\n\n"
        "Figure numbering is sequential and follows IEEE style. Captions sit below "
        "each figure in the deck; the editable source for Fig. 1 is committed so the "
        "diagram can be updated without redrawing it.\n\n"
        f"{FIGURE_CAPTIONS['fig1']}\n\n"
        f"{FIGURE_CAPTIONS['fig2']}\n\n"
        f"{FIGURE_CAPTIONS['fig3']}\n\n"
        "Table I. Per-class precision, recall, F1-score and support for DermaVC-Text "
        "on the 184-row locked human-authored test set. Full table: "
        "`docs/figures/per_class_metrics.csv`.\n\n"
        "Artifacts: `docs/figures/architecture.png`, `docs/figures/architecture.drawio`, "
        "`docs/figures/confusion_matrix.png`, `docs/figures/confusion_matrix.csv`.\n",
        encoding="utf-8",
    )

    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"Saved 28-class metrics for {len(rows)} locked rows to {OUT.relative_to(ROOT)}")
    print(f"Accuracy: {acc:.4f} | Macro F1: {macro:.4f}")


if __name__ == "__main__":
    main()
