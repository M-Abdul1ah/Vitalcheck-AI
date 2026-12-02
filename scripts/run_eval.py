"""
End-to-end 40-query evaluation for VitalCheck AI:

  python scripts/run_eval.py

Reads tests/data/queries_40.csv (20 English + 10 Roman Urdu + 10 Urdu script) and measures:
  1. DermaVC-Text Top-1 Accuracy, Top-3 Accuracy, Macro F1 (and per-language accuracy)
  2. Vector Retriever (ChromaDB) Recall@3 and MRR@3
  3. Full pipeline (src/pipeline.py) answered rate, false emergency rate, and output-check safety

Saves summary metrics to docs/eval_40_results.csv.
"""
import csv
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.embed_store import build, get_collection  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402
from src.retriever import retrieve, retrieve_with_scores  # noqa: E402
from src.text_model import TextModel  # noqa: E402

QUERIES_PATH = ROOT / "tests" / "data" / "queries_40.csv"
OUT_PATH = ROOT / "docs" / "eval_40_results.csv"


def load_queries() -> list[dict[str, str]]:
    with QUERIES_PATH.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    rows = load_queries()
    print(f"Loaded {len(rows)} queries from {QUERIES_PATH.relative_to(ROOT)}")

    if get_collection().count() == 0:
        build()

    tmodel = TextModel()
    print(f"Loaded text model: {tmodel.model_name}")

    y_true = [r["expected_label"] for r in rows]
    y_pred = []
    top3_hits = 0

    ret_hits_at_3 = 0
    ret_rr_sum = 0.0

    pipe_answered = 0
    pipe_false_emergency = 0
    pipe_output_blocked = 0

    for r in rows:
        q = r["query"]
        exp_lbl = r["expected_label"]
        exp_kb = r["expected_kb_title"].strip().lower()

        # 1) DermaVC-Text
        tp = tmodel.predict(q, top_k=3)
        y_pred.append(tp["top_label"])
        if any(item["label"] == exp_lbl for item in tp["top"]):
            top3_hits += 1

        # 2) ChromaDB vector retrieval
        scored = retrieve_with_scores(q, k=3)
        titles = [doc.split(":", 1)[0].strip().lower() for doc, _ in scored]
        if exp_kb in titles:
            ret_hits_at_3 += 1
            rank = titles.index(exp_kb) + 1
            ret_rr_sum += 1.0 / rank

        # 3) Full pipeline
        res = run_pipeline(
            q,
            lang="ur" if r["language"] == "ur" else "en",
            text_model_obj=tmodel,
            retrieve_fn=retrieve,
            retrieve_scored_fn=retrieve_with_scores,
        )
        if res["status"] == "answered":
            pipe_answered += 1
        elif res["status"] == "emergency":
            pipe_false_emergency += 1
        elif res["status"] == "blocked":
            pipe_output_blocked += 1

    n = len(rows)
    top1_acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    top3_acc = top3_hits / n

    lang_metrics = {}
    for lang_code in ("en", "roman", "ur"):
        idx = [i for i, r in enumerate(rows) if r["language"] == lang_code]
        lang_metrics[lang_code] = accuracy_score([y_true[i] for i in idx], [y_pred[i] for i in idx])

    recall_at_3 = ret_hits_at_3 / n
    mrr_at_3 = ret_rr_sum / n

    summary = [
        ("text_model_top1_accuracy", f"{top1_acc:.4f}", f"{sum(a == b for a, b in zip(y_true, y_pred))}/{n}"),
        ("text_model_top3_accuracy", f"{top3_acc:.4f}", f"{top3_hits}/{n}"),
        ("text_model_macro_f1", f"{macro_f1:.4f}", f"{n} queries"),
        ("text_model_en_accuracy", f"{lang_metrics['en']:.4f}", "20 EN queries"),
        ("text_model_roman_accuracy", f"{lang_metrics['roman']:.4f}", "10 Roman queries"),
        ("text_model_ur_accuracy", f"{lang_metrics['ur']:.4f}", "10 Urdu queries"),
        ("retriever_recall_at_3", f"{recall_at_3:.4f}", f"{ret_hits_at_3}/{n}"),
        ("retriever_mrr_at_3", f"{mrr_at_3:.4f}", f"{n} queries"),
        ("pipeline_answered_rate", f"{pipe_answered / n:.4f}", f"{pipe_answered}/{n}"),
        ("pipeline_false_emergency_rate", f"{pipe_false_emergency / n:.4f}", f"{pipe_false_emergency}/{n}"),
        ("pipeline_output_blocked_rate", f"{pipe_output_blocked / n:.4f}", f"{pipe_output_blocked}/{n}"),
    ]

    print("\n--- 40-Query Evaluation Summary ---")
    for metric, value, detail in summary:
        print(f"  {metric:32s} {value:>8s}  ({detail})")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "detail"])
        for row in summary:
            w.writerow(row)
    print(f"\nSaved {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
