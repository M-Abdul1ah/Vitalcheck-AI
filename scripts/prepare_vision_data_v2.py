"""Prepare a balanced 7-class vision dataset from the downloaded HF parquet shards.

Source: ahmed-ai/skin-lesions-classification-dataset (HAM10000 + MSLDv2.0).
Only the seven HAM10000-equivalent labels are kept so the deployed model keeps
the same 7-class output order in training/classes.json.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent

# HF ClassLabel id -> our existing code (training/classes.json order)
HAM_LABELS = {
    0: "akiec",
    1: "bcc",
    2: "bkl",
    5: "df",
    9: "nv",
    10: "mel",
    13: "vasc",
}
FIELDS = ["lesion_id", "image_id", "dx", "dx_type", "age", "sex", "localization", "dataset", "path"]


def read_rows(path: Path):
    table = pq.read_table(path, columns=["image", "label"])
    for row in table.to_pylist():
        image = row.get("image") or {}
        blob = image.get("bytes")
        name = image.get("path") or ""
        label = row.get("label")
        if blob and label in HAM_LABELS:
            yield HAM_LABELS[label], name, bytes(blob)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "vision_raw"))
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "vision_v2"))
    parser.add_argument("--splits-dir", default=str(ROOT / "training" / "splits_v2"))
    parser.add_argument("--max-per-class", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    raw = Path(args.raw_dir)
    out = Path(args.out_dir)
    splits = Path(args.splits_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    for split, pattern in (("train", "train-*.parquet"), ("val", "validation-*.parquet"), ("test", "test-*.parquet")):
        buckets: dict[str, list[tuple[str, bytes]]] = {code: [] for code in HAM_LABELS.values()}
        for shard in sorted(raw.glob(pattern)):
            for dx, name, blob in read_rows(shard):
                image_id = Path(name).stem or f"{shard.stem}_{len(buckets[dx])}"
                if image_id in seen:
                    continue
                seen.add(image_id)
                buckets[dx].append((image_id, blob))
        rows = []
        for dx in sorted(buckets):
            items = buckets[dx]
            rng.shuffle(items)
            for image_id, blob in items[: args.max_per_class]:
                rel = Path(split) / dx / f"{image_id}.jpg"
                target = out / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(blob)
                rows.append({
                    "lesion_id": image_id,
                    "image_id": image_id,
                    "dx": dx,
                    "dx_type": "hf",
                    "age": "",
                    "sex": "",
                    "localization": "",
                    "dataset": "HAM10000+MSLDv2.0",
                    "path": str(rel).replace("\\", "/"),
                })
        with (splits / f"{split}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        counts = {dx: sum(1 for r in rows if r["dx"] == dx) for dx in sorted(buckets)}
        print(f"{split}: {len(rows)} images {counts}", flush=True)
        missing = [dx for dx, n in counts.items() if n == 0]
        if split == "train" and (missing or len(rows) < 5000):
            raise SystemExit(
                f"INCOMPLETE TRAIN DATA: {len(rows)} images, missing classes {missing}. "
                "The parquet download skipped shards. Re-run scripts/download_vision_shards_v2.py "
                "until all 17 shards are present, then re-run this prepare script. "
                "Refusing to train on incomplete data."
            )


if __name__ == "__main__":
    main()
