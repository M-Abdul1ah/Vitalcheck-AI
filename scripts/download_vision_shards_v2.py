"""Fetch only the HF shards needed for the missing HAM classes in vision v2."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import time

import requests

BASE = "https://huggingface.co/datasets/ahmed-ai/skin-lesions-classification-dataset/resolve/main/data"
OUT = Path("data/vision_raw")
OUT.mkdir(parents=True, exist_ok=True)

FILES = [
    "train-00000-of-00024.parquet",
    "train-00002-of-00024.parquet",
    "train-00003-of-00024.parquet",
    "train-00004-of-00024.parquet",
    "train-00005-of-00024.parquet",
    "train-00006-of-00024.parquet",
    "train-00007-of-00024.parquet",
    "train-00008-of-00024.parquet",
    "train-00009-of-00024.parquet",
    "train-00017-of-00024.parquet",
    "train-00021-of-00024.parquet",
    "train-00022-of-00024.parquet",
    "train-00023-of-00024.parquet",
    "validation-00000-of-00003.parquet",
    "validation-00002-of-00003.parquet",
    "test-00000-of-00003.parquet",
    "test-00002-of-00003.parquet",
]


def fetch(name: str) -> tuple[str, str, int]:
    dest = OUT / name
    if dest.exists() and dest.stat().st_size > 1024:
        return name, "exists", dest.stat().st_size
    url = f"{BASE}/{name}"
    t0 = time.perf_counter()
    with requests.get(url, stream=True, timeout=(30, 120)) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)
    size = dest.stat().st_size
    print(f"downloaded {name}: {size/1e6:.1f} MB in {time.perf_counter()-t0:.1f}s", flush=True)
    return name, "downloaded", size


def main() -> int:
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch, n): n for n in FILES}
        results = []
        for fut in as_completed(futures):
            try:
                results.append(fut.result())
            except Exception as e:
                print(f"FAILED {futures[fut]}: {e}", flush=True)
                results.append((futures[fut], "failed", 0))
    total = sum(r[2] for r in results)
    print("SUMMARY " + ", ".join(f"{n}={s}" for n, s, _ in results), flush=True)
    print(f"FINAL total_mb={total/1e6:.1f}", flush=True)
    return 0 if all(s != "failed" for _, s, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
