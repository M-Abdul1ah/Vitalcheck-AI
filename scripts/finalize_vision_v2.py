"""Integrate the vision-v2 exports produced by the Colab notebook.

Usage (after running notebooks/vision_retrain_colab.ipynb on a GPU and copying
the three exported files into one folder on this machine):

    python scripts/finalize_vision_v2.py --from <folder-with-exports>

The script never invents metrics: it only copies files that actually exist.
It copies the new checkpoint/policy into the app, keeps backups of the old
ones, and syncs the runtime files to deploy/space/. The paper is updated
separately from the real metrics JSON.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXPORTS = {
    "model": "C_effnet_finetune_seed7_v2.pt",
    "metrics": "vision_v2_metrics.json",
    "policy": "final_policy_v2.json",
}
DEST = {
    "model": ROOT / "models" / "C_effnet_finetune_seed7_v2.pt",
    "metrics": ROOT / "training" / "results" / "vision_v2_metrics.json",
    "policy": ROOT / "training" / "results" / "final_policy_v2.json",
}
ACTIVE_MODEL = ROOT / "models" / "C_effnet_finetune_seed7.pt"
ACTIVE_POLICY = ROOT / "training" / "results" / "final_policy.json"
DEPLOY_MODEL = ROOT / "deploy" / "space" / "models" / "C_effnet_finetune_seed7.pt"

BASELINE_TEST_ACC = 0.821
BASELINE_MELANOMA_AUC = 0.968


def beats_baseline(metrics: dict) -> bool:
    """True only when the exported v2 model beats both active-vision metrics."""
    try:
        acc = float(metrics["test_acc"])
        auc = float(metrics["melanoma_auc"])
    except (KeyError, TypeError, ValueError):
        return False
    return acc > BASELINE_TEST_ACC and auc > BASELINE_MELANOMA_AUC


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True, help="folder containing the 3 Colab exports")
    ap.add_argument("--activate", action="store_true", help="promote the new model/policy after you have checked the real metrics")
    args = ap.parse_args()

    src_dir = Path(args.src).expanduser().resolve()
    missing = [name for name in EXPORTS.values() if not (src_dir / name).is_file()]
    if missing:
        print("MISSING exports:", ", ".join(missing))
        print("Run notebooks/vision_retrain_colab.ipynb on a GPU and copy the 3 files here first.")
        return 1

    for key, name in EXPORTS.items():
        dest = DEST[key]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_dir / name, dest)
        print(f"copied {name} -> {dest.relative_to(ROOT)}")

    metrics = json.loads(DEST["metrics"].read_text(encoding="utf-8"))
    print("REAL metrics from Colab:")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    if args.activate and not beats_baseline(metrics):
        print("REFUSED: v2 does not beat the active baseline, so nothing was activated.")
        print(
            f"Need test_acc > {BASELINE_TEST_ACC} and melanoma_auc > {BASELINE_MELANOMA_AUC}. "
            f"Got {metrics.get('test_acc')} and {metrics.get('melanoma_auc')}."
        )
        return 2

    if args.activate:
        for src, dest in ((DEST["model"], ACTIVE_MODEL), (DEST["policy"], ACTIVE_POLICY)):
            if dest.exists():
                backup = dest.with_suffix(dest.suffix + ".v1.bak")
                shutil.copy2(dest, backup)
                print(f"backup {dest.relative_to(ROOT)} -> {backup.relative_to(ROOT)}")
            shutil.copy2(src, dest)
            print(f"activated {dest.relative_to(ROOT)}")
        if DEPLOY_MODEL.parent.exists():
            shutil.copy2(DEST["model"], DEPLOY_MODEL)
            print(f"synced model -> {DEPLOY_MODEL.relative_to(ROOT)}")

    print("Next: update paperwork/build_paper_v2.py with the REAL metrics, rebuild the paper, run pytest, sync deploy/space, push both branches, reboot Streamlit and do live QA.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
