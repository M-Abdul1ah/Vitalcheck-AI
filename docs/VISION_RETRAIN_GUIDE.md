# Vision v2 retraining — morning handoff

Vision v2 is an extension of the existing DermaVC-Net model, **not a separate model**. It keeps the same seven classes, label order, calibration policy, app interface and deploy path. A verified checkpoint replaces the current one in place only if it beats the baseline.

## 1. Run the GPU training (you, in your own Colab)

1. Open `notebooks/vision_retrain_colab.ipynb` in Google Colab.
2. `Runtime` → `Change runtime type` → **T4 GPU** → `Save`.
3. `Runtime` → `Run all`. The notebook clones `main`, installs dependencies,
   downloads **all 17 parquet shards** (13 train + 2 validation + 2 test),
   prepares data, checks that training has all 7 classes and at least 5000 rows,
   trains 8 epochs on GPU, and prints metrics.
4. Download these 3 files from `/content/`:
   - `C_effnet_finetune_seed7_v2.pt`
   - `vision_v2_metrics.json`
   - `final_policy_v2.json`
5. Put them in one folder: `D:\Vitalcheck-AI\colab_exports\` and tell me the path.

I will NOT log into your Google account or handle browser credentials.

**Important:** both GPU exports are REJECTED. The first used 10 shards (4,512
training images; `test_acc 0.5135`, `melanoma_auc 0.511`, temperature `4.0`).
The second used all 17 shards (5,925 training images; `test_acc 0.5357`,
`melanoma_auc 0.4998`, temperature `2.6`). The already-deployed model itself
scores only `0.5634` / `0.4859` on that merged split, so it is not comparable
to the original held-out HAM10000 test. The old model (0.821 accuracy,
0.968 AUC) stays in production.

## 2. Finalize after the new exports arrive

```
D:\Vitalcheck-AI\venv\Scripts\python.exe scripts\finalize_vision_v2.py --from D:\Vitalcheck-AI\colab_exports
```
By default this only copies the checkpoint and prints the REAL metrics. The active model/policy is NOT replaced. Promotion requires the explicit `--activate` flag, and the script now refuses activation automatically unless `test_acc > 0.821` **and** `melanoma_auc > 0.968`.

Then: update the paper tables with the REAL metrics → rebuild DOCX/PDF and verify →
run the full suite → sync `deploy/space/` → commit/push both branches → reboot
Streamlit → live QA.

## 3. Extra testing checklist

1. Run the full suite twice; expect **476 passed / 20 warnings**.
2. Model-load smoke: `torch.load(..., weights_only=True)` and 7-class head `(7, 1280)`.
3. Calibration ECE before and after temperature scaling.
4. Per-class recall, especially melanoma.
5. Abstention checks: blurry photo, non-skin photo, low confidence, close call.
6. Live QA: English, Roman Urdu, Urdu, off-topic, emergency, follow-up, photo-only.
7. UI: XAI expander, Grad-CAM, workflow trace, bilingual labels.
8. Citation links return 200.
9. Paper verify: pages, figures, Tables I–V, citations, 0 out-of-bounds.

## 4. Constraints

- `paperwork/` stays local-only.
- Do NOT commit `docs/SYSTEM_AUDIT.md` or large data dirs (`data/vision_raw/`,
  `data/vision_v2/`, `training/splits_v2/`).
- No local CPU training; no browser login by assistant.
- Current green baseline: commits `3028746` (slides) and `443c4d4` (17-shard fix)
  on `origin/main` and `origin/feature/safety-gate-v2`.
