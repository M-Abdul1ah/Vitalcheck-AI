# Vision v2 retraining — morning handoff

## 1. Run the GPU training (you, in your own Colab)
1. Open `notebooks/vision_retrain_colab.ipynb` in Google Colab.
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**. The notebook clones `main`, installs deps, downloads 10 parquet shards, prepares data, trains 8 epochs on GPU, and prints metrics.
4. Download these 3 files from `/content/`:
   - `C_effnet_finetune_seed7_v2.pt`
   - `vision_v2_metrics.json`
   - `final_policy_v2.json`
5. Put them in one folder on this machine (for example `D:\Vitalcheck-AI\colab_exports\`) and tell me the path.

Do **not** log in through the browser here. No credentials are handled by the assistant.

## 2. What I do automatically after that
```powershell
D:\Vitalcheck-AI\venv\Scripts\python.exe scripts\finalize_vision_v2.py --from D:\Vitalcheck-AI\colab_exports
```
This verifies the exports, prints the real metrics, copies/activates the new checkpoint and policy, backs up the old ones, and syncs the model to `deploy/space/`.

Then I finish: real numbers in the paper tables → rebuild DOCX/PDF → verify → full pytest → sync deploy → commit/push both branches → reboot Streamlit → live QA.

## 3. Extra testing suggestions (after integration)
Run these in order; each is quick except the full suite.

1. **Unit suite (2×)**: `venv\Scripts\python.exe -m pytest -q` — expect no new failures vs the current 470 passed / 20 warnings.
2. **Model load smoke test**: `python -c "from src.skin_model import SkinModel; m=SkinModel(); print(m.classes, m.policy)"`.
3. **Calibration check**: compare old vs new temperature and ECE in `training/results/`; new temperature must not be 1.0 by accident.
4. **Per-class recall table**: check melanoma recall specifically; do not accept a drop without reviewing the confusion matrix.
5. **Toxicity of abstention**: confirm `SKIN_QUALITY_GATE=0` and `SKIN_TTA=0` still work and that melanoma flag is never suppressed.
6. **Live QA (10 probes)**: off-topic, emergency chest pain, self-harm, greeting, follow-up, English skin query, Roman Urdu, Urdu script, photo-only upload, PDF report.
7. **UI check**: English and Urdu XAI expander, workflow trace, Grad-CAM, model-status pills.
8. **KB links**: verify DermNet dry-skin/folliculitis and NHS ringworm still resolve.
9. **Paper check**: `verify_paper_pdf.py <pdf>` → figures on pages 2 and 6, Tables I–V, citations [1]–[15], 0 overflow.

## 4. Constraints
- Keep `paperwork/` local-only; never commit it.
- Do not commit `docs/SYSTEM_AUDIT.md` or the large `data/vision_raw/`, `data/vision_v2/`, `training/splits_v2/` folders.
- No local CPU training (it hung the laptop); no browser login by the assistant.
- Current green baseline: commit `c0888be` on `origin/main` and `origin/feature/safety-gate-v2`.
