# VitalCheck AI — Better Version 🩺

A bilingual (Urdu/English) **dermatology guidance app** built as a semester group project with free-tier tools.
It gives general information about skin concerns and always sends serious cases to a doctor.

This repository holds the **Better Version** of VitalCheck AI: the improved build after the earlier version that was submitted.

> ⚠️ **Disclaimer:** VitalCheck AI is an informational tool only. It does not diagnose or prescribe. Always consult a licensed doctor.

**Project idea, system architecture and workflow designed by Muhammad Abdullah Nawaz.**

---

## Better Version status (21 December 2026)

| Built and working | Planned (later / optional) |
|---|---|
| Streamlit multipage app (English/Urdu, RTL, mobile-friendly sidebar) | Phone-photo test and skin-tone fairness test |
| Emergency safety gate (English, Urdu, Roman Urdu) with pattern rules (`79/79` red flags, `0/98` false alarms, `21/21` red-team probes) | Phone-photo and skin-tone fairness tests; optional HF checkpoint hosting |
| Greeting, small-talk, vague-input guard, and off-topic routing | Extra common-conditions image dataset for DermaVC-Net v1.1 |
| **DermaVC-Text**: our own 28-class multilingual text classifier (24 clinical + 4 non-clinical, EN/Urdu/Roman Urdu) | |
| **DermaVC-Net** photo analysis: top-3 possible matches, calibrated confidence, melanoma warning, Grad-CAM heatmap | |
| Sourced 24-condition knowledge base (`data/dermatology_kb.txt` + `data/kb_sources.csv`) + ChromaDB fallback | |
| Clarifying follow-up questions (`src/followup.py`) in English and Urdu | |
| Output check (blocks medicine names, doses, definite diagnosis; `30/30` unsafe blocked, `0/18` false blocks) | |
| Clean pure-Python pipeline (`src/pipeline.py`) + 40-query end-to-end eval (`scripts/run_eval.py`) | |
| Workflow tab (live animated agent trace), photo cleanup (never stored), PDF health report (Urdu & English) | |
| Input length and rate limits, feedback form, CI with `pytest` and `gitleaks` | |
| Explainability layer: ranked words for text (linear coefficients, attention rollout, occlusion) and Grad-CAM heatmap for photos | |
| Answer card: ranked-word summary with strength bar, urgency/evidence/model badges, model-compare panel, demo buttons, four-step strip and a display-only follow-up hint bandit | |
| Transformer Model C v2 (117.7M params, 0.9402 locked test) and three BiGRU baselines compared; TF-IDF Model A stays production at 0.9946 | |
| Vision v2 extension pipeline (HAM10000 + MSLDv2.0, 17 shards, Colab GPU) implemented and guarded; both exports rejected because the merged split is not comparable, so the 0.821 / 0.968 baseline stays active | Clean, comparable held-out dermoscopy dataset before any v2 promotion |
| Earlier submitted set: IEEE paper (12 pages, Tables I-V), 4-slide deck (Problem, System Architecture, Model & Evidence Flow, Conclusion), updated architecture diagrams, 498 pytest tests | |
| Better Version: self-harm wording coverage (`kill my self`, `end my life`, bare `suicide`) with negation handling; guided symptom checklist, optional-detail gap panel, information-only confidence score, per-class metrics + confusion matrix, and a 5-slide deck with sequential IEEE figure numbering; 526 pytest tests | |

An earlier prototype with an external LLM (Groq / Gemini / LangChain) and A2A agents is kept on the branch `archive/llm-prototype`. Gemini was dropped once our own models (`DermaVC-Net` and `DermaVC-Text`) were integrated.

## Public demo

**Free option:** Streamlit Community Cloud hosts public apps for free from GitHub. See `deploy/STREAMLIT_CLOUD.md` for the exact steps.

**Hugging Face Space:** a ready-to-upload copy is in `deploy/space/` (pinned dependencies, bundled KB, text model and vision checkpoint). Spaces no longer offer a Streamlit SDK; this bundle uses the Docker SDK, which requires a PRO/Team plan. With such a plan:

```powershell
$env:HF_TOKEN = "<your Hugging Face write token>"
venv\Scripts\python.exe scripts/upload_space.py mabdullah218/vitalcheck-ai
```

The token is read from the environment and is never written to the repo.

## How it works

```text
message / guided symptom checklist -> emergency gate -> intent / off-topic guard -> photo analysis (DermaVC-Net + quality/TTA/abstention)
        -> symptom classifier (DermaVC-Text) + explainability -> sourced KB / ChromaDB fallback
        -> grounded answer + optional-detail gap panel + information-only confidence -> output check -> answer card + sources + PDF
```

1. **Emergency gate:** fixed rules and patterns. A red-flag phrase stops everything and shows an urgent warning (Rescue 1122 for physical emergencies). Self-harm instead gets a calm, non-judgemental message asking the user to talk to someone they trust and contact a local crisis line or emergency services now. The Better Version also catches split wording such as `kill my self`, `end my life`, and bare `suicide`, while negations such as `not suicidal` stay benign. No crisis-line number is hardcoded: set `CRISIS_LINE` in the environment (or `.env`) to the number you want shown.
2. **Small-talk, vague check and guided intake:** a greeting gets a friendly reply; a vague message gets a request for details. The optional symptom checklist collects body area, duration, appearance, feeling, spread and fever/unwell state, then passes them into the same pipeline as free text. The answer card shows an optional gap panel for details that were not supplied, plus an information-only confidence score; neither is a diagnosis or an urgency rating.
3. **Photo analysis:** our own EfficientNet-B0 model (DermaVC-Net) returns the top 3 possible matches with calibrated confidence. A four-view TTA pass stabilises the prediction; a blur/skin-fraction check can abstain with a visible reason. Below 50% confidence it says "unclear, please see a doctor". A melanoma probability of 25% or more triggers a warning, and a Grad-CAM heatmap shows where the model looked. The photo is never written to disk.
4. **Symptom classification & knowledge base:** `DermaVC-Text` classifies English, Urdu, and Roman Urdu descriptions across 28 labels (24 clinical conditions + 4 non-clinical intents) and maps clinical predictions directly to sourced NHS/DermNet knowledge-base entries (`data/kb_sources.csv`), with ChromaDB multilingual vector search as fallback. An explainability layer shows the ranked words that influenced the answer (linear coefficients for TF-IDF, attention rollout for the transformer, occlusion for the BiGRU); these are evidence only and never change the safety gate.
5. **Answer & follow-up questions:** built strictly from the matched knowledge-base entries alongside clarifying follow-up questions (`src/followup.py`). A mole-type photo result adds the ABCDE mole advice.
6. **Output check:** fixed rules block medicine names, doses and definite-diagnosis wording and add a doctor reminder.

## Our own models

| Model | Job | Status |
|---|---|---|
| **DermaVC-Net** | Skin photo to 7 lesion classes | Trained and integrated. Test accuracy 0.821 ± 0.009, macro F1 0.742 ± 0.014, AUC 0.968 (3 seeds); 4.017M parameters and 0.769 GFLOPs. See `docs/MODEL_CARD.md` |
| **DermaVC-Text** | Symptom text (English, Urdu, Roman Urdu) to 28 classes | Trained and integrated. TF-IDF Model A is production (locked test 0.9946, 0.264M params); transformer C v2 reaches 0.9402 (117.7M params), and BiGRU baselines reach 0.587-0.669. 40-query eval Top-1 0.975, Top-3 1.000. |

## Tech stack (free)

Streamlit, PyTorch + torchvision (`DermaVC-Net`), scikit-learn + Transformers (`DermaVC-Text`), ChromaDB, sentence-transformers (`paraphrase-multilingual-MiniLM-L12-v2`), Pillow, fpdf2, pytest, GitHub Actions.

## Paper figures and slide deck

The current deck has five slides with sequential IEEE-style figure numbers: Fig. 1 (six-layer architecture), Fig. 2 (model and evidence flow), and Fig. 3 (confusion matrix with a Table I snapshot). Captions and the editable Draw.io source are described in `docs/PAPER_FIGURES.md`; the generated CSV/PNG artifacts live in `docs/figures/`.

```powershell
venv\Scripts\python.exe scripts/generate_paper_figures.py
venv\Scripts\python.exe scripts/update_presentation.py
```

## Setup

```powershell
git clone https://github.com/M-Abdul1ah/Vitalcheck-AI.git
cd Vitalcheck-AI
python -m venv venv
venv\Scripts\activate          # Windows (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Python 3.10 or newer. The knowledge-base database is built automatically on the first start. No API key is needed.

**Photo analysis needs the model file.** Model files are never stored in Git. Put `C_effnet_finetune_seed7.pt` in a `models/` folder in the project, or set `SKIN_MODEL_PATH` to its location. Without the file the app still works and says that photo analysis is not available. Check your setup with:

```powershell
python scripts/check_skin_model.py
python scripts/check_skin_model.py --image "path\to\photo.jpg"
```

Run the tests:

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

## Project layout

```text
app.py                      Streamlit app
src/safety_check.py         emergency gate (rules and patterns)
src/intent.py               greeting / small-talk check
src/input_guard.py          too-vague message check
src/output_check.py         output check (rules)
src/pipeline.py             single pure-Python end-to-end pipeline
src/kb.py                   knowledge-base loader, source citations, answer builder
src/followup.py             bilingual clarifying follow-up questions
src/intake.py               structured symptom checklist fields and prompt parsing
src/gap_analysis.py         optional-detail gap questions for the answer card
src/triage.py               information-only confidence score
src/report_figures.py       architecture / confusion-matrix figures and Draw.io source
src/embed_store.py          builds the ChromaDB knowledge base
src/retriever.py            knowledge-base search
src/vision_agent.py         photo preparation
src/skin_model.py           DermaVC-Net: load, predict, calibration, Grad-CAM
src/text_model.py           DermaVC-Text: load, predict (28 classes, 3 languages)
src/report_gen.py           PDF report
src/trace.py, workflow_ui.py   Workflow tab
src/limits.py               input length and rate limits
src/explainability.py       ranked text evidence and Grad-CAM support
src/presentation.py         answer-card badges, evidence strength and four-step strip
data/dermatology_kb.txt     knowledge base
training/                   DermaVC-Net results, splits, class files (9 runs)
docs/                       roadmap, model card, training plan, architecture review, vision v2 guide
notebooks/                  vision_retrain_colab.ipynb for GPU retraining
scripts/                    model check, training/evaluation, complexity and Colab data-prep scripts
tests/                      pytest tests
```

## Team

Supervised by Saba Ramzan, Department of Computer Science, University of Lahore.

| Member | Role |
|---|---|
| M. Abdullah Nawaz | Team lead, ML engineer: architecture, DermaVC-Net, integration, evaluation |
| Muhammad Yousaf | Co-author |
| Izhan Malik | Co-author |
| Abdul Rehman | Co-author |


## Known limits

General guidance only, not a diagnosis. DermaVC-Net is trained on dermoscopy images (HAM10000, mostly moles) and knows only 7 lesion types. It cannot recognise acne, eczema or rashes, accuracy on normal phone photos will be lower, and the data is skewed to lighter skin tones. Its melanoma recall is about 65%. The phone-photo and skin-tone tests are not done yet. The emergency word lists are a starting point, not clinically validated. See `docs/MODEL_CARD.md` and `docs/ROADMAP.md`.
