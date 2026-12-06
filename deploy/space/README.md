---
title: VitalCheck AI
emoji: 🩺
colorFrom: green
colorTo: blue
sdk: docker
app_port: 8501
pinned: false
short_description: Bilingual skin-health triage assistant with an emergency safety gate
tags:
- streamlit
- dermatology
- machine-learning
---

# VitalCheck AI

Bilingual (English / Urdu / Roman Urdu) skin-health information assistant.

- **DermaVC-Net** analyses a skin photo (EfficientNet-B0, 7 lesion classes).
- **DermaVC-Text** classifies symptom descriptions across 28 labels.
- A rule-based **safety gate** runs before every model and stops on emergency signs.

General information only, not a diagnosis. Photos are processed in memory and never stored.
