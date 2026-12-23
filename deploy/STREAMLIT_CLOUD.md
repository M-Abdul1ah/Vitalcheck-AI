# Free public URL: Streamlit Community Cloud

Hugging Face Spaces no longer offers a Streamlit SDK, and Docker Spaces require
a paid plan. Streamlit Community Cloud hosts public apps for free from GitHub.

Steps:

1. Push the working branch to GitHub (`git push -u origin fix/self-harm-wording-better-version`).
2. Open https://share.streamlit.io and sign in with GitHub.
3. Click **New app**, then choose:
   - Repository: `M-Abdul1ah/Vitalcheck-AI`
   - Branch: `fix/self-harm-wording-better-version`
   - Main file: `app.py`
4. Click **Deploy**. The URL will be `https://<your-app-name>.streamlit.app`.

First launch takes several minutes: it installs pinned dependencies (including
CPU-only PyTorch), then loads the text model. The embedding model is downloaded
in the background on first use, so the page opens quickly.

The vision checkpoint (`models/C_effnet_finetune_seed7.pt`) and the prebuilt
ChromaDB index are committed, so photo analysis and retrieval work on a fresh
cloud machine.
