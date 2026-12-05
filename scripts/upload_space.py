"""Create/update the public Hugging Face Space that serves VitalCheck AI.

Usage (PowerShell):
    $env:HF_TOKEN = "<your write token>"
    venv\\Scripts\\python.exe scripts/upload_space.py <owner/space-name>

The token is read from the environment and is never printed or written to a file.
"""
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
SPACE_DIR = ROOT / "deploy" / "space"


def main() -> None:
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set HF_TOKEN to a Hugging Face write token before running this script.")

    repo_id = sys.argv[1].strip() if len(sys.argv) > 1 else os.getenv("HF_SPACE_ID", "").strip()
    if "/" not in repo_id:
        raise SystemExit("Pass the Space id as <owner/space-name>.")

    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="streamlit",
        private=False,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(SPACE_DIR),
        repo_id=repo_id,
        repo_type="space",
        commit_message="Deploy VitalCheck AI",
    )
    print(f"Space: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
