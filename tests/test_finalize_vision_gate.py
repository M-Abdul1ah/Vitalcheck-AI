"""Regression tests: vision-v2 export must beat the baseline before activation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.finalize_vision_v2 as finalize  # noqa: E402


WEAK = {"test_acc": 0.5135, "melanoma_auc": 0.511}
STRONG = {"test_acc": 0.90, "melanoma_auc": 0.98}


def _exports(tmp_path: Path, metrics: dict) -> Path:
    src = tmp_path / "exports"
    src.mkdir()
    for key, name in finalize.EXPORTS.items():
        if key == "metrics":
            (src / name).write_text(json.dumps(metrics), encoding="utf-8")
        else:
            (src / name).write_text("dummy", encoding="utf-8")
    return src


def _redirect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copied = tmp_path / "copied"
    monkeypatch.setattr(finalize, "ROOT", tmp_path)
    monkeypatch.setattr(
        finalize,
        "DEST",
        {key: copied / name for key, name in finalize.EXPORTS.items()},
    )
    monkeypatch.setattr(finalize, "ACTIVE_MODEL", tmp_path / "active_model.pt")
    monkeypatch.setattr(finalize, "ACTIVE_POLICY", tmp_path / "active_policy.json")
    monkeypatch.setattr(finalize, "DEPLOY_MODEL", tmp_path / "deploy" / "model.pt")


def test_activate_refuses_weak_metrics(tmp_path, monkeypatch, capsys):
    src = _exports(tmp_path, WEAK)
    _redirect(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["finalize", "--from", str(src), "--activate"])
    rc = finalize.main()
    out = capsys.readouterr().out
    assert rc == 2
    assert "REFUSED" in out
    assert not finalize.ACTIVE_MODEL.exists()


def test_activate_accepts_strong_metrics(tmp_path, monkeypatch):
    src = _exports(tmp_path, STRONG)
    _redirect(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["finalize", "--from", str(src), "--activate"])
    rc = finalize.main()
    assert rc == 0
    assert finalize.ACTIVE_MODEL.exists()
    assert finalize.ACTIVE_POLICY.exists()
