"""Regression guards for the vision-v2 data pipeline.

The first Colab run produced only 4512 training images because the download
script fetched too few shards, and the weak model was still exported. These
source-level checks make that failure mode visible before another GPU run.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_download_script_fetches_all_train_shards():
    src = (ROOT / "scripts" / "download_vision_shards_v2.py").read_text(encoding="utf-8")
    expected_train = [0, 2, 3, 4, 5, 6, 7, 8, 9, 17, 21, 22, 23]
    for i in expected_train:
        assert f"train-{i:05d}-of-00024.parquet" in src
    assert "validation-00000-of-00003.parquet" in src
    assert "validation-00002-of-00003.parquet" in src
    assert "test-00000-of-00003.parquet" in src
    assert "test-00002-of-00003.parquet" in src


def test_prepare_script_rejects_incomplete_train_data():
    src = (ROOT / "scripts" / "prepare_vision_data_v2.py").read_text(encoding="utf-8")
    assert "INCOMPLETE TRAIN DATA" in src
    assert "5000" in src
    assert "missing" in src
