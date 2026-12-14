"""Regression test for the Colab CUDA device-transfer bug.

The training loop sends the model to CUDA but batches arrived on CPU, causing:
RuntimeError: Input type (torch.FloatTensor) and weight type (torch.cuda.FloatTensor)
should be the same.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_training_loop_moves_batches_to_device():
    source = (ROOT / "scripts" / "train_effnet_v2.py").read_text(encoding="utf-8")
    start = source.index("for x, y in train_loader:")
    end = source.index("vl, vy = predict_logits", start)
    loop = source[start:end]
    assert "x = x.to(device)" in loop
    assert "y = y.to(device)" in loop
    assert loop.index("x = x.to(device)") < loop.index("loss = criterion(model(x), y)")
    assert loop.index("y = y.to(device)") < loop.index("loss = criterion(model(x), y)")


def test_colab_patch_cell_includes_device_transfer():
    notebook = (ROOT / "notebooks" / "vision_retrain_colab.ipynb").read_text(encoding="utf-8")
    assert "x = x.to(device)" in notebook
    assert "y = y.to(device)" in notebook
