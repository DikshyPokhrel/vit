"""
Integration Tests for Demo Modes and Checkpoint Validation
"""

import os
import subprocess
import sys
import torch
from src.models.unet import UNet2D, TinyInpainter2D


def test_segmentation_checkpoint_loads():
    """Verify baseline_unet_checkpoint.pt exists and loads cleanly into UNet2D."""
    ckpt_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "results", "baseline_unet_checkpoint.pt")
    )
    assert os.path.isfile(ckpt_path), f"Checkpoint missing at: {ckpt_path}"
    model = UNet2D(in_channels=2, num_classes=4)
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    dummy = torch.rand(1, 2, 128, 128)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (1, 4, 128, 128)


def test_inpainter_checkpoint_loads():
    """Verify tiny_inpainter_checkpoint.pt exists and synthesizes single-channel contrast."""
    ckpt_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "results", "tiny_inpainter_checkpoint.pt")
    )
    assert os.path.isfile(ckpt_path), f"Checkpoint missing at: {ckpt_path}"
    inpainter = TinyInpainter2D(in_channels=1, out_channels=1)
    state = torch.load(ckpt_path, map_location="cpu")
    inpainter.load_state_dict(state)
    inpainter.eval()

    dummy_flair = torch.rand(1, 1, 128, 128)
    with torch.no_grad():
        synth = inpainter(dummy_flair)
    assert synth.shape == (1, 1, 128, 128)
    assert torch.all(synth >= 0.0) and torch.all(synth <= 1.0)


def test_synthetic_demo_cli_execution():
    """Verify demo.py runs in synthetic mode with returncode 0."""
    script_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "scripts", "demo.py")
    )
    res = subprocess.run(
        [sys.executable, script_path, "--mode", "synthetic"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Synthetic demo failed with error:\n{res.stderr}"
    assert "DEMONSTRATION RESULTS SUMMARY" in res.stdout
    assert "ACCEPTED (Autonomous Safe)" in res.stdout
    assert "REJECTED (Escalated)" in res.stdout


def test_real_demo_cli_execution():
    """Verify demo.py runs in real mode using the local BraTS dataset."""
    script_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "scripts", "demo.py")
    )
    res = subprocess.run(
        [sys.executable, script_path, "--mode", "real"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Real demo failed with error:\n{res.stderr}"
    assert "DEMONSTRATION RESULTS SUMMARY" in res.stdout
    assert "Real BraTS 2020 Held-Out Patient Slice" in res.stdout
