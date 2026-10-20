"""
Unit Tests for FailSafeAI Model Architectures
"""

import numpy as np
import pytest
import torch
from src.models.unet import UNet2D, EvidentialUNet2D
from src.models.inpainter import TinyInpainter2D


def test_standard_unet_shapes():
    """Verify Standard U-Net produces valid output logits matching input spatial dimensions."""
    model = UNet2D(in_channels=2, num_classes=4)
    model.eval()
    dummy_input = torch.rand(2, 2, 128, 128)
    with torch.no_grad():
        output = model(dummy_input)

    assert output.shape == (2, 4, 128, 128)
    probs = torch.softmax(output, dim=1)
    sums = torch.sum(probs, dim=1)
    np.testing.assert_allclose(sums.numpy(), 1.0, atol=1e-5)


def test_evidential_unet_shapes():
    """Verify Evidential U-Net outputs strictly positive Dirichlet evidence."""
    model = EvidentialUNet2D(in_channels=2, num_classes=4)
    model.eval()
    dummy_input = torch.rand(2, 2, 128, 128)
    with torch.no_grad():
        evidence = model(dummy_input)

    assert evidence.shape == (2, 4, 128, 128)
    assert torch.all(evidence > 0.0)


def test_tiny_inpainter_shapes():
    """Verify Tiny Inpainter produces single-channel intensity map bounded in [0, 1]."""
    inpainter = TinyInpainter2D(in_channels=1, out_channels=1)
    inpainter.eval()
    dummy_flair = torch.rand(2, 1, 128, 128)
    with torch.no_grad():
        output = inpainter(dummy_flair)

    assert output.shape == (2, 1, 128, 128)
    assert torch.all(output >= 0.0)
    assert torch.all(output <= 1.0)
