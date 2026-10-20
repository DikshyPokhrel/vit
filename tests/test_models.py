"""
Unit Tests for FailSafeAI Model Architectures
"""

import numpy as np
import pytest
import tensorflow as tf
from src.models.unet import build_unet, build_evidential_unet, build_tiny_inpainter


def test_standard_unet_shapes():
    """Verify Standard U-Net produces valid softmax probabilities."""
    model = build_unet(input_shape=(128, 128, 2), num_classes=4)
    dummy_input = np.random.uniform(0.0, 1.0, size=(2, 128, 128, 2)).astype(np.float32)
    output = model(dummy_input)

    assert output.shape == (2, 128, 128, 4)
    # Check that softmax probabilities sum to approximately 1.0 across class dimension
    sums = np.sum(output.numpy(), axis=-1)
    np.testing.assert_allclose(sums, 1.0, atol=1e-5)


def test_evidential_unet_shapes():
    """Verify Evidential U-Net outputs strictly positive Dirichlet evidence."""
    model = build_evidential_unet(input_shape=(128, 128, 2), num_classes=4)
    dummy_input = np.random.uniform(0.0, 1.0, size=(2, 128, 128, 2)).astype(np.float32)
    output = model(dummy_input)

    assert output.shape == (2, 128, 128, 4)
    # Evidence must be strictly positive (via softplus + 1e-6)
    assert np.all(output.numpy() > 0.0)


def test_tiny_inpainter_shapes():
    """Verify Tiny Inpainter produces single-channel intensity map in [0, 1]."""
    inpainter = build_tiny_inpainter(input_shape=(128, 128, 1))
    dummy_flair = np.random.uniform(0.0, 1.0, size=(2, 128, 128, 1)).astype(np.float32)
    output = inpainter(dummy_flair)

    assert output.shape == (2, 128, 128, 1)
    assert np.all(output.numpy() >= 0.0)
    assert np.all(output.numpy() <= 1.0)
