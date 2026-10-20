"""
Unit Tests for Safety Gate and Recovery Pipeline
"""

import numpy as np
from src.pipeline.uncertainty import compute_entropy_uncertainty, compute_normalized_entropy
from src.pipeline.safety_gate import ThresholdSafetyGate
from src.pipeline.recovery import heuristic_modality_synthesis


def test_predictive_entropy_bounds():
    """Entropy must be 0 for one-hot and max ln(K) for uniform distribution."""
    # 1. Confident one-hot prediction: [1.0, 0.0, 0.0, 0.0]
    one_hot = np.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
    h_min = compute_entropy_uncertainty(one_hot)
    np.testing.assert_allclose(h_min, 0.0, atol=1e-5)

    # 2. Maximum uncertainty (uniform): [0.25, 0.25, 0.25, 0.25]
    uniform = np.array([[[0.25, 0.25, 0.25, 0.25]]], dtype=np.float32)
    h_max = compute_normalized_entropy(uniform, num_classes=4)
    np.testing.assert_allclose(h_max, 1.0, atol=1e-5)


def test_threshold_safety_gate():
    """Gate must accept confident scans and reject highly uncertain scans."""
    gate = ThresholdSafetyGate(uncertainty_threshold=0.20)

    # Confident scan -> Accept
    confident_probs = np.zeros((10, 10, 4), dtype=np.float32)
    confident_probs[:, :, 0] = 0.95
    confident_probs[:, :, 1:] = 0.05 / 3.0
    _, _, safe_clean = gate.evaluate(confident_probs)
    assert safe_clean is True

    # Uncertain scan -> Reject
    uncertain_probs = np.full((10, 10, 4), 0.25, dtype=np.float32)
    _, _, safe_corrupt = gate.evaluate(uncertain_probs)
    assert safe_corrupt is False


def test_heuristic_recovery():
    """Heuristic recovery must preserve spatial dimensions and stay in [0, 1]."""
    flair = np.random.uniform(0.0, 1.0, size=(128, 128))
    synth_t1ce = heuristic_modality_synthesis(flair)

    assert synth_t1ce.shape == (128, 128)
    assert np.all(synth_t1ce >= 0.0)
    assert np.all(synth_t1ce <= 1.0)
