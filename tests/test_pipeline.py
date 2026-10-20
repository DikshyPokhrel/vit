"""
Unit and Integration Tests for FailSafeAI Pipeline
Verifies:
- Shannon Predictive Entropy bounds
- Two-Stage Safety Gate (Sensor drop detection + Foreground entropy escalation)
- Modality Recovery via TinyInpainter2D
"""

import numpy as np
import torch
from src.pipeline.uncertainty import compute_entropy_torch, compute_normalized_entropy_torch
from src.pipeline.safety_gate import MultiSignalClinicalSafetyGate, run_pipeline_step
from src.pipeline.recovery import load_default_inpainter, recover_missing_t1ce
from src.models.unet import UNet2D


def test_predictive_entropy_bounds():
    """Entropy must be 0 for one-hot and max ln(K) for uniform distribution."""
    # 1. Confident one-hot prediction: [1.0, 0.0, 0.0, 0.0]
    one_hot = torch.tensor([[[[1.0]], [[0.0]], [[0.0]], [[0.0]]]])  # (1, 4, 1, 1)
    h_min = compute_entropy_torch(one_hot)
    np.testing.assert_allclose(h_min.numpy(), 0.0, atol=1e-5)

    # 2. Maximum uncertainty (uniform): [0.25, 0.25, 0.25, 0.25]
    uniform = torch.full((1, 4, 1, 1), 0.25)
    h_max = compute_normalized_entropy_torch(uniform, num_classes=4)
    np.testing.assert_allclose(h_max.numpy(), 1.0, atol=1e-5)


def test_multi_signal_safety_gate_sensor_drop():
    """Gate must reject an input with zeroed out/flat sensor channel."""
    gate = MultiSignalClinicalSafetyGate(min_channel_activity=0.02)

    # Clean input (both channels have signal variance)
    img_clean = torch.randn(1, 2, 64, 64)
    probs_clean = torch.full((1, 4, 64, 64), 0.25)
    probs_clean[:, 0, :, :] = 0.90
    probs_clean[:, 1:, :, :] = 0.10 / 3.0
    res_clean = gate.evaluate(img_clean, probs_clean)
    assert res_clean["sensor_failure_detected"] is False

    # Corrupted input (Channel 1 zeroed out / sensor drop)
    img_corrupt = img_clean.clone()
    img_corrupt[:, 1, :, :] = 0.0  # std is 0.0
    res_corrupt = gate.evaluate(img_corrupt, probs_clean)
    assert res_corrupt["safe_to_automate"] is False
    assert res_corrupt["sensor_failure_detected"] is True
    assert res_corrupt["missing_channel_index"] == 1


def test_multi_signal_safety_gate_high_uncertainty():
    """Gate must reject an active scan if foreground entropy exceeds threshold."""
    gate = MultiSignalClinicalSafetyGate(
        min_channel_activity=0.02, foreground_entropy_threshold=0.50
    )

    img_active = torch.randn(1, 2, 64, 64)
    # High entropy on predicted foreground
    probs_ambiguous = torch.zeros(1, 4, 64, 64)
    probs_ambiguous[:, 0, :, :] = 0.10
    probs_ambiguous[:, 1, :, :] = 0.30
    probs_ambiguous[:, 2, :, :] = 0.30
    probs_ambiguous[:, 3, :, :] = 0.30  # Foreground classes highly uncertain

    res = gate.evaluate(img_active, probs_ambiguous)
    assert res["safe_to_automate"] is False
    assert res["reason"] == "High Uncertainty"


def test_recovery_function_execution():
    """Verify recovery synthesis produces valid 2-channel tensor."""
    flair = torch.rand(1, 1, 64, 64)
    synth_t1ce, method = recover_missing_t1ce(flair)
    assert synth_t1ce.shape == (1, 1, 64, 64)
    assert torch.all(synth_t1ce >= 0.0) and torch.all(synth_t1ce <= 1.0)
    assert isinstance(method, str)
