"""
PyTorch-compatible Uncertainty Quantification and Calibration for FailSafeAI:
- Shannon Entropy for Softmax probabilities
- Normalized Predictive Entropy [0.0, 1.0]
- Monte Carlo (MC) Dropout for Epistemic Model Variance
- Dirichlet Vacuity for Evidential U-Net models
"""

import numpy as np
import torch
import torch.nn.functional as F


def compute_entropy_torch(probs, epsilon=1e-7):
    """
    Computes Shannon entropy across class dimension:
    H(p) = - sum_k p_k * log(p_k)
    probs: (B, C, H, W)
    Returns: (B, H, W) entropy map
    """
    log_probs = torch.log(probs + epsilon)
    entropy = -torch.sum(probs * log_probs, dim=1)
    return entropy


def compute_normalized_entropy_torch(probs, num_classes=4, epsilon=1e-7):
    """
    Normalized entropy bounded in [0.0, 1.0].
    """
    entropy = compute_entropy_torch(probs, epsilon=epsilon)
    max_entropy = np.log(num_classes)
    return entropy / max_entropy


def get_mc_dropout_uncertainty_torch(model, x, num_passes=5):
    """
    Computes epistemic model uncertainty via Monte Carlo Dropout forward passes.
    Enables dropout during inference by setting module to train mode for drop layers.
    x: (B, C, H, W)
    Returns:
        mean_probs: (B, C, H, W) averaged softmax probability
        epistemic_variance: (B, H, W) predictive variance across passes
    """
    model.eval()
    # Explicitly activate dropout layers
    for m in model.modules():
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d)):
            m.train()

    preds = []
    with torch.no_grad():
        for _ in range(num_passes):
            logits = model(x)
            probs = F.softmax(logits, dim=1)
            preds.append(probs)

    preds_t = torch.stack(preds, dim=0)  # (passes, B, C, H, W)
    mean_probs = torch.mean(preds_t, dim=0)  # (B, C, H, W)
    variance = torch.var(preds_t, dim=0)     # (B, C, H, W)
    epistemic_variance = torch.mean(variance, dim=1)  # (B, H, W)

    return mean_probs, epistemic_variance


def compute_evidential_vacuity_torch(evidence, num_classes=4):
    """
    Calculates Subjective Logic Dirichlet Vacuity:
    u = K / S, where S = sum_k alpha_k and alpha_k = evidence_k + 1.
    evidence: (B, C, H, W) non-negative tensor
    Returns: (B, H, W)
    """
    alpha = evidence + 1.0
    s = torch.sum(alpha, dim=1)  # (B, H, W)
    vacuity = float(num_classes) / s
    return vacuity
