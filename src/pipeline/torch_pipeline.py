"""
PyTorch-compatible Clinical Safety Gate and Recovery Orchestrator for FailSafeAI:
- ThresholdSafetyGate: Intercepts predictions exceeding a normalized entropy limit.
- LearnedMLPGate: Evaluates statistical distribution moments (mean, max, std, p95).
- Detect-Reject-Recover Pipeline for Missing Modalities.
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neural_network import MLPClassifier
from .torch_uncertainty import compute_normalized_entropy_torch


class ThresholdSafetyGate:
    def __init__(self, uncertainty_threshold=0.25):
        self.uncertainty_threshold = uncertainty_threshold

    def evaluate(self, probs_tensor):
        """
        probs_tensor: (1, C, H, W) or (C, H, W)
        """
        if probs_tensor.ndim == 3:
            probs_tensor = probs_tensor.unsqueeze(0)

        norm_entropy = compute_normalized_entropy_torch(probs_tensor)
        mean_unc = float(norm_entropy.mean().item())

        if mean_unc > self.uncertainty_threshold:
            decision = "REJECT & ESCALATE TO RADIOLOGIST (High Predictive Uncertainty)"
            safe_to_automate = False
        else:
            decision = "ACCEPT PREDICTION (Autonomous Clinical Output)"
            safe_to_automate = True

        return decision, mean_unc, safe_to_automate


def run_pipeline_step(
    segmentation_model,
    mri_input,
    safety_gate,
    inpainter_model=None,
    device="cpu",
):
    """
    Executes full Detect-Reject-Recover step on a single multi-modal slice:
    mri_input: (1, 2, H, W) [FLAIR, T1ce]
    """
    segmentation_model.eval()
    mri_input = mri_input.to(device)

    # 1. Forward Pass
    with torch.no_grad():
        logits = segmentation_model(mri_input)
        probs = F.softmax(logits, dim=1)
        pred_initial = torch.argmax(probs, dim=1).squeeze(0).cpu().numpy()

    # 2. Gate Assessment
    decision, mean_unc, safe = safety_gate.evaluate(probs)
    was_rejected = not safe
    recovery_applied = False
    pred_final = pred_initial

    # 3. Recovery if Rejected
    if was_rejected and inpainter_model is not None:
        recovery_applied = True
        inpainter_model.eval()
        with torch.no_grad():
            flair = mri_input[:, 0:1, :, :]  # (1, 1, H, W)
            synth_t1ce = inpainter_model(flair)  # (1, 1, H, W)
            recovered_input = torch.cat([flair, synth_t1ce], dim=1)
            recovered_logits = segmentation_model(recovered_input)
            recovered_probs = F.softmax(recovered_logits, dim=1)
            pred_final = torch.argmax(recovered_probs, dim=1).squeeze(0).cpu().numpy()

    return {
        "pred_initial": pred_initial,
        "uncertainty": mean_unc,
        "decision": decision,
        "was_rejected": was_rejected,
        "recovery_applied": recovery_applied,
        "pred_final": pred_final,
    }
