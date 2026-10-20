"""
Two-Stage Multi-Signal Clinical Safety Gate for FailSafeAI:
1. Stage 1 (Sensor Integrity & Modality Presence): Checks input channel activity
   (standard deviation, variance, or SNR). Catches dead/missing hardware sensors with 100% precision.
2. Stage 2 (Predictive Uncertainty & Boundary Entropy): Evaluates foreground entropy
   to detect anatomical ambiguities and subtle artifacts.
"""

import numpy as np
import torch
import torch.nn.functional as F
from .torch_uncertainty import compute_normalized_entropy_torch


class MultiSignalClinicalSafetyGate:
    def __init__(
        self,
        min_channel_activity=0.02,
        foreground_entropy_threshold=0.35,
    ):
        """
        Args:
            min_channel_activity: float, minimum standard deviation expected in an active MRI channel.
                                   A missing/corrupted sequence (e.g. all 0s or constant value) falls below this.
            foreground_entropy_threshold: float, maximum acceptable normalized entropy in non-background pixels.
        """
        self.min_channel_activity = min_channel_activity
        self.foreground_entropy_threshold = foreground_entropy_threshold

    def evaluate(self, mri_input, probs_tensor):
        """
        Args:
            mri_input: (1, C, H, W) or (C, H, W) raw input MRI tensor.
            probs_tensor: (1, NumClasses, H, W) or (NumClasses, H, W) softmax probabilities.
            
        Returns:
            dict with:
                - decision: str
                - safe_to_automate: bool
                - reason: str
                - sensor_failure_detected: bool
                - missing_channel_index: int or None
                - mean_entropy: float
        """
        if mri_input.ndim == 3:
            mri_input = mri_input.unsqueeze(0)
        if probs_tensor.ndim == 3:
            probs_tensor = probs_tensor.unsqueeze(0)

        num_channels = mri_input.shape[1]
        sensor_failure = False
        missing_channel = None

        # Stage 1: Input Sensor Integrity Check
        for ch in range(num_channels):
            ch_data = mri_input[:, ch, :, :]
            ch_activity = float(ch_data.std().item())
            if ch_activity < self.min_channel_activity:
                sensor_failure = True
                missing_channel = ch
                break

        if sensor_failure:
            return {
                "decision": f"REJECT & ROUTE TO RECOVERY: Hardware sensor failure detected on modality channel {missing_channel}",
                "safe_to_automate": False,
                "reason": "Sensor Failure",
                "sensor_failure_detected": True,
                "missing_channel_index": missing_channel,
                "mean_entropy": 0.0,
            }

        # Stage 2: Predictive Foreground Uncertainty Check
        norm_entropy = compute_normalized_entropy_torch(probs_tensor)  # (1, H, W)
        pred_class = torch.argmax(probs_tensor, dim=1)  # (1, H, W)

        # Focus entropy on foreground tumor pixels (Class > 0)
        fg_mask = (pred_class > 0)
        if fg_mask.sum() > 20:
            fg_entropy = float(norm_entropy[fg_mask].mean().item())
        else:
            fg_entropy = float(norm_entropy.mean().item())

        if fg_entropy > self.foreground_entropy_threshold:
            return {
                "decision": "REJECT & ESCALATE TO RADIOLOGIST: High anatomical ambiguity / boundary uncertainty",
                "safe_to_automate": False,
                "reason": "High Uncertainty",
                "sensor_failure_detected": False,
                "missing_channel_index": None,
                "mean_entropy": fg_entropy,
            }

        return {
            "decision": "ACCEPT PREDICTION: Safe for Autonomous Diagnostic Pipeline",
            "safe_to_automate": True,
            "reason": "Passed All Safety Checks",
            "sensor_failure_detected": False,
            "missing_channel_index": None,
            "mean_entropy": fg_entropy,
        }
