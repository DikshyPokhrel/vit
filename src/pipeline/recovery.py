"""
Modality Recovery and Full Pipeline Orchestration for FailSafeAI:
- Heuristic Synthesis (Baseline proxy: FLAIR^2)
- Deep Inpainting Synthesis (via Tiny U-Net Inpainter)
- End-to-End Detect-Reject-Recover Pipeline
"""

import numpy as np
from .uncertainty import compute_normalized_entropy
from .safety_gate import ThresholdSafetyGate


def heuristic_modality_synthesis(flair_channel):
    """
    Simple heuristic baseline: non-linear polynomial mapping (FLAIR^2).
    Captures hyperintense core features as a baseline proxy.
    """
    proxy = np.square(flair_channel)
    max_val = np.max(proxy)
    if max_val > 0:
        proxy = proxy / max_val
    return proxy


def inpainter_modality_synthesis(inpainter_model, flair_channel):
    """
    Deep learned synthesis using the lightweight U-Net Inpainter.
    Input: (H, W) or (1, H, W, 1) FLAIR
    Returns: (H, W) synthesized T1ce channel in [0, 1]
    """
    if len(flair_channel.shape) == 2:
        inp = flair_channel[np.newaxis, :, :, np.newaxis]
    elif len(flair_channel.shape) == 3:
        inp = flair_channel[np.newaxis, :, :]
    else:
        inp = flair_channel

    pred = inpainter_model.predict(inp, verbose=0)
    return np.squeeze(pred)


def run_detect_reject_recover(
    segmentation_model,
    mri_input,
    safety_gate=None,
    inpainter_model=None,
    use_deep_recovery=True,
):
    """
    Full end-to-end Detect-Reject-Recover evaluation for a single sample.
    
    Args:
        segmentation_model: Trained U-Net model
        mri_input: np.ndarray of shape (1, 128, 128, 2) [FLAIR, T1ce]
        safety_gate: ThresholdSafetyGate or LearnedMLPGate instance
        inpainter_model: Optional Tiny Inpainter model
        use_deep_recovery: bool, whether to use inpainter or heuristic
        
    Returns:
        dict: {
            'initial_pred': np.ndarray,
            'initial_uncertainty': float,
            'gate_decision': str,
            'was_rejected': bool,
            'final_pred': np.ndarray,
            'recovery_applied': bool
        }
    """
    if safety_gate is None:
        safety_gate = ThresholdSafetyGate(uncertainty_threshold=0.25)

    # 1. Forward Pass
    initial_probs = segmentation_model.predict(mri_input, verbose=0)[0]
    initial_mask = np.argmax(initial_probs, axis=-1)

    # 2. Uncertainty & Gate Evaluation
    decision, mean_unc, safe_to_automate = safety_gate.evaluate(initial_probs)
    was_rejected = not safe_to_automate

    final_mask = initial_mask
    recovery_applied = False

    # 3. Recovery if Rejected
    if was_rejected:
        recovery_applied = True
        recovered_input = np.copy(mri_input)
        flair_slice = mri_input[0, :, :, 0]

        if use_deep_recovery and inpainter_model is not None:
            synth_t1ce = inpainter_modality_synthesis(inpainter_model, flair_slice)
        else:
            synth_t1ce = heuristic_modality_synthesis(flair_slice)

        recovered_input[0, :, :, 1] = synth_t1ce
        recovered_probs = segmentation_model.predict(recovered_input, verbose=0)[0]
        final_mask = np.argmax(recovered_probs, axis=-1)

    return {
        "initial_pred": initial_mask,
        "initial_uncertainty": mean_unc,
        "gate_decision": decision,
        "was_rejected": was_rejected,
        "final_pred": final_mask,
        "recovery_applied": recovery_applied,
    }
