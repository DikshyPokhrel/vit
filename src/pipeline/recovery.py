"""
FailSafeAI - Modality Recovery Pipeline
Reconstructs missing MRI sequences (e.g. T1ce contrast) using trained conditional U-Net inpainters.
"""

import os
import torch
from src.models.inpainter import TinyInpainter2D


def load_default_inpainter(device="cpu", checkpoint_dir=None):
    """
    Attempts to load the trained TinyInpainter2D weights from checkpoints/ or results/.
    Returns (model, bool_has_trained_weights).
    """
    candidate_paths = []
    if checkpoint_dir:
        candidate_paths.append(os.path.join(checkpoint_dir, "tiny_inpainter_checkpoint.pt"))
    
    # Root relative paths
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    candidate_paths.append(os.path.join(root_dir, "checkpoints", "tiny_inpainter_checkpoint.pt"))
    candidate_paths.append(os.path.join(root_dir, "results", "tiny_inpainter_checkpoint.pt"))

    inpainter = TinyInpainter2D(in_channels=1, out_channels=1).to(device)
    for p in candidate_paths:
        if os.path.isfile(p):
            inpainter.load_state_dict(torch.load(p, map_location=device))
            inpainter.eval()
            return inpainter, True

    return inpainter, False


def recover_missing_t1ce(flair_tensor, inpainter_model=None, device="cpu"):
    """
    Reconstructs missing T1ce contrast sequence given available FLAIR slice.
    
    Args:
        flair_tensor: (B, 1, H, W) or (1, H, W) FLAIR tensor.
        inpainter_model: Optional trained TinyInpainter2D instance.
    Returns:
        synth_t1ce: (B, 1, H, W) synthesized T1ce image.
        recovery_method_name: str
    """
    if flair_tensor.ndim == 3:
        flair_tensor = flair_tensor.unsqueeze(0)
    flair_tensor = flair_tensor.to(device)

    if inpainter_model is None:
        loaded_model, has_weights = load_default_inpainter(device=device)
        if has_weights:
            inpainter_model = loaded_model
            method = "Trained Deep Inpainter (U-Net)"
        else:
            method = "Heuristic Baseline (FLAIR^1.5)"
    else:
        method = "Trained Deep Inpainter (U-Net)"

    if inpainter_model is not None and method.startswith("Trained"):
        inpainter_model.eval()
        with torch.no_grad():
            synth_t1ce = inpainter_model(flair_tensor)
    else:
        synth_t1ce = flair_tensor ** 1.5

    return synth_t1ce, method
