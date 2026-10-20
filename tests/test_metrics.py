"""
Unit Tests for Losses and Clinical Metrics (Dice & HD95)
Verifies:
- Binary and Multi-Class Dice computation
- Exact 95th Percentile Hausdorff Distance (HD95) edge cases
- BraTS Composite Regions (WT, TC, ET)
- Combined Loss (CrossEntropy + Dice) and backpropagation
"""

import numpy as np
import torch
from src.metrics import fast_dice_np, correct_hd95, get_brats_clinical_metrics
from src.losses import DiceLoss, CombinedLoss


def test_dice_identical_masks():
    """Identical masks must yield a Dice of 1.0."""
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[40:80, 40:80] = 1
    dice = fast_dice_np(mask, mask)
    np.testing.assert_approx_equal(dice, 1.0, significant=4)


def test_dice_disjoint_masks():
    """Completely non-overlapping masks must yield a Dice near 0.0."""
    mask1 = np.zeros((128, 128), dtype=np.uint8)
    mask2 = np.zeros((128, 128), dtype=np.uint8)
    mask1[10:30, 10:30] = 1
    mask2[70:90, 70:90] = 1
    dice = fast_dice_np(mask1, mask2)
    assert dice < 1e-4


def test_hd95_identical_masks():
    """HD95 of identical masks must be 0.0 distance."""
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[50:70, 50:70] = 1
    hd = correct_hd95(mask, mask, percentile=95)
    assert hd == 0.0


def test_hd95_empty_mask_handling():
    """Empty mask must return penalty distance without crashing."""
    empty = np.zeros((128, 128), dtype=np.uint8)
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[50:60, 50:60] = 1

    # One empty
    hd_penalty = correct_hd95(empty, mask, percentile=95)
    assert hd_penalty == 50.0

    # Both empty
    hd_both_empty = correct_hd95(empty, empty, percentile=95)
    assert hd_both_empty == 0.0


def test_per_region_metrics():
    """Verify BraTS WT, TC, ET composite region extraction."""
    gt = np.zeros((128, 128), dtype=np.uint8)
    pred = np.zeros((128, 128), dtype=np.uint8)

    # Class 3 = Enhancing Tumor (belongs to WT, TC, ET)
    gt[50:60, 50:60] = 3
    pred[50:60, 50:60] = 3

    metrics = get_brats_clinical_metrics(gt, pred)
    assert "WT_Dice" in metrics
    assert "TC_Dice" in metrics
    assert "ET_Dice" in metrics
    assert metrics["ET_Dice"] > 0.99
    assert metrics["WT_Dice"] > 0.99
    assert metrics["TC_Dice"] > 0.99


def test_combined_loss_backward():
    """Verify gradient computation and backward pass through Combined Loss."""
    criterion = CombinedLoss(dice_weight=0.5, ce_weight=0.5)
    logits = torch.randn(2, 4, 32, 32, requires_grad=True)
    target_idx = torch.randint(0, 4, (2, 32, 32))
    target_onehot = torch.nn.functional.one_hot(target_idx, num_classes=4).permute(0, 3, 1, 2).float()

    loss = criterion(logits, target_idx, target_onehot)
    assert loss.item() > 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.all(torch.isfinite(logits.grad))
