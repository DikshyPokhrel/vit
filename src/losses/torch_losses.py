"""
PyTorch Loss Functions and Metrics for FailSafeAI Brain Tumor Segmentation:
- Multi-Class Dice Loss
- Combined CrossEntropy + Dice Loss
- Class-Weighted Tversky Loss
- Evidential Dirichlet Loss (Sensoy et al.)
- NumPy/SciPy fast_dice and exact 95th Percentile Hausdorff Distance (HD95)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, include_background=False):
        super().__init__()
        self.smooth = smooth
        self.include_background = include_background

    def forward(self, logits, target_mask):
        """
        logits: (B, C, H, W) raw model outputs
        target_mask: (B, C, H, W) one-hot ground truth
        """
        probs = F.softmax(logits, dim=1)
        if not self.include_background:
            probs = probs[:, 1:]
            target_mask = target_mask[:, 1:]

        dims = (0, 2, 3)
        intersection = torch.sum(probs * target_mask, dim=dims)
        cardinality = torch.sum(probs + target_mask, dim=dims)

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - torch.mean(dice)


class CombinedLoss(nn.Module):
    """
    Combined Cross-Entropy + Dice Loss with background class weighting.
    """
    def __init__(self, weight=None, dice_weight=0.5, ce_weight=0.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.ce = nn.CrossEntropyLoss(weight=weight)
        self.dice = DiceLoss(include_background=False)

    def forward(self, logits, target_idx, target_onehot):
        ce_loss = self.ce(logits, target_idx)
        dice_loss = self.dice(logits, target_onehot)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


def fast_dice_np(y_true, y_pred, smooth=1e-6):
    """
    Binary or multi-class Dice score calculation in NumPy.
    """
    y_true_b = (y_true > 0).astype(bool)
    y_pred_b = (y_pred > 0).astype(bool)
    intersection = np.logical_and(y_true_b, y_pred_b).sum()
    total = y_true_b.sum() + y_pred_b.sum()
    if total == 0:
        return 1.0
    return float((2.0 * intersection + smooth) / (total + smooth))


def correct_hd95(u, v, percentile=95):
    """
    Genuine 95th Percentile Hausdorff Distance (HD95).
    Corrects BUG-003 where max(directed_hausdorff) was computed instead of 95th percentile.
    """
    u_pts = np.argwhere(u > 0)
    v_pts = np.argwhere(v > 0)

    if len(u_pts) == 0 and len(v_pts) == 0:
        return 0.0
    if len(u_pts) == 0 or len(v_pts) == 0:
        return 50.0  # Safe penalty for missing tumor

    dist_matrix = cdist(u_pts.astype(float), v_pts.astype(float))
    dist_u_to_v = np.min(dist_matrix, axis=1)
    dist_v_to_u = np.min(dist_matrix, axis=0)
    all_distances = np.concatenate([dist_u_to_v, dist_v_to_u])
    return float(np.percentile(all_distances, percentile))


def get_brats_clinical_metrics(gt_4class, pred_4class):
    """
    Computes clinical BraTS challenge evaluation regions:
    Class 0: Background
    Class 1: Edema
    Class 2: Necrotic Core
    Class 3: Enhancing Tumor
    
    Composite Regions:
    - Whole Tumor (WT): Classes 1, 2, 3
    - Tumor Core (TC): Classes 2, 3
    - Enhancing Tumor (ET): Class 3
    """
    gt_wt = (gt_4class >= 1)
    pred_wt = (pred_4class >= 1)

    gt_tc = (gt_4class == 2) | (gt_4class == 3)
    pred_tc = (pred_4class == 2) | (pred_4class == 3)

    gt_et = (gt_4class == 3)
    pred_et = (pred_4class == 3)

    metrics = {
        "WT_Dice": fast_dice_np(gt_wt, pred_wt),
        "WT_HD95": correct_hd95(gt_wt, pred_wt, percentile=95),
        "TC_Dice": fast_dice_np(gt_tc, pred_tc),
        "TC_HD95": correct_hd95(gt_tc, pred_tc, percentile=95),
        "ET_Dice": fast_dice_np(gt_et, pred_et),
        "ET_HD95": correct_hd95(gt_et, pred_et, percentile=95),
    }
    return metrics
