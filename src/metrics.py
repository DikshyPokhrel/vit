"""
FailSafeAI - Clinical Segmentation Metrics
- fast_dice_np: Fast NumPy Dice coefficient
- correct_hd95: Genuine 95th Percentile Hausdorff Distance (HD95)
- get_brats_clinical_metrics: Standard BraTS challenge evaluation regions (WT, TC, ET)
"""

import numpy as np
from scipy.spatial.distance import cdist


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
    Evaluates boundary delineation quality robust to outlier noise.
    
    Args:
        u: Ground truth binary mask (H, W)
        v: Predicted binary mask (H, W)
        percentile: Distance percentile (default 95)
    Returns:
        HD95 distance in pixel units.
    """
    u_pts = np.argwhere(u > 0)
    v_pts = np.argwhere(v > 0)

    if len(u_pts) == 0 and len(v_pts) == 0:
        return 0.0
    if len(u_pts) == 0 or len(v_pts) == 0:
        return 50.0  # Penalty for missing or false-positive tumor

    dist_matrix = cdist(u_pts.astype(float), v_pts.astype(float))
    dist_u_to_v = np.min(dist_matrix, axis=1)
    dist_v_to_u = np.min(dist_matrix, axis=0)
    all_distances = np.concatenate([dist_u_to_v, dist_v_to_u])
    return float(np.percentile(all_distances, percentile))


def get_brats_clinical_metrics(gt_4class, pred_4class):
    """
    Computes clinical BraTS challenge evaluation regions:
    Class 0: Background
    Class 1: Edema (ED)
    Class 2: Necrotic / Non-Enhancing Core (NET)
    Class 3: Enhancing Tumor (ET)
    
    Composite Evaluation Regions:
    - Whole Tumor (WT): Classes 1, 2, 3 (all tumor tissue)
    - Tumor Core (TC): Classes 2, 3 (necrotic + enhancing)
    - Enhancing Tumor (ET): Class 3
    """
    # 1. Whole Tumor (WT)
    gt_wt = (gt_4class >= 1).astype(np.uint8)
    pred_wt = (pred_4class >= 1).astype(np.uint8)
    wt_dice = fast_dice_np(gt_wt, pred_wt)
    wt_hd95 = correct_hd95(gt_wt, pred_wt)

    # 2. Tumor Core (TC)
    gt_tc = np.isin(gt_4class, [2, 3]).astype(np.uint8)
    pred_tc = np.isin(pred_4class, [2, 3]).astype(np.uint8)
    tc_dice = fast_dice_np(gt_tc, pred_tc)
    tc_hd95 = correct_hd95(gt_tc, pred_tc)

    # 3. Enhancing Tumor (ET)
    gt_et = (gt_4class == 3).astype(np.uint8)
    pred_et = (pred_4class == 3).astype(np.uint8)
    et_dice = fast_dice_np(gt_et, pred_et)
    et_hd95 = correct_hd95(gt_et, pred_et)

    return {
        "WT_Dice": wt_dice,
        "WT_HD95": wt_hd95,
        "TC_Dice": tc_dice,
        "TC_HD95": tc_hd95,
        "ET_Dice": et_dice,
        "ET_HD95": et_hd95,
    }
