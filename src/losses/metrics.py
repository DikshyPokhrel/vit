"""
Segmentation Metrics for FailSafeAI:
- Dice Coefficient (TensorFlow & NumPy implementations)
- Correct 95th Percentile Hausdorff Distance (HD95)
- BraTS Per-Region Clinical Metrics: Whole Tumor (WT), Tumor Core (TC), Enhancing Tumor (ET)
"""

import numpy as np
import tensorflow as tf
from scipy.spatial.distance import cdist


def dice_coef_tf(y_true, y_pred, smooth=1e-6):
    """
    Computes overall multi-class Dice coefficient in TensorFlow.
    Expected shapes: (B, H, W, C)
    """
    y_true_f = tf.cast(tf.reshape(y_true, [-1, tf.shape(y_true)[-1]]), tf.float32)
    y_pred_f = tf.cast(tf.reshape(y_pred, [-1, tf.shape(y_pred)[-1]]), tf.float32)

    intersection = tf.reduce_sum(y_true_f * y_pred_f, axis=0)
    union = tf.reduce_sum(y_true_f, axis=0) + tf.reduce_sum(y_pred_f, axis=0)
    dice_per_class = (2.0 * intersection + smooth) / (union + smooth)

    return tf.reduce_mean(dice_per_class)


def dice_coef_tumor_only_tf(y_true, y_pred, smooth=1e-6):
    """
    Computes Dice coefficient across foreground tumor classes only (1, 2, 3),
    excluding background (class 0) to avoid artificial metric inflation.
    """
    y_true_f = tf.cast(y_true, tf.float32)
    y_pred_f = tf.cast(y_pred, tf.float32)

    intersection = tf.reduce_sum(y_true_f[:, :, :, 1:] * y_pred_f[:, :, :, 1:], axis=[0, 1, 2])
    union = tf.reduce_sum(y_true_f[:, :, :, 1:], axis=[0, 1, 2]) + tf.reduce_sum(
        y_pred_f[:, :, :, 1:], axis=[0, 1, 2]
    )
    dice_foreground = (2.0 * intersection + smooth) / (union + smooth)

    return tf.reduce_mean(dice_foreground)


def fast_dice_np(y_true, y_pred, smooth=1e-6):
    """
    NumPy-based binary or multi-class Dice calculation.
    """
    intersection = np.sum(y_true * y_pred)
    total = np.sum(y_true) + np.sum(y_pred)
    if total == 0:
        return 1.0  # Perfect agreement on empty mask
    return float((2.0 * intersection + smooth) / (total + smooth))


def correct_hd95(u, v, percentile=95):
    """
    Calculates the true 95th percentile symmetric Hausdorff Distance (HD95).
    
    Fixed implementation of BUG-003:
    The original notebook computed max(directed_hausdorff), which is HD100.
    This function computes the genuine 95th percentile of surface distances.
    
    Args:
        u: 2D binary numpy array (Ground Truth)
        v: 2D binary numpy array (Prediction)
        percentile: float, default 95
        
    Returns:
        float: HD95 distance in pixels (lower is better; 0.0 is perfect)
    """
    u_pts = np.argwhere(u > 0)
    v_pts = np.argwhere(v > 0)

    # Edge cases
    if len(u_pts) == 0 and len(v_pts) == 0:
        return 0.0  # Both empty: perfect match
    if len(u_pts) == 0 or len(v_pts) == 0:
        return 50.0  # High penalty for completely missing or hallucinating

    # Pairwise Euclidean distances
    dist_matrix = cdist(u_pts.astype(float), v_pts.astype(float))

    # Minimum distance from each point in u to v, and v to u
    dist_u_to_v = np.min(dist_matrix, axis=1)
    dist_v_to_u = np.min(dist_matrix, axis=0)

    # Symmetric distance distribution
    all_distances = np.concatenate([dist_u_to_v, dist_v_to_u])
    return float(np.percentile(all_distances, percentile))


def get_per_region_metrics(y_true, y_pred):
    """
    Computes clinical BraTS evaluation metrics:
    - Whole Tumor (WT): Classes 1, 2, 3 (Necrotic + Edema + Enhancing)
    - Tumor Core (TC): Classes 1, 3 (Necrotic + Enhancing)
    - Enhancing Tumor (ET): Class 3 only
    
    Args:
        y_true: 2D integer class array or (H, W)
        y_pred: 2D integer class array or (H, W)
        
    Returns:
        dict: {'WT_Dice': ..., 'WT_HD95': ..., 'TC_Dice': ..., 'TC_HD95': ..., 'ET_Dice': ..., 'ET_HD95': ...}
    """
    wt_t = (y_true > 0).astype(bool)
    wt_p = (y_pred > 0).astype(bool)

    tc_t = ((y_true == 1) | (y_true == 3)).astype(bool)
    tc_p = ((y_pred == 1) | (y_pred == 3)).astype(bool)

    et_t = (y_true == 3).astype(bool)
    et_p = (y_pred == 3).astype(bool)

    regions = [("WT", wt_t, wt_p), ("TC", tc_t, tc_p), ("ET", et_t, et_p)]
    metrics = {}

    for name, yt, yp in regions:
        metrics[f"{name}_Dice"] = fast_dice_np(yt, yp)
        metrics[f"{name}_HD95"] = correct_hd95(yt, yp, percentile=95)

    return metrics
