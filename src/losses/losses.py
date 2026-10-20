"""
Loss Functions for FailSafeAI Brain Tumor Segmentation:
- Strictly Weighted Dice Loss
- Focal Loss with Foreground Prioritization
- Combined Dice-Focal Loss
- Class-Specific Asymmetric Tversky Loss (for precision/recall calibration)
- Evidential Deep Learning (EDL) Loss with Dirichlet KL Divergence
"""

import tensorflow as tf

# Standard weights to counteract the severe class imbalance:
# Background: 1.0, Necrotic/Core: 200.0, Edema: 50.0, Enhancing: 400.0
CLASS_WEIGHTS_RAW = tf.constant([1.0, 200.0, 50.0, 400.0], dtype=tf.float32)
NORMALIZED_WEIGHTS = CLASS_WEIGHTS_RAW / tf.reduce_sum(CLASS_WEIGHTS_RAW)


def strict_weighted_dice_loss(y_true, y_pred, smooth=1e-6):
    """
    Computes per-class Dice loss multiplied by normalized class weights.
    Avoids gradient explosion while guaranteeing minority tumor representation.
    """
    y_true_f = tf.cast(y_true, tf.float32)
    y_pred_f = tf.cast(y_pred, tf.float32)

    # Calculate Intersection & Union per class across batch and spatial dimensions
    intersection = tf.reduce_sum(y_true_f * y_pred_f, axis=[0, 1, 2])
    union = tf.reduce_sum(y_true_f, axis=[0, 1, 2]) + tf.reduce_sum(y_pred_f, axis=[0, 1, 2])

    dice_per_class = (2.0 * intersection + smooth) / (union + smooth)
    loss_per_class = 1.0 - dice_per_class

    return tf.reduce_sum(loss_per_class * NORMALIZED_WEIGHTS)


def focal_loss(y_true, y_pred, alpha=0.75, gamma=2.0, epsilon=1e-8):
    """
    Multi-class Focal Loss.
    gamma=2.0 focuses on hard edge pixels.
    alpha=0.75 prioritizes foreground tumor pixels over healthy brain.
    """
    y_true_f = tf.cast(y_true, tf.float32)
    y_pred_f = tf.clip_by_value(tf.cast(y_pred, tf.float32), epsilon, 1.0 - epsilon)

    ce = -y_true_f * tf.math.log(y_pred_f)
    p_t = tf.reduce_sum(y_true_f * y_pred_f, axis=-1, keepdims=True)
    focal_weight = tf.pow(1.0 - p_t, gamma)

    alpha_weight_map = (
        y_true_f[:, :, :, 0:1] * (1.0 - alpha)
        + tf.reduce_sum(y_true_f[:, :, :, 1:], axis=-1, keepdims=True) * alpha
    )

    loss = alpha_weight_map * focal_weight * ce
    return tf.reduce_mean(tf.reduce_sum(loss, axis=-1))


def strict_combined_loss(y_true, y_pred, lambda_dice=0.5, lambda_focal=0.5):
    """
    Production-ready combined loss: 0.5 * Dice Loss + 0.5 * Focal Loss.
    """
    dice_l = strict_weighted_dice_loss(y_true, y_pred)
    focal_l = focal_loss(y_true, y_pred, alpha=0.75, gamma=2.0)
    return lambda_dice * dice_l + lambda_focal * focal_l


def class_specific_tversky_loss(y_true, y_pred, smooth=1e-6):
    """
    Class-specific Tversky Loss.
    Allows custom trade-offs between False Positives (Alpha) and False Negatives (Beta).
    Classes: [Background, NCR/NET, Edema, Enhancing]
    - Edema (Index 2): Alpha=0.8 penalizes False Positives (boosts Precision)
    - NCR/NET (Index 1): Beta=0.8 penalizes False Negatives (boosts Recall)
    """
    alpha_tensor = tf.constant([0.5, 0.2, 0.8, 0.5], dtype=tf.float32)
    beta_tensor = tf.constant([0.5, 0.8, 0.2, 0.5], dtype=tf.float32)

    y_true_f = tf.cast(y_true, tf.float32)
    y_pred_f = tf.cast(y_pred, tf.float32)

    tp = tf.reduce_sum(y_true_f * y_pred_f, axis=[0, 1, 2])
    fp = tf.reduce_sum((1.0 - y_true_f) * y_pred_f, axis=[0, 1, 2])
    fn = tf.reduce_sum(y_true_f * (1.0 - y_pred_f), axis=[0, 1, 2])

    tversky = (tp + smooth) / (tp + alpha_tensor * fp + beta_tensor * fn + smooth)
    loss_per_class = 1.0 - tversky

    return tf.reduce_sum(loss_per_class * NORMALIZED_WEIGHTS)


def kl_divergence_dirichlet(alpha, num_classes=4):
    """
    Kullback-Leibler divergence between predicted Dirichlet and uniform Dirichlet distribution.
    Used as an evidential regularizer to penalize counter-evidence on non-ground-truth classes.
    """
    ones = tf.ones([1, 1, 1, num_classes], dtype=tf.float32)
    sum_alpha = tf.reduce_sum(alpha, axis=-1, keepdims=True)

    first_term = (
        tf.math.lgamma(sum_alpha)
        - tf.math.lgamma(tf.cast(num_classes, tf.float32))
        - tf.reduce_sum(tf.math.lgamma(alpha), axis=-1, keepdims=True)
    )
    second_term = tf.reduce_sum(
        (alpha - ones) * (tf.math.digamma(alpha) - tf.math.digamma(sum_alpha)),
        axis=-1,
        keepdims=True,
    )
    return first_term + second_term


def evidential_loss(y_true, y_pred, num_classes=4, annealing_coeff=0.1):
    """
    Evidential Deep Learning loss for Dirichlet networks (Sensoy et al., 2018).
    y_pred is expected to be strictly positive Dirichlet evidence (from softplus).
    """
    y_true_f = tf.cast(y_true, tf.float32)
    alpha = y_pred + 1.0
    s = tf.reduce_sum(alpha, axis=-1, keepdims=True)

    prob = alpha / s
    error = tf.square(y_true_f - prob)
    variance = prob * (1.0 - prob) / (s + 1.0)

    weights_reshaped = tf.reshape(NORMALIZED_WEIGHTS, [1, 1, 1, num_classes])
    weighted_error = tf.reduce_sum(weights_reshaped * error, axis=-1, keepdims=True)
    weighted_variance = tf.reduce_sum(weights_reshaped * variance, axis=-1, keepdims=True)
    sse_loss = weighted_error + weighted_variance

    kl_alpha = y_true_f + (1.0 - y_true_f) * alpha
    kl_loss = kl_divergence_dirichlet(kl_alpha, num_classes)

    return tf.reduce_mean(sse_loss + annealing_coeff * kl_loss)
