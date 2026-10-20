"""
Uncertainty Quantification for FailSafeAI:
- Shannon Entropy for Softmax Models
- Normalized Predictive Entropy
- Monte Carlo (MC) Dropout for Epistemic Variance
- Dirichlet Vacuity for Evidential Models
"""

import numpy as np
import tensorflow as tf


def compute_entropy_uncertainty(pred_probs, epsilon=1e-7):
    """
    Computes Shannon entropy across class probabilities.
    Valid for standard softmax model outputs.
    
    H(p) = - sum_k p_k * log(p_k)
    Range: [0.0, log(K)]. For K=4, max is ln(4) ≈ 1.386.
    """
    entropy = -np.sum(pred_probs * np.log(pred_probs + epsilon), axis=-1)
    return entropy


def compute_normalized_entropy(pred_probs, num_classes=4, epsilon=1e-7):
    """
    Predictive entropy normalized to [0.0, 1.0].
    0.0 = completely confident; 1.0 = maximum possible uncertainty.
    """
    entropy = compute_entropy_uncertainty(pred_probs, epsilon=epsilon)
    max_entropy = np.log(num_classes)
    return entropy / max_entropy


def get_mc_dropout_uncertainty(model, x, num_passes=5):
    """
    Computes epistemic model uncertainty using Monte Carlo Dropout.
    Forces training=True during inference to activate dropout layers.
    
    Returns:
        mean_pred: np.ndarray, averaged probability map
        epistemic_unc: np.ndarray, mean predictive variance across classes
    """
    preds = [model(x, training=True) for _ in range(num_passes)]
    preds = tf.stack(preds, axis=0)

    mean_pred = tf.reduce_mean(preds, axis=0).numpy()
    variance = tf.math.reduce_variance(preds, axis=0)
    epistemic_unc = tf.reduce_mean(variance, axis=-1).numpy()

    return mean_pred, epistemic_unc


def calculate_evidential_vacuity(evidence, num_classes=4):
    """
    Calculates subjective logic vacuity (epistemic uncertainty) from Dirichlet evidence.
    Valid ONLY for evidential models (softplus output + epsilon).
    
    u = K / S, where S = sum_k (evidence_k + 1)
    """
    alpha = evidence + 1.0
    s = np.sum(alpha, axis=-1)
    vacuity = num_classes / s
    return vacuity
