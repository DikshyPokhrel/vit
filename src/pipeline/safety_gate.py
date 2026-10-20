"""
Clinical Safety Gating Modules for Human-AI Teaming:
1. ThresholdSafetyGate: Intercepts predictions based on an aggregate entropy threshold.
2. LearnedMLPGate: Multi-layer perceptron trained on statistical moments (mean, max, std)
   of uncertainty maps to classify inputs as Autonomous (Clean) vs. Corrupted (Escalate).
"""

import numpy as np
from sklearn.neural_network import MLPClassifier
from .uncertainty import compute_normalized_entropy


class ThresholdSafetyGate:
    """
    Rule-based safety router based on mean normalized predictive entropy.
    """
    def __init__(self, uncertainty_threshold=0.25):
        self.uncertainty_threshold = uncertainty_threshold

    def evaluate(self, pred_probs):
        """
        Args:
            pred_probs: np.ndarray of shape (H, W, C)
            
        Returns:
            decision: str
            mean_unc: float
            safe_to_automate: bool
        """
        entropy_map = compute_normalized_entropy(pred_probs)
        mean_unc = float(np.mean(entropy_map))

        if mean_unc > self.uncertainty_threshold:
            decision = "REJECT & ESCALATE TO RADIOLOGIST (High Uncertainty)"
            safe_to_automate = False
        else:
            decision = "ACCEPT PREDICTION (Safe for Autonomous Pipeline)"
            safe_to_automate = True

        return decision, mean_unc, safe_to_automate


class LearnedMLPGate:
    """
    Learned meta-classifier that analyzes distribution moments of uncertainty maps.
    """
    def __init__(self, hidden_layer_sizes=(16, 8), random_state=42):
        self.clf = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=1000,
            random_state=random_state,
        )
        self.is_fitted = False

    def extract_features(self, uncertainty_map):
        """
        Extracts statistical moments from an uncertainty map.
        Features: [mean, max, std, 95th_percentile]
        """
        flat = uncertainty_map.flatten()
        return [
            float(np.mean(flat)),
            float(np.max(flat)),
            float(np.std(flat)),
            float(np.percentile(flat, 95)),
        ]

    def fit(self, X_features, y_labels):
        """
        Train the gate classifier (0 = Clean/Safe, 1 = Corrupted/Unsafe).
        """
        self.clf.fit(X_features, y_labels)
        self.is_fitted = True

    def predict(self, uncertainty_map):
        """
        Returns:
            is_corrupted: bool (True means reject & recover)
            confidence: float (probability of corruption)
        """
        if not self.is_fitted:
            # Fallback to threshold if unfitted
            return np.mean(uncertainty_map) > 0.25, 1.0

        features = [self.extract_features(uncertainty_map)]
        pred = self.clf.predict(features)[0]
        prob = self.clf.predict_proba(features)[0][1]

        return bool(pred == 1), float(prob)
