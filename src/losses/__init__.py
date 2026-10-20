"""
Losses package initialization for FailSafeAI.
Exposes PyTorch losses and NumPy metrics by default.
Keras/TensorFlow losses are imported if TensorFlow is installed.
"""

from .torch_losses import (
    DiceLoss,
    CombinedLoss,
    fast_dice_np,
    correct_hd95,
    get_brats_clinical_metrics,
)

__all__ = [
    "DiceLoss",
    "CombinedLoss",
    "fast_dice_np",
    "correct_hd95",
    "get_brats_clinical_metrics",
]

try:
    from .losses import (
        strict_weighted_dice_loss,
        focal_loss,
        strict_combined_loss,
        class_specific_tversky_loss,
        evidential_loss,
    )
    from .metrics import (
        dice_coef_tf,
        dice_coef_tumor_only_tf,
        get_per_region_metrics,
    )
    __all__.extend([
        "strict_weighted_dice_loss",
        "focal_loss",
        "strict_combined_loss",
        "class_specific_tversky_loss",
        "evidential_loss",
        "dice_coef_tf",
        "dice_coef_tumor_only_tf",
        "get_per_region_metrics",
    ])
except ImportError:
    pass
