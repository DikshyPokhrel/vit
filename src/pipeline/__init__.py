"""
Pipeline package initialization for FailSafeAI.
Exposes PyTorch and NumPy pipeline components by default.
Keras/TensorFlow pipeline components are imported if TensorFlow is installed.
"""

from .torch_uncertainty import (
    compute_entropy_torch,
    compute_normalized_entropy_torch,
    get_mc_dropout_uncertainty_torch,
    compute_evidential_vacuity_torch,
)
from .torch_pipeline import (
    ThresholdSafetyGate,
    run_pipeline_step,
)

__all__ = [
    "compute_entropy_torch",
    "compute_normalized_entropy_torch",
    "get_mc_dropout_uncertainty_torch",
    "compute_evidential_vacuity_torch",
    "ThresholdSafetyGate",
    "run_pipeline_step",
]

try:
    from .uncertainty import (
        compute_entropy_uncertainty,
        compute_normalized_entropy,
        get_mc_dropout_uncertainty,
        calculate_evidential_vacuity,
    )
    from .safety_gate import LearnedMLPGate
    from .recovery import (
        heuristic_modality_synthesis,
        inpainter_modality_synthesis,
        run_detect_reject_recover,
    )
    __all__.extend([
        "compute_entropy_uncertainty",
        "compute_normalized_entropy",
        "get_mc_dropout_uncertainty",
        "calculate_evidential_vacuity",
        "LearnedMLPGate",
        "heuristic_modality_synthesis",
        "inpainter_modality_synthesis",
        "run_detect_reject_recover",
    ])
except ImportError:
    pass
