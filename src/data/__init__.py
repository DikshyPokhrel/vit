"""
Data package initialization for FailSafeAI.
Exposes PyTorch and general dataset utilities.
Keras/TensorFlow generators are imported lazily if TensorFlow is available.
"""

from .h5_dataset import BraTSH5Dataset, get_patient_split_loaders

__all__ = ["BraTSH5Dataset", "get_patient_split_loaders"]

try:
    from .dataset import BraTSDataGenerator
    from .augmentation import AugmentedDataGenerator
    __all__.extend(["BraTSDataGenerator", "AugmentedDataGenerator"])
except ImportError:
    pass
