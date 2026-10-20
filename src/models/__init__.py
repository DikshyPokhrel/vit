"""
Models package initialization for FailSafeAI.
Exposes PyTorch architectures by default.
Keras/TensorFlow architectures are imported if TensorFlow is installed.
"""

from .torch_unet import UNet2D, EvidentialUNet2D, TinyInpainter2D

__all__ = ["UNet2D", "EvidentialUNet2D", "TinyInpainter2D"]

try:
    from .unet import build_unet, build_evidential_unet, build_tiny_inpainter
    __all__.extend(["build_unet", "build_evidential_unet", "build_tiny_inpainter"])
except ImportError:
    pass
