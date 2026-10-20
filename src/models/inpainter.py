"""
FailSafeAI - Modality Inpainter Architecture
Lightweight conditional 2D U-Net to reconstruct missing MRI modalities (e.g. T1ce from FLAIR).
"""

import torch
import torch.nn as nn
from .unet import DoubleConv


class TinyInpainter2D(nn.Module):
    """
    Lightweight 2-level U-Net to synthesize missing T1ce channel from available FLAIR.
    Input: (B, 1, H, W) [FLAIR]
    Output: (B, 1, H, W) [Reconstructed T1ce] bounded in [0, 1] via Sigmoid.
    """
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.inc = DoubleConv(in_channels, 16)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(16, 32))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(32, 64))

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(64, 32)

        self.up2 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(32, 16)

        self.outc = nn.Sequential(
            nn.Conv2d(16, out_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)

        x = self.up1(x3)
        x = torch.cat([x2, x], dim=1)
        x = self.conv1(x)

        x = self.up2(x)
        x = torch.cat([x1, x], dim=1)
        x = self.conv2(x)

        out = self.outc(x)
        return out
