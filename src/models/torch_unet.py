"""
PyTorch Implementation of U-Net Architectures for FailSafeAI:
1. UNet2D: Standard 4-level U-Net for multi-class brain tumor segmentation.
2. EvidentialUNet2D: Evidential Deep Learning (EDL) model outputting Dirichlet parameters.
3. TinyInpainter2D: Lightweight conditional U-Net to reconstruct missing T1ce from FLAIR.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet2D(nn.Module):
    """
    Standard U-Net architecture for multi-class brain tumor segmentation.
    Default: in_channels=2 (FLAIR, T1ce), num_classes=4 (Background, Edema, Core, Enhancing)
    """
    def __init__(self, in_channels=2, num_classes=4, dropout_rate=0.2):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        # Encoder
        self.inc = DoubleConv(in_channels, 32)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(32, 64))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        self.drop = nn.Dropout2d(p=dropout_rate)

        # Decoder
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(256, 128)

        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(128, 64)

        self.up4 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv_up4 = DoubleConv(64, 32)

        self.outc = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x5 = self.drop(x5)

        x = self.up1(x5)
        x = torch.cat([x4, x], dim=1)
        x = self.conv_up1(x)

        x = self.up2(x)
        x = torch.cat([x3, x], dim=1)
        x = self.conv_up2(x)

        x = self.up3(x)
        x = torch.cat([x2, x], dim=1)
        x = self.conv_up3(x)

        x = self.up4(x)
        x = torch.cat([x1, x], dim=1)
        x = self.conv_up4(x)

        logits = self.outc(x)
        return logits


class EvidentialUNet2D(nn.Module):
    """
    Evidential U-Net: Outputs strictly positive Dirichlet evidence parameter per class
    using Softplus activation.
    Evidence e_k >= 0. Dirichlet parameters alpha_k = e_k + 1.
    """
    def __init__(self, in_channels=2, num_classes=4, dropout_rate=0.2):
        super().__init__()
        self.unet = UNet2D(in_channels=in_channels, num_classes=num_classes, dropout_rate=dropout_rate)

    def forward(self, x):
        logits = self.unet(x)
        # Softplus guarantees non-negative evidence e >= 0
        evidence = F.softplus(logits) + 1e-6
        return evidence


class TinyInpainter2D(nn.Module):
    """
    Lightweight 2-level U-Net to synthesize missing T1ce channel from FLAIR.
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
