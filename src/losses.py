"""
FailSafeAI - PyTorch Loss Functions
Multi-Class Dice Loss and Combined Cross-Entropy + Dice Loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, include_background=False):
        super().__init__()
        self.smooth = smooth
        self.include_background = include_background

    def forward(self, logits, target_mask):
        """
        logits: (B, C, H, W) raw model outputs
        target_mask: (B, C, H, W) one-hot ground truth
        """
        probs = F.softmax(logits, dim=1)
        if not self.include_background:
            probs = probs[:, 1:]
            target_mask = target_mask[:, 1:]

        dims = (0, 2, 3)
        intersection = torch.sum(probs * target_mask, dim=dims)
        cardinality = torch.sum(probs + target_mask, dim=dims)

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - torch.mean(dice)


class CombinedLoss(nn.Module):
    """
    Combined Cross-Entropy + Multi-Class Dice Loss.
    Balances pixel-level cross entropy with global overlap optimization.
    """
    def __init__(self, weight=None, dice_weight=0.5, ce_weight=0.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.ce = nn.CrossEntropyLoss(weight=weight)
        self.dice = DiceLoss(include_background=False)

    def forward(self, logits, target_idx, target_onehot):
        ce_loss = self.ce(logits, target_idx)
        dice_loss = self.dice(logits, target_onehot)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss
