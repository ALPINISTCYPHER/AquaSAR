"""
AquaSAR — Loss Functions for Flood Segmentation
=================================================
Combined losses for binary segmentation with severe class imbalance
(flood pixels are rare — typically <10% of image area).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.
    Directly optimizes the Dice coefficient (F1 score).
    Handles class imbalance better than BCE alone.
    """
    
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor, 
                valid_mask: torch.Tensor = None) -> torch.Tensor:
        # CRITICAL: cast to fp32 to prevent AMP float16 overflow in sigmoid
        logits = logits.float()
        targets = targets.float()
        
        probs = torch.sigmoid(logits)
        
        if valid_mask is not None:
            valid_mask = valid_mask.float()
            probs = probs * valid_mask
            targets = targets * valid_mask
        
        # Flatten
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        
        intersection = (probs_flat * targets_flat).sum()
        union = probs_flat.sum() + targets_flat.sum()
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice


class FocalLoss(nn.Module):
    """
    Focal Loss for handling extreme class imbalance.
    Down-weights well-classified examples, focuses on hard cases.
    Critical for flood mapping where >90% of pixels are non-flood.
    """
    
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                valid_mask: torch.Tensor = None) -> torch.Tensor:
        # CRITICAL: cast to fp32 to prevent AMP float16 overflow
        logits = logits.float()
        targets = targets.float()
        
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = alpha_t * (1 - pt) ** self.gamma
        
        loss = focal_weight * bce
        
        if valid_mask is not None:
            valid_mask = valid_mask.float()
            loss = loss * valid_mask
            return loss.sum() / (valid_mask.sum() + 1e-8)
        
        return loss.mean()


class DiceBCELoss(nn.Module):
    """
    Combined Dice + BCE loss (default for AquaSAR).
    BCE provides stable gradients, Dice handles class imbalance.
    """
    
    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice = DiceLoss()
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                valid_mask: torch.Tensor = None) -> torch.Tensor:
        # CRITICAL: cast to fp32 to prevent AMP float16 overflow
        logits = logits.float()
        targets = targets.float()
        
        # Dice loss
        dice_loss = self.dice(logits, targets, valid_mask)
        
        # BCE loss (with valid mask)
        if valid_mask is not None:
            valid_mask = valid_mask.float()
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
            bce = (bce * valid_mask).sum() / (valid_mask.sum() + 1e-8)
        else:
            bce = F.binary_cross_entropy_with_logits(logits, targets)
        
        return self.dice_weight * dice_loss + self.bce_weight * bce


def build_loss(loss_type: str = "dice_bce", **kwargs) -> nn.Module:
    """Factory function for loss construction."""
    losses = {
        "dice_bce": DiceBCELoss,
        "focal": FocalLoss,
        "dice": DiceLoss,
    }
    if loss_type not in losses:
        raise ValueError(f"Unknown loss: {loss_type}. Options: {list(losses.keys())}")
    return losses[loss_type](**kwargs)
