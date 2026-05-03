"""
AquaSAR — Evaluation Metrics for Flood Segmentation
=====================================================
IoU, F1, Precision, Recall — computed with valid mask support.
"""

import torch
import numpy as np
from typing import Dict, Optional


class FloodMetrics:
    """
    Accumulates predictions over batches and computes final metrics.
    Handles valid_mask to ignore no-data pixels.
    """
    
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.reset()
    
    def reset(self):
        self.tp = 0  # True positives
        self.fp = 0  # False positives
        self.fn = 0  # False negatives
        self.tn = 0  # True negatives
        
        # Per-country tracking
        self.country_stats = {}
    
    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor,
               valid_mask: Optional[torch.Tensor] = None,
               countries: Optional[list] = None):
        """
        Update metrics with a batch of predictions.
        
        Args:
            logits:     (B, 1, H, W) raw model output
            targets:    (B, 1, H, W) ground truth flood mask
            valid_mask: (B, 1, H, W) valid pixel mask
            countries:  List of country names (length B)
        """
        preds = (torch.sigmoid(logits) > self.threshold).float()
        
        if valid_mask is not None:
            preds = preds * valid_mask
            targets = targets * valid_mask
            valid = valid_mask.bool()
        else:
            valid = torch.ones_like(preds).bool()
        
        # Flatten
        p = preds[valid].cpu().numpy()
        t = targets[valid].cpu().numpy()
        
        self.tp += ((p == 1) & (t == 1)).sum()
        self.fp += ((p == 1) & (t == 0)).sum()
        self.fn += ((p == 0) & (t == 1)).sum()
        self.tn += ((p == 0) & (t == 0)).sum()
        
        # Per-country tracking
        if countries is not None:
            for i, country in enumerate(countries):
                if country not in self.country_stats:
                    self.country_stats[country] = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
                
                pi = preds[i][valid[i]].cpu().numpy()
                ti = targets[i][valid[i]].cpu().numpy()
                
                self.country_stats[country]["tp"] += ((pi == 1) & (ti == 1)).sum()
                self.country_stats[country]["fp"] += ((pi == 1) & (ti == 0)).sum()
                self.country_stats[country]["fn"] += ((pi == 0) & (ti == 1)).sum()
                self.country_stats[country]["tn"] += ((pi == 0) & (ti == 0)).sum()
    
    def compute(self) -> Dict[str, float]:
        """Compute final metrics."""
        eps = 1e-8
        
        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        accuracy = (self.tp + self.tn) / (self.tp + self.fp + self.fn + self.tn + eps)
        
        metrics = {
            "iou": float(iou),
            "f1": float(f1),
            "precision": float(precision),
            "recall": float(recall),
            "accuracy": float(accuracy),
        }
        
        return metrics
    
    def compute_per_country(self) -> Dict[str, Dict[str, float]]:
        """Compute metrics broken down by country."""
        eps = 1e-8
        results = {}
        
        for country, stats in self.country_stats.items():
            tp, fp, fn, tn = stats["tp"], stats["fp"], stats["fn"], stats["tn"]
            iou = tp / (tp + fp + fn + eps)
            f1 = 2 * tp / (2 * tp + fp + fn + eps)
            results[country] = {"iou": float(iou), "f1": float(f1)}
        
        return results
    
    def summary(self) -> str:
        """Return a formatted summary string."""
        m = self.compute()
        lines = [
            f"  IoU:       {m['iou']:.4f}",
            f"  F1:        {m['f1']:.4f}",
            f"  Precision: {m['precision']:.4f}",
            f"  Recall:    {m['recall']:.4f}",
            f"  Accuracy:  {m['accuracy']:.4f}",
        ]
        
        per_country = self.compute_per_country()
        if per_country:
            lines.append("\n  Per-Country IoU:")
            for country, cm in sorted(per_country.items()):
                lines.append(f"    {country:15s}: IoU={cm['iou']:.4f}  F1={cm['f1']:.4f}")
        
        return "\n".join(lines)
