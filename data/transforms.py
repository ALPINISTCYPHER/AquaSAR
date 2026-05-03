"""
AquaSAR — Data Augmentation Transforms
=======================================
Custom transforms for paired SAR/optical/mask augmentation.
Uses numpy operations for consistency across modalities.

Key design: SAR and optical must receive the SAME geometric transforms
(flips, rotations) but can have different radiometric augmentations.
"""

import numpy as np
from typing import Dict, Optional


class FloodTransform:
    """
    Augmentation pipeline for flood segmentation.
    
    Applies synchronized geometric transforms to SAR, optical, and mask.
    Applies modality-specific radiometric augmentations separately.
    
    Args:
        horizontal_flip:    Probability of horizontal flip
        vertical_flip:      Probability of vertical flip
        rotate90:           Probability of 90° rotation
        sar_noise_std:      Std of additive Gaussian noise for SAR (simulates speckle)
        optical_brightness:  Max brightness shift for optical bands
        optical_dropout:    Probability of dropping optical bands (simulates clouds)
        cloud_occlusion_rate: Fixed fraction of optical to mask (for eval degradation)
    """
    
    def __init__(
        self,
        horizontal_flip: float = 0.5,
        vertical_flip: float = 0.5,
        rotate90: float = 0.5,
        sar_noise_std: float = 0.05,
        optical_brightness: float = 0.1,
        optical_dropout: float = 0.0,
        cloud_occlusion_rate: Optional[float] = None,
    ):
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip
        self.rotate90 = rotate90
        self.sar_noise_std = sar_noise_std
        self.optical_brightness = optical_brightness
        self.optical_dropout = optical_dropout
        self.cloud_occlusion_rate = cloud_occlusion_rate
    
    def __call__(
        self,
        sar: Optional[np.ndarray] = None,
        optical: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
        valid_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Apply transforms to all arrays simultaneously.
        
        Args:
            sar:        (C, H, W) SAR array or None
            optical:    (C, H, W) optical array or None
            mask:       (H, W) flood mask
            valid_mask: (H, W) valid data mask
        
        Returns:
            Dict with transformed arrays
        """
        # ============================================================
        # 1. GEOMETRIC TRANSFORMS (synchronized across all inputs)
        # ============================================================
        
        # Horizontal flip
        if np.random.random() < self.horizontal_flip:
            if sar is not None:
                sar = sar[:, :, ::-1].copy()
            if optical is not None:
                optical = optical[:, :, ::-1].copy()
            if mask is not None:
                mask = mask[:, ::-1].copy()
            if valid_mask is not None:
                valid_mask = valid_mask[:, ::-1].copy()
        
        # Vertical flip
        if np.random.random() < self.vertical_flip:
            if sar is not None:
                sar = sar[:, ::-1, :].copy()
            if optical is not None:
                optical = optical[:, ::-1, :].copy()
            if mask is not None:
                mask = mask[::-1, :].copy()
            if valid_mask is not None:
                valid_mask = valid_mask[::-1, :].copy()
        
        # Random 90° rotation (0, 90, 180, or 270 degrees)
        if np.random.random() < self.rotate90:
            k = np.random.randint(1, 4)  # 1=90°, 2=180°, 3=270°
            if sar is not None:
                sar = np.rot90(sar, k, axes=(1, 2)).copy()
            if optical is not None:
                optical = np.rot90(optical, k, axes=(1, 2)).copy()
            if mask is not None:
                mask = np.rot90(mask, k, axes=(0, 1)).copy()
            if valid_mask is not None:
                valid_mask = np.rot90(valid_mask, k, axes=(0, 1)).copy()
        
        # ============================================================
        # 2. RADIOMETRIC TRANSFORMS (modality-specific)
        # ============================================================
        
        # SAR: additive Gaussian noise (simulates speckle variation)
        if sar is not None and self.sar_noise_std > 0:
            noise = np.random.normal(0, self.sar_noise_std, sar.shape).astype(np.float32)
            sar = sar + noise
        
        # Optical: random brightness shift
        if optical is not None and self.optical_brightness > 0:
            shift = np.random.uniform(
                -self.optical_brightness, self.optical_brightness
            )
            optical = optical + shift
        
        # Optical: random band dropout (simulates partial cloud cover during training)
        if optical is not None and self.optical_dropout > 0:
            if np.random.random() < self.optical_dropout:
                # Zero out random subset of bands
                n_drop = np.random.randint(1, optical.shape[0])
                drop_bands = np.random.choice(optical.shape[0], n_drop, replace=False)
                optical[drop_bands] = 0.0
        
        # ============================================================
        # 3. CLOUD OCCLUSION (for graceful degradation experiments)
        # ============================================================
        if optical is not None and self.cloud_occlusion_rate is not None:
            if self.cloud_occlusion_rate >= 1.0:
                # Full occlusion → zero out all optical
                optical = np.zeros_like(optical)
            elif self.cloud_occlusion_rate > 0.0:
                # Partial occlusion → zero out random patches
                h, w = optical.shape[1], optical.shape[2]
                cloud_mask = np.random.random((h, w)) < self.cloud_occlusion_rate
                optical[:, cloud_mask] = 0.0
        
        return {
            "sar": sar,
            "optical": optical,
            "mask": mask,
            "valid_mask": valid_mask,
        }


class TrainTransform(FloodTransform):
    """Standard training augmentations."""
    def __init__(self):
        super().__init__(
            horizontal_flip=0.5,
            vertical_flip=0.5,
            rotate90=0.5,
            sar_noise_std=0.03,
            optical_brightness=0.05,
            optical_dropout=0.1,  # 10% chance of band dropout during training
        )


class ValTransform(FloodTransform):
    """No augmentation for validation/test."""
    def __init__(self):
        super().__init__(
            horizontal_flip=0.0,
            vertical_flip=0.0,
            rotate90=0.0,
            sar_noise_std=0.0,
            optical_brightness=0.0,
            optical_dropout=0.0,
        )


class DegradationTransform(FloodTransform):
    """
    For graceful degradation experiments.
    Simulates cloud cover occluding the optical sensor.
    """
    def __init__(self, occlusion_rate: float = 0.5):
        super().__init__(
            horizontal_flip=0.0,
            vertical_flip=0.0,
            rotate90=0.0,
            sar_noise_std=0.0,
            optical_brightness=0.0,
            optical_dropout=0.0,
            cloud_occlusion_rate=occlusion_rate,
        )
