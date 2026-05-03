"""
AquaSAR — PyTorch Dataset for Sen1Floods11
===========================================
Rasterio-backed Dataset class that loads paired SAR (Sentinel-1),
optical (Sentinel-2), and binary flood labels from GeoTIFF files.

Supports three modalities:
  - 'sar':     2-channel input (VV, VH)
  - 'optical': 6-channel input (B2, B3, B4, B8, B11, B12)
  - 'fusion':  8-channel input (SAR + optical concatenated)
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import rasterio
except ImportError:
    raise ImportError("rasterio is required: pip install rasterio")


class Sen1Floods11Dataset(Dataset):
    """
    Sen1Floods11 Dataset for flood segmentation.
    
    Loads paired Sentinel-1 (SAR) and Sentinel-2 (optical) imagery
    with binary flood labels. All data stored as GeoTIFFs.
    
    Args:
        data_dir:       Root directory containing S1Hand/, S2Hand/, LabelHand/
        chip_ids:       List of chip IDs to include (from splits)
        modality:       'sar', 'optical', or 'fusion'
        optical_bands:  Indices of Sentinel-2 bands to use (0-indexed)
        transform:      Augmentation transform (receives dict with all arrays)
        sar_mean/std:   Normalization stats for SAR (in dB)
        optical_mean/std: Normalization stats for optical
        return_metadata: If True, include chip ID and country in output
    """
    
    # Default optical band selection (B2, B3, B4, B8, B11, B12)
    DEFAULT_OPTICAL_BANDS = [1, 2, 3, 7, 10, 11]
    
    def __init__(
        self,
        data_dir: str,
        chip_ids: List[str],
        modality: str = "sar",
        optical_bands: Optional[List[int]] = None,
        transform=None,
        sar_mean: Optional[List[float]] = None,
        sar_std: Optional[List[float]] = None,
        optical_mean: Optional[List[float]] = None,
        optical_std: Optional[List[float]] = None,
        return_metadata: bool = False,
    ):
        assert modality in ("sar", "optical", "fusion"), \
            f"modality must be 'sar', 'optical', or 'fusion', got '{modality}'"
        
        self.data_dir = Path(data_dir)
        self.modality = modality
        self.optical_bands = optical_bands or self.DEFAULT_OPTICAL_BANDS
        self.transform = transform
        self.return_metadata = return_metadata
        
        # Normalization stats
        self.sar_mean = np.array(sar_mean or [-10.1056, -17.0648], dtype=np.float32)
        self.sar_std = np.array(sar_std or [2.2033, 2.7060], dtype=np.float32)
        self.optical_mean = np.array(
            optical_mean or [0.0] * len(self.optical_bands), dtype=np.float32
        )
        self.optical_std = np.array(
            optical_std or [1.0] * len(self.optical_bands), dtype=np.float32
        )
        
        # Build file index
        self.samples = self._build_index(chip_ids)
        
        if len(self.samples) == 0:
            raise RuntimeError(
                f"No valid samples found in {data_dir} for modality '{modality}'. "
                f"Check that S1Hand/, S2Hand/, LabelHand/ directories exist."
            )
        
        print(f"[Sen1Floods11] Loaded {len(self.samples)} samples "
              f"(modality={modality}, bands={self._input_channels}ch)")
    
    @property
    def _input_channels(self) -> int:
        if self.modality == "sar":
            return 2
        elif self.modality == "optical":
            return len(self.optical_bands)
        else:  # fusion
            return 2 + len(self.optical_bands)
    
    def _build_index(self, chip_ids: List[str]) -> List[Dict]:
        """Build index of valid samples with all required files."""
        samples = []
        
        # Directory structure: data_dir/S1Hand/, data_dir/S2Hand/, data_dir/LabelHand/
        s1_dir = self.data_dir / "S1Hand"
        s2_dir = self.data_dir / "S2Hand"
        label_dir = self.data_dir / "LabelHand"
        
        for chip_id in chip_ids:
            # Sen1Floods11 naming: {ChipID}_S1Hand.tif, {ChipID}_S2Hand.tif, etc.
            s1_path = s1_dir / f"{chip_id}_S1Hand.tif"
            s2_path = s2_dir / f"{chip_id}_S2Hand.tif"
            label_path = label_dir / f"{chip_id}_LabelHand.tif"
            
            # Check required files exist
            has_s1 = s1_path.exists()
            has_s2 = s2_path.exists()
            has_label = label_path.exists()
            
            if not has_label:
                continue  # Must have labels
            
            if self.modality == "sar" and not has_s1:
                continue
            elif self.modality == "optical" and not has_s2:
                continue
            elif self.modality == "fusion" and not (has_s1 and has_s2):
                continue
            
            # Extract country from chip ID (e.g., "Sri-Lanka_101973" → "Sri-Lanka")
            import re
            match = re.match(r'^(.+?)_(\d+)$', chip_id)
            country = match.group(1) if match else chip_id
            
            samples.append({
                "chip_id": chip_id,
                "country": country,
                "s1_path": str(s1_path) if has_s1 else None,
                "s2_path": str(s2_path) if has_s2 else None,
                "label_path": str(label_path),
            })
        
        return samples
    
    def _load_geotiff(self, path: str) -> np.ndarray:
        """
        Load a GeoTIFF file using rasterio.
        Returns: np.ndarray of shape (C, H, W), dtype float32
        """
        with rasterio.open(path) as src:
            data = src.read().astype(np.float32)  # (C, H, W)
        return data
    
    def _normalize_sar(self, sar: np.ndarray) -> np.ndarray:
        """
        Normalize SAR backscatter.
        
        Sen1Floods11 SAR is in dB scale (sigma0).
        Normalize to ~zero mean, unit variance using training set stats.
        Also clip extreme values to reduce speckle noise impact.
        """
        # Clip extreme values (reduces speckle outliers)
        sar = np.clip(sar, -50.0, 0.0)
        
        # Channel-wise normalization
        for c in range(sar.shape[0]):
            sar[c] = (sar[c] - self.sar_mean[c]) / (self.sar_std[c] + 1e-8)
        
        return sar
    
    def _normalize_optical(self, optical: np.ndarray) -> np.ndarray:
        """
        Normalize Sentinel-2 reflectance values.
        
        Sen1Floods11 S2 values are scaled reflectances.
        Clip to valid range and normalize.
        """
        # Clip to physically meaningful range
        optical = np.clip(optical, 0.0, 10000.0)
        
        # Scale to [0, 1] range first (S2 L1C is 0-10000)
        optical = optical / 10000.0
        
        # Then standardize if stats are provided (non-default)
        if not np.allclose(self.optical_mean, 0.0):
            for c in range(optical.shape[0]):
                optical[c] = (optical[c] - self.optical_mean[c]) / (self.optical_std[c] + 1e-8)
        
        return optical
    
    def _process_label(self, label: np.ndarray) -> np.ndarray:
        """
        Process flood label.
        
        Sen1Floods11 labels:
          -1 = no data
           0 = no flood (dry land / permanent water)
           1 = flood
        
        We convert to binary: 1 = flood, 0 = everything else.
        No-data pixels (-1) are set to 0 (ignored in loss via masking).
        """
        # Binary: flood (1) vs not-flood (0)
        flood_mask = (label == 1).astype(np.float32)
        
        # Valid mask: where we have actual labels (not -1)
        valid_mask = (label >= 0).astype(np.float32)
        
        return flood_mask, valid_mask
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        # Load label (always needed)
        label_raw = self._load_geotiff(sample["label_path"])  # (1, H, W)
        flood_mask, valid_mask = self._process_label(label_raw[0])  # (H, W) each
        
        # Load SAR
        sar = None
        if sample["s1_path"] is not None:
            sar = self._load_geotiff(sample["s1_path"])  # (2, H, W): VV, VH
            sar = self._normalize_sar(sar)
        
        # Load optical
        optical = None
        if sample["s2_path"] is not None and self.modality in ("optical", "fusion"):
            optical_full = self._load_geotiff(sample["s2_path"])  # (13, H, W)
            # Select bands
            optical = optical_full[self.optical_bands]  # (6, H, W)
            optical = self._normalize_optical(optical)
        
        # Handle NaN/Inf
        if sar is not None:
            sar = np.nan_to_num(sar, nan=0.0, posinf=0.0, neginf=0.0)
        if optical is not None:
            optical = np.nan_to_num(optical, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Apply transforms (augmentations)
        if self.transform is not None:
            result = self.transform(
                sar=sar, optical=optical,
                mask=flood_mask, valid_mask=valid_mask
            )
            sar = result.get("sar", sar)
            optical = result.get("optical", optical)
            flood_mask = result["mask"]
            valid_mask = result["valid_mask"]
        
        # Build input tensor based on modality
        if self.modality == "sar":
            image = torch.from_numpy(sar)
        elif self.modality == "optical":
            image = torch.from_numpy(optical)
        else:  # fusion
            image = torch.from_numpy(np.concatenate([sar, optical], axis=0))
        
        output = {
            "image": image,                                      # (C, H, W)
            "mask": torch.from_numpy(flood_mask).unsqueeze(0),   # (1, H, W)
            "valid": torch.from_numpy(valid_mask).unsqueeze(0),  # (1, H, W)
        }
        
        if self.return_metadata:
            output["chip_id"] = sample["chip_id"]
            output["country"] = sample["country"]
        
        # Also return separate SAR and optical for fusion models that need them
        if self.modality == "fusion":
            output["sar"] = torch.from_numpy(sar)       # (2, H, W)
            output["optical"] = torch.from_numpy(optical)  # (6, H, W)
        
        return output


def compute_dataset_statistics(
    data_dir: str,
    chip_ids: List[str],
    optical_bands: Optional[List[int]] = None,
) -> Dict:
    """
    Compute per-channel mean and std for SAR and optical bands.
    Run this once on the training set to get normalization constants.
    
    Usage:
        from data.splits import get_splits
        splits = get_splits("./data/sen1floods11")
        stats = compute_dataset_statistics("./data/sen1floods11", splits["train"])
        print(stats)
    """
    optical_bands = optical_bands or Sen1Floods11Dataset.DEFAULT_OPTICAL_BANDS
    
    # Welford's online algorithm for numerical stability
    sar_count = 0
    sar_mean = np.zeros(2, dtype=np.float64)
    sar_m2 = np.zeros(2, dtype=np.float64)
    
    opt_count = 0
    opt_mean = np.zeros(len(optical_bands), dtype=np.float64)
    opt_m2 = np.zeros(len(optical_bands), dtype=np.float64)
    
    # Flood class statistics
    total_pixels = 0
    flood_pixels = 0
    
    data_path = Path(data_dir)
    
    for i, chip_id in enumerate(chip_ids):
        if (i + 1) % 50 == 0:
            print(f"  Computing stats: {i+1}/{len(chip_ids)}")
        
        # SAR
        s1_path = data_path / "S1Hand" / f"{chip_id}_S1Hand.tif"
        if s1_path.exists():
            with rasterio.open(str(s1_path)) as src:
                sar = src.read().astype(np.float64)
            sar = np.clip(sar, -50.0, 0.0)
            valid = np.isfinite(sar[0])
            for c in range(2):
                vals = sar[c][valid]
                if len(vals) == 0:
                    continue
                for v in [vals.mean()]:  # Batch update
                    sar_count += 1
                    delta = v - sar_mean[c]
                    sar_mean[c] += delta / sar_count
                    delta2 = v - sar_mean[c]
                    sar_m2[c] += delta * delta2
        
        # Optical
        s2_path = data_path / "S2Hand" / f"{chip_id}_S2Hand.tif"
        if s2_path.exists():
            with rasterio.open(str(s2_path)) as src:
                optical_full = src.read().astype(np.float64)
            optical = optical_full[optical_bands]
            optical = np.clip(optical, 0.0, 10000.0) / 10000.0
            valid = np.isfinite(optical[0])
            for c in range(len(optical_bands)):
                vals = optical[c][valid]
                for v in [vals.mean()]:
                    opt_count += 1
                    delta = v - opt_mean[c]
                    opt_mean[c] += delta / opt_count
                    delta2 = v - opt_mean[c]
                    opt_m2[c] += delta * delta2
        
        # Labels
        label_path = data_path / "LabelHand" / f"{chip_id}_LabelHand.tif"
        if label_path.exists():
            with rasterio.open(str(label_path)) as src:
                label = src.read(1).astype(np.float64)
            valid = label >= 0
            total_pixels += valid.sum()
            flood_pixels += (label == 1).sum()
    
    sar_std = np.sqrt(sar_m2 / max(sar_count - 1, 1))
    opt_std = np.sqrt(opt_m2 / max(opt_count - 1, 1))
    
    stats = {
        "sar_mean": sar_mean.tolist(),
        "sar_std": sar_std.tolist(),
        "optical_mean": opt_mean.tolist(),
        "optical_std": opt_std.tolist(),
        "flood_ratio": float(flood_pixels / max(total_pixels, 1)),
        "num_chips": len(chip_ids),
    }
    
    print(f"\n  Dataset Statistics:")
    print(f"    SAR mean (dB):     {stats['sar_mean']}")
    print(f"    SAR std (dB):      {stats['sar_std']}")
    print(f"    Optical mean:      {stats['optical_mean']}")
    print(f"    Optical std:       {stats['optical_std']}")
    print(f"    Flood pixel ratio: {stats['flood_ratio']:.4f}")
    
    return stats


if __name__ == "__main__":
    # Quick test
    from splits import get_splits
    
    data_dir = "./data/sen1floods11"
    splits = get_splits(data_dir)
    
    dataset = Sen1Floods11Dataset(
        data_dir=data_dir,
        chip_ids=splits["train"],
        modality="fusion",
        return_metadata=True,
    )
    
    sample = dataset[0]
    print(f"\nSample output:")
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}, range=[{v.min():.3f}, {v.max():.3f}]")
        else:
            print(f"  {k}: {v}")
