"""
AquaSAR — Training Entry Point
================================
Unified entry point for all experiments:
  python train.py --modality sar
  python train.py --modality optical
  python train.py --modality fusion --fusion_type early
  python train.py --modality fusion --fusion_type cross_attention

Optimized for GTX 1650 (4 GB VRAM) with:
- ResNet-18 encoder
- Batch size 4 + gradient accumulation 4 = effective batch 16
- Mixed precision (AMP)
"""

import os
import sys
import yaml
import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import Sen1Floods11Dataset
from data.transforms import TrainTransform, ValTransform
from data.splits import get_splits
from models.unet import build_unet
from models.fusion import build_fusion_model
from training.trainer import Trainer


def metadata_collate_fn(batch):
    """Custom collate that handles string metadata (chip_id, country) alongside tensors."""
    result = {}
    for key in batch[0]:
        if isinstance(batch[0][key], torch.Tensor):
            result[key] = torch.stack([b[key] for b in batch])
        else:
            result[key] = [b[key] for b in batch]
    return result


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str, overrides: dict = None) -> dict:
    """Load YAML config with optional CLI overrides."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    if overrides:
        # Apply CLI overrides
        if "modality" in overrides:
            config["model"]["modality"] = overrides["modality"]
        if "fusion_type" in overrides:
            config["model"]["fusion_type"] = overrides["fusion_type"]
        if "encoder" in overrides:
            config["model"]["encoder"] = overrides["encoder"]
        if "epochs" in overrides:
            config["training"]["epochs"] = overrides["epochs"]
        if "batch_size" in overrides:
            config["training"]["batch_size"] = overrides["batch_size"]
        if "lr" in overrides:
            config["training"]["learning_rate"] = overrides["lr"]
        if "loss" in overrides:
            config["training"]["loss"] = overrides["loss"]
        if "no_wandb" in overrides and overrides["no_wandb"]:
            config["wandb"]["project"] = None
    
    return config


def build_dataloaders(config: dict):
    """Build train and validation DataLoaders."""
    data_cfg = config["data"]
    train_cfg = config["training"]
    modality = config["model"]["modality"]
    
    # Get splits
    splits = get_splits(data_cfg["root_dir"])
    
    # Normalization stats
    norm_kwargs = {
        "sar_mean": data_cfg.get("sar_mean"),
        "sar_std": data_cfg.get("sar_std"),
        "optical_mean": data_cfg.get("optical_mean"),
        "optical_std": data_cfg.get("optical_std"),
    }
    
    # Build datasets
    train_dataset = Sen1Floods11Dataset(
        data_dir=data_cfg["root_dir"],
        chip_ids=splits["train"],
        modality=modality if modality != "fusion" else "fusion",
        optical_bands=data_cfg.get("optical_band_indices"),
        transform=TrainTransform(),
        return_metadata=False,
        **norm_kwargs,
    )
    
    val_dataset = Sen1Floods11Dataset(
        data_dir=data_cfg["root_dir"],
        chip_ids=splits["val"],
        modality=modality if modality != "fusion" else "fusion",
        optical_bands=data_cfg.get("optical_band_indices"),
        transform=ValTransform(),
        return_metadata=True,  # Need country for per-country eval
        **norm_kwargs,
    )
    
    # Windows uses spawn — num_workers>0 causes issues with 8GB RAM
    num_workers = 0 if os.name == "nt" else data_cfg.get("num_workers", 2)
    
    # Build DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=data_cfg.get("pin_memory", True) and num_workers > 0,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=data_cfg.get("pin_memory", True) and num_workers > 0,
        collate_fn=metadata_collate_fn,
    )
    
    return train_loader, val_loader


def build_model(config: dict):
    """Build model based on config."""
    model_cfg = config["model"]
    modality = model_cfg["modality"]
    
    if modality in ("sar", "optical"):
        model = build_unet(
            modality=modality,
            encoder_name=model_cfg["encoder"],
            encoder_weights=model_cfg.get("encoder_weights", "imagenet"),
            sar_channels=model_cfg.get("sar_channels", 2),
            optical_channels=model_cfg.get("optical_channels", 6),
        )
        is_fusion = False
    elif modality == "fusion":
        model = build_fusion_model(
            fusion_type=model_cfg["fusion_type"],
            sar_channels=model_cfg.get("sar_channels", 2),
            optical_channels=model_cfg.get("optical_channels", 6),
            encoder_name=model_cfg["encoder"],
        )
        is_fusion = True
    else:
        raise ValueError(f"Unknown modality: {modality}")
    
    return model, is_fusion


def main():
    parser = argparse.ArgumentParser(
        description="AquaSAR — Train flood segmentation models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # SAR-only flood mapping
  python train.py --modality sar

  # Optical-only baseline
  python train.py --modality optical

  # Early fusion (SAR + optical concatenated)
  python train.py --modality fusion --fusion_type early

  # Cross-attention fusion (best quality)
  python train.py --modality fusion --fusion_type cross_attention

  # Quick test run
  python train.py --modality sar --epochs 5 --no-wandb
        """
    )
    
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--modality", type=str, choices=["sar", "optical", "fusion"])
    parser.add_argument("--fusion_type", type=str, choices=["early", "late", "cross_attention"])
    parser.add_argument("--encoder", type=str)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--loss", type=str, choices=["dice_bce", "focal", "dice"])
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    # Build overrides dict from CLI args
    overrides = {k: v for k, v in vars(args).items() 
                 if v is not None and k not in ("config", "seed")}
    
    # Load config
    config = load_config(args.config, overrides)
    
    # Set seed
    set_seed(args.seed)
    
    # Print header
    modality = config["model"]["modality"]
    fusion_type = config["model"].get("fusion_type", "")
    
    print(f"\n{'='*60}")
    print(f"  Rapid Flood Mapping from SAR")
    print(f"{'='*60}")
    print(f"  Experiment: {modality} {fusion_type}")
    print(f"  Encoder:    {config['model']['encoder']}")
    print(f"{'='*60}\n")
    
    # Build dataloaders
    train_loader, val_loader = build_dataloaders(config)
    
    # Build model
    model, is_fusion = build_model(config)
    
    # Update save dir with experiment name
    exp_name = f"{modality}_{fusion_type}" if fusion_type else modality
    config["training"]["save_dir"] = f"./outputs/checkpoints/{exp_name}"
    
    # Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        is_fusion=is_fusion,
    )
    
    best_iou = trainer.train()
    
    print(f"\n{'='*60}")
    print(f"  Experiment: {exp_name}")
    print(f"  Best Val IoU: {best_iou:.4f}")
    print(f"  Checkpoint: {config['training']['save_dir']}/best_model.pth")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
