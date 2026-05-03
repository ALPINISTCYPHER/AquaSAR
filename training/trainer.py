"""
AquaSAR — Training Loop
========================
Manual PyTorch training loop with:
- Mixed precision (AMP) for GTX 1650 4GB
- Gradient accumulation for effective larger batch sizes
- W&B logging with sample prediction visualization
- Early stopping and best-model checkpointing
- Cosine annealing LR with warmup
"""

import os
import time
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
from typing import Dict, Optional

from training.losses import build_loss
from training.metrics import FloodMetrics

# Optional W&B import
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False
    print("[WARN] wandb not installed. Training without experiment tracking.")


class Trainer:
    """
    Training loop for AquaSAR flood segmentation.
    
    Handles single-modality (SAR/optical) and fusion models transparently.
    The key difference: fusion models take separate SAR and optical tensors,
    while single-modality models take a single concatenated tensor.
    
    Args:
        model:          nn.Module (FloodUNet or fusion model)
        train_loader:   Training DataLoader
        val_loader:     Validation DataLoader
        config:         Config dict (from YAML)
        is_fusion:      Whether model expects separate SAR/optical inputs
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict,
        is_fusion: bool = False,
    ):
        self.config = config
        self.is_fusion = is_fusion
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Model
        self.model = model.to(self.device)
        
        # Data
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Training config
        train_cfg = config.get("training", {})
        self.epochs = train_cfg.get("epochs", 60)
        self.grad_accum = train_cfg.get("gradient_accumulation_steps", 4)
        self.use_amp = train_cfg.get("amp", True) and self.device.type == "cuda"
        self.patience = train_cfg.get("patience", 10)
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg.get("learning_rate", 1e-3),
            weight_decay=train_cfg.get("weight_decay", 1e-4),
        )
        
        # Scheduler with warmup
        warmup = train_cfg.get("warmup_epochs", 3)
        self.warmup_epochs = warmup
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.epochs - warmup,
            eta_min=train_cfg.get("min_lr", 1e-6),
        )
        
        # Loss
        loss_type = train_cfg.get("loss", "dice_bce")
        loss_kwargs = {}
        if loss_type == "dice_bce":
            loss_kwargs = {
                "dice_weight": train_cfg.get("dice_weight", 0.5),
                "bce_weight": train_cfg.get("bce_weight", 0.5),
            }
        elif loss_type == "focal":
            loss_kwargs = {
                "alpha": train_cfg.get("focal_alpha", 0.75),
                "gamma": train_cfg.get("focal_gamma", 2.0),
            }
        self.criterion = build_loss(loss_type, **loss_kwargs)
        
        # AMP scaler
        self.scaler = GradScaler(enabled=self.use_amp)
        
        # Checkpointing
        self.save_dir = Path(train_cfg.get("save_dir", "./outputs/checkpoints"))
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.best_iou = 0.0
        self.epochs_without_improvement = 0
        
        # W&B
        wandb_cfg = config.get("wandb", {})
        self.use_wandb = HAS_WANDB and wandb_cfg.get("project")
        self.log_images_every = wandb_cfg.get("log_images_every", 5)
        self.num_log_images = wandb_cfg.get("num_log_images", 8)
        
        if self.use_wandb:
            modality = config.get("model", {}).get("modality", "unknown")
            fusion = config.get("model", {}).get("fusion_type", "")
            run_name = f"{modality}_{fusion}" if fusion else modality
            
            wandb.init(
                project=wandb_cfg.get("project", "aquasar"),
                entity=wandb_cfg.get("entity"),
                name=run_name,
                config=config,
            )
            wandb.watch(model, log="gradients", log_freq=100)
        
        print(f"\n{'='*60}")
        print(f"  AquaSAR Trainer Initialized")
        print(f"{'='*60}")
        print(f"  Device:          {self.device}")
        print(f"  AMP:             {self.use_amp}")
        print(f"  Fusion mode:     {self.is_fusion}")
        print(f"  Epochs:          {self.epochs}")
        print(f"  Batch size:      {train_cfg.get('batch_size', 4)}")
        print(f"  Grad accum:      {self.grad_accum}")
        print(f"  Effective batch: {train_cfg.get('batch_size', 4) * self.grad_accum}")
        print(f"  Loss:            {loss_type}")
        print(f"  LR:              {train_cfg.get('learning_rate', 1e-3)}")
        print(f"  Patience:        {self.patience}")
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Parameters:      {params/1e6:.2f}M")
        print(f"{'='*60}\n")
    
    def _forward(self, batch: Dict) -> torch.Tensor:
        """Forward pass — handles both single-modality and fusion models."""
        if self.is_fusion:
            sar = batch["sar"].to(self.device)
            optical = batch["optical"].to(self.device)
            return self.model(sar, optical)
        else:
            image = batch["image"].to(self.device)
            return self.model(image)
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one training epoch."""
        self.model.train()
        metrics = FloodMetrics()
        total_loss = 0.0
        num_batches = 0
        
        self.optimizer.zero_grad()
        
        for step, batch in enumerate(self.train_loader):
            mask = batch["mask"].to(self.device)
            valid = batch["valid"].to(self.device)
            
            # Forward with AMP
            with autocast(enabled=self.use_amp):
                logits = self._forward(batch)
                loss = self.criterion(logits, mask, valid) / self.grad_accum
            
            # Backward with gradient scaling
            self.scaler.scale(loss).backward()
            
            # Gradient accumulation step
            if (step + 1) % self.grad_accum == 0 or (step + 1) == len(self.train_loader):
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
            
            total_loss += loss.item() * self.grad_accum
            num_batches += 1
            metrics.update(logits.detach(), mask, valid)
        
        # LR scheduling with warmup
        if epoch >= self.warmup_epochs:
            self.scheduler.step()
        else:
            # Linear warmup
            warmup_factor = (epoch + 1) / self.warmup_epochs
            for pg in self.optimizer.param_groups:
                pg['lr'] = self.config["training"]["learning_rate"] * warmup_factor
        
        avg_loss = total_loss / max(num_batches, 1)
        m = metrics.compute()
        m["loss"] = avg_loss
        return m
    
    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Run validation."""
        self.model.eval()
        metrics = FloodMetrics()
        total_loss = 0.0
        num_batches = 0
        sample_images = []
        
        for step, batch in enumerate(self.val_loader):
            mask = batch["mask"].to(self.device)
            valid = batch["valid"].to(self.device)
            countries = batch.get("country")
            
            with autocast(enabled=self.use_amp):
                logits = self._forward(batch)
                loss = self.criterion(logits, mask, valid)
            
            total_loss += loss.item()
            num_batches += 1
            metrics.update(logits, mask, valid, countries)
            
            # Collect sample images for visualization
            if len(sample_images) < self.num_log_images:
                preds = (torch.sigmoid(logits) > 0.5).float()
                for i in range(min(logits.shape[0], self.num_log_images - len(sample_images))):
                    sample_images.append({
                        "image": batch["image"][i].cpu(),
                        "mask": mask[i].cpu(),
                        "pred": preds[i].cpu(),
                    })
        
        avg_loss = total_loss / max(num_batches, 1)
        m = metrics.compute()
        m["loss"] = avg_loss
        
        # Log sample predictions to W&B
        if self.use_wandb and epoch % self.log_images_every == 0 and sample_images:
            self._log_predictions(sample_images, epoch)
        
        # Per-country metrics
        per_country = metrics.compute_per_country()
        if per_country:
            m["per_country"] = per_country
        
        return m
    
    def _log_predictions(self, samples, epoch):
        """Log prediction visualizations to W&B."""
        import matplotlib.pyplot as plt
        import numpy as np
        
        fig, axes = plt.subplots(len(samples), 3, figsize=(12, 4 * len(samples)))
        if len(samples) == 1:
            axes = axes[np.newaxis, :]
        
        for i, s in enumerate(samples):
            img = s["image"]
            # Show first channel (VV for SAR, Blue for optical)
            axes[i, 0].imshow(img[0].numpy(), cmap="gray")
            axes[i, 0].set_title("Input (ch0)")
            axes[i, 0].axis("off")
            
            axes[i, 1].imshow(s["mask"][0].numpy(), cmap="Blues", vmin=0, vmax=1)
            axes[i, 1].set_title("Ground Truth")
            axes[i, 1].axis("off")
            
            axes[i, 2].imshow(s["pred"][0].numpy(), cmap="Blues", vmin=0, vmax=1)
            axes[i, 2].set_title("Prediction")
            axes[i, 2].axis("off")
        
        plt.tight_layout()
        wandb.log({f"predictions/epoch_{epoch}": wandb.Image(fig)}, step=epoch)
        plt.close(fig)
    
    def train(self):
        """Full training loop."""
        print(f"Starting training for {self.epochs} epochs...\n")
        
        for epoch in range(self.epochs):
            t0 = time.time()
            
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate(epoch)
            
            elapsed = time.time() - t0
            lr = self.optimizer.param_groups[0]['lr']
            
            # Print progress
            print(
                f"Epoch {epoch+1:3d}/{self.epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} IoU: {train_metrics['iou']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} IoU: {val_metrics['iou']:.4f} F1: {val_metrics['f1']:.4f} | "
                f"LR: {lr:.2e} | {elapsed:.1f}s"
            )
            
            # W&B logging
            if self.use_wandb:
                log_dict = {
                    "train/loss": train_metrics["loss"],
                    "train/iou": train_metrics["iou"],
                    "train/f1": train_metrics["f1"],
                    "val/loss": val_metrics["loss"],
                    "val/iou": val_metrics["iou"],
                    "val/f1": val_metrics["f1"],
                    "val/precision": val_metrics["precision"],
                    "val/recall": val_metrics["recall"],
                    "lr": lr,
                }
                # Per-country IoU
                for country, cm in val_metrics.get("per_country", {}).items():
                    log_dict[f"val_country/{country}_iou"] = cm["iou"]
                
                wandb.log(log_dict, step=epoch)
            
            # Checkpointing
            val_iou = val_metrics["iou"]
            if val_iou > self.best_iou:
                self.best_iou = val_iou
                self.epochs_without_improvement = 0
                self._save_checkpoint(epoch, val_metrics, is_best=True)
                print(f"  ★ New best IoU: {val_iou:.4f}")
            else:
                self.epochs_without_improvement += 1
            
            # Save periodic checkpoint
            if (epoch + 1) % 10 == 0:
                self._save_checkpoint(epoch, val_metrics, is_best=False)
            
            # Early stopping
            if self.epochs_without_improvement >= self.patience:
                print(f"\n  Early stopping at epoch {epoch+1} (patience={self.patience})")
                break
        
        print(f"\nTraining complete. Best val IoU: {self.best_iou:.4f}")
        
        if self.use_wandb:
            wandb.finish()
        
        return self.best_iou
    
    def _save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        """Save model checkpoint."""
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_iou": self.best_iou,
            "metrics": metrics,
            "config": self.config,
        }
        
        if is_best:
            path = self.save_dir / "best_model.pth"
        else:
            path = self.save_dir / f"checkpoint_epoch{epoch+1}.pth"
        
        torch.save(ckpt, path)
