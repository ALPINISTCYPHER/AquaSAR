"""Quick diagnostic: where exactly do NaNs appear under AMP?"""
import os, yaml, torch
from torch.cuda.amp import autocast, GradScaler
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from train import build_dataloaders, build_model

config = yaml.safe_load(open("configs/config.yaml"))
config["model"]["modality"] = "sar"
config["training"]["batch_size"] = 2
config["wandb"]["project"] = None

train_loader, val_loader = build_dataloaders(config)
model, is_fusion = build_model(config)
model = model.cuda()

batch = next(iter(train_loader))
x = batch["image"].cuda()
mask = batch["mask"].cuda()
valid = batch["valid"].cuda()

print(f"Input stats: min={x.min():.4f}, max={x.max():.4f}, mean={x.mean():.4f}, nan={torch.isnan(x).sum()}")
print(f"Mask stats: min={mask.min():.4f}, max={mask.max():.4f}, nan={torch.isnan(mask).sum()}")
print(f"Valid stats: sum={valid.sum():.0f}, total={valid.numel()}")

# Test WITHOUT AMP first
print("\n--- WITHOUT AMP ---")
with torch.no_grad():
    logits_fp32 = model(x)
    print(f"Logits fp32: min={logits_fp32.min():.4f}, max={logits_fp32.max():.4f}, nan={torch.isnan(logits_fp32).sum()}")

# Test WITH AMP
print("\n--- WITH AMP ---")
with torch.no_grad():
    with autocast():
        logits_fp16 = model(x)
        print(f"Logits fp16: dtype={logits_fp16.dtype}, min={logits_fp16.min():.4f}, max={logits_fp16.max():.4f}, nan={torch.isnan(logits_fp16).sum()}")

# Check intermediate layers
print("\n--- Checking encoder stages under AMP ---")
with torch.no_grad():
    with autocast():
        # Check the first conv
        enc = model.model.encoder
        features = enc(x)
        for i, f in enumerate(features):
            nan_count = torch.isnan(f).sum().item()
            inf_count = torch.isinf(f).sum().item()
            print(f"  Feature {i}: shape={f.shape}, dtype={f.dtype}, min={f.min():.4f}, max={f.max():.4f}, nan={nan_count}, inf={inf_count}")

print("\nDone.")
