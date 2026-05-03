"""Quick smoke test — verify dataset + model end-to-end."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from data.dataset import Sen1Floods11Dataset
from data.transforms import TrainTransform
from data.splits import get_splits
from models.unet import build_unet

print("=" * 50)
print("  AquaSAR Smoke Test")
print("=" * 50)

# Test dataset
splits = get_splits("./data/sen1floods11")
ds = Sen1Floods11Dataset(
    "./data/sen1floods11", splits["train"][:5],
    modality="sar", transform=TrainTransform()
)
sample = ds[0]
img = sample["image"]
mask = sample["mask"]
valid = sample["valid"]
print(f"\nDataset OK:")
print(f"  Image:  {img.shape}, range=[{img.min():.3f}, {img.max():.3f}]")
print(f"  Mask:   {mask.shape}, flood pixels={mask.sum():.0f}")
print(f"  Valid:  {valid.shape}, valid pixels={valid.sum():.0f}")

# Test model on GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nDevice: {device}")

model = build_unet("sar", encoder_name="resnet18")
model = model.to(device)

x = img.unsqueeze(0).to(device)
with torch.no_grad():
    with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
        out = model(x)

print(f"\nForward pass OK:")
print(f"  Input:  {x.shape}")
print(f"  Output: {out.shape}")
print(f"  VRAM:   {torch.cuda.memory_allocated()/1e6:.1f} MB" if device.type == "cuda" else "  CPU mode")

# Test fusion model
from models.fusion import build_fusion_model
del model, x, out
torch.cuda.empty_cache()

ds_fusion = Sen1Floods11Dataset(
    "./data/sen1floods11", splits["train"][:5],
    modality="fusion", transform=TrainTransform()
)
sample_f = ds_fusion[0]
sar_t = sample_f["sar"].unsqueeze(0).to(device)
opt_t = sample_f["optical"].unsqueeze(0).to(device)

fusion_model = build_fusion_model("early", encoder_name="resnet18")
fusion_model = fusion_model.to(device)

with torch.no_grad():
    with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
        out_f = fusion_model(sar_t, opt_t)

print(f"\nFusion model OK:")
print(f"  SAR input:     {sar_t.shape}")
print(f"  Optical input: {opt_t.shape}")
print(f"  Output:        {out_f.shape}")
print(f"  VRAM:          {torch.cuda.memory_allocated()/1e6:.1f} MB" if device.type == "cuda" else "  CPU mode")

print("\n" + "=" * 50)
print("  ALL SMOKE TESTS PASSED!")
print("=" * 50)
