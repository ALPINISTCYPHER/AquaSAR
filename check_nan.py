import torch
import yaml
from torch.utils.data import DataLoader
from data.dataset import Sen1Floods11Dataset
from models.unet import FloodUNet
from training.losses import build_loss

from train import build_dataloaders

def debug_nan():
    config = yaml.safe_load(open("configs/config.yaml"))
    loader, _ = build_dataloaders(config)
    
    model = FloodUNet(encoder_name="resnet18", in_channels=2, num_classes=1).cuda()
    criterion = build_loss("dice_bce")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    
    print("Checking batches for NaNs...")
    for i, batch in enumerate(loader):
        x = batch["image"].cuda()
        mask = batch["mask"].cuda()
        valid = batch["valid"].cuda()
        
        # Check inputs
        if torch.isnan(x).any():
            print(f"Batch {i}: Input X has NaNs!")
            break
            
        logits = model(x)
        if torch.isnan(logits).any():
            print(f"Batch {i}: Logits have NaNs!")
            break
            
        loss = criterion(logits, mask, valid)
        if torch.isnan(loss).any():
            print(f"Batch {i}: Loss is NaN!")
            break
            
        loss.backward()
        
        has_nan_grad = False
        for name, p in model.named_parameters():
            if p.grad is not None and torch.isnan(p.grad).any():
                print(f"Batch {i}: Gradient is NaN in {name}")
                has_nan_grad = True
                break
        
        if has_nan_grad:
            break
            
        optimizer.step()
        optimizer.zero_grad()
            
    print("Debug run complete.")

if __name__ == "__main__":
    debug_nan()
