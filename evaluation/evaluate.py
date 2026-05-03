"""
AquaSAR — Evaluation Pipeline
===============================
Full test-set evaluation with per-country breakdown,
graceful degradation experiment, and result export.
"""

import os
import sys
import yaml
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import Sen1Floods11Dataset
from data.transforms import ValTransform, DegradationTransform
from data.splits import get_splits
from models.unet import build_unet
from models.fusion import build_fusion_model
from training.metrics import FloodMetrics


def load_model(checkpoint_path: str, config: dict):
    """Load a trained model from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = config["model"]
    
    # Infer modality from checkpoint path to override config.yaml default
    if "fusion" in checkpoint_path:
        model_cfg["modality"] = "fusion"
        if "cross_attention" in checkpoint_path:
            model_cfg["fusion_type"] = "cross_attention"
        elif "early" in checkpoint_path:
            model_cfg["fusion_type"] = "early"
    elif "optical" in checkpoint_path:
        model_cfg["modality"] = "optical"
    else:
        model_cfg["modality"] = "sar"
        
    modality = model_cfg["modality"]
    
    if modality in ("sar", "optical"):
        model = build_unet(
            modality=modality,
            encoder_name=model_cfg["encoder"],
            sar_channels=model_cfg.get("sar_channels", 2),
            optical_channels=model_cfg.get("optical_channels", 6),
        )
        is_fusion = False
    else:
        model = build_fusion_model(
            fusion_type=model_cfg["fusion_type"],
            sar_channels=model_cfg.get("sar_channels", 2),
            optical_channels=model_cfg.get("optical_channels", 6),
            encoder_name=model_cfg["encoder"],
        )
        is_fusion = True
    
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, is_fusion


def evaluate_model(
    model, dataloader, device, is_fusion=False, use_amp=True
):
    """Run full evaluation, returns metrics dict."""
    model.eval()
    metrics = FloodMetrics()
    
    with torch.no_grad():
        for batch in dataloader:
            mask = batch["mask"].to(device)
            valid = batch["valid"].to(device)
            countries = batch.get("country")
            
            with autocast(enabled=use_amp and device.type == "cuda"):
                if is_fusion:
                    logits = model(batch["sar"].to(device), batch["optical"].to(device))
                else:
                    logits = model(batch["image"].to(device))
            
            metrics.update(logits, mask, valid, countries)
    
    return metrics.compute(), metrics.compute_per_country()


def graceful_degradation_experiment(
    checkpoint_path: str, config: dict, output_dir: str
):
    """
    Test how fusion model degrades as optical becomes unavailable.
    
    Simulates increasing cloud cover by zeroing out optical pixels.
    This is the key experiment that proves GalaxEye's thesis:
    fusion > SAR alone, and the system degrades gracefully.
    """
    print("\n" + "="*60)
    print("  Graceful Degradation Experiment")
    print("  (Simulating cloud cover over optical sensor)")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, is_fusion = load_model(checkpoint_path, config)
    model = model.to(device)
    
    if not is_fusion:
        print("[SKIP] Degradation experiment only applies to fusion models.")
        return
    
    data_cfg = config["data"]
    splits = get_splits(data_cfg["root_dir"])
    
    occlusion_rates = config.get("evaluation", {}).get(
        "cloud_occlusion_rates", [0.0, 0.25, 0.5, 0.75, 1.0]
    )
    
    results = {}
    
    for rate in occlusion_rates:
        print(f"\n  Cloud occlusion: {rate*100:.0f}%")
        
        dataset = Sen1Floods11Dataset(
            data_dir=data_cfg["root_dir"],
            chip_ids=splits["test"],
            modality="fusion",
            optical_bands=data_cfg.get("optical_band_indices"),
            transform=DegradationTransform(occlusion_rate=rate),
            return_metadata=True,
        )
        
        def collate(batch):
            result = {}
            for key in batch[0]:
                if isinstance(batch[0][key], torch.Tensor):
                    result[key] = torch.stack([b[key] for b in batch])
                else:
                    result[key] = [b[key] for b in batch]
            return result
        
        loader = DataLoader(dataset, batch_size=4, collate_fn=collate)
        overall, per_country = evaluate_model(model, loader, device, is_fusion=True)
        
        results[f"{rate*100:.0f}%"] = overall
        print(f"    IoU: {overall['iou']:.4f}  F1: {overall['f1']:.4f}")
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "degradation_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n  Results saved to {output_dir}/degradation_results.json")
    
    # Print summary table
    print(f"\n  {'Cloud Cover':>12s} | {'IoU':>8s} | {'F1':>8s} | {'Precision':>10s} | {'Recall':>8s}")
    print(f"  {'-'*12} | {'-'*8} | {'-'*8} | {'-'*10} | {'-'*8}")
    for rate_str, m in results.items():
        print(f"  {rate_str:>12s} | {m['iou']:8.4f} | {m['f1']:8.4f} | {m['precision']:10.4f} | {m['recall']:8.4f}")
    
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="AquaSAR — Evaluate trained models")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pth")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output", default="./outputs/evaluation")
    parser.add_argument("--degradation", action="store_true", help="Run degradation experiment")
    args = parser.parse_args()
    
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    if args.degradation:
        graceful_degradation_experiment(args.checkpoint, config, args.output)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, is_fusion = load_model(args.checkpoint, config)
        model = model.to(device)
        
        data_cfg = config["data"]
        splits = get_splits(data_cfg["root_dir"])
        
        dataset = Sen1Floods11Dataset(
            data_dir=data_cfg["root_dir"],
            chip_ids=splits["test"],
            modality=config["model"]["modality"],
            optical_bands=data_cfg.get("optical_band_indices"),
            transform=ValTransform(),
            return_metadata=True,
        )
        
        def collate(batch):
            result = {}
            for key in batch[0]:
                if isinstance(batch[0][key], torch.Tensor):
                    result[key] = torch.stack([b[key] for b in batch])
                else:
                    result[key] = [b[key] for b in batch]
            return result
        
        loader = DataLoader(dataset, batch_size=4, collate_fn=collate)
        overall, per_country = evaluate_model(model, loader, device, is_fusion)
        
        print(f"\n{'='*50}")
        print(f"  Test Set Evaluation Results")
        print(f"{'='*50}")
        print(f"  IoU:       {overall['iou']:.4f}")
        print(f"  F1:        {overall['f1']:.4f}")
        print(f"  Precision: {overall['precision']:.4f}")
        print(f"  Recall:    {overall['recall']:.4f}")
        
        if per_country:
            print(f"\n  Per-Country Results:")
            for country, m in sorted(per_country.items()):
                print(f"    {country:15s}: IoU={m['iou']:.4f}  F1={m['f1']:.4f}")
        
        # Save
        os.makedirs(args.output, exist_ok=True)
        results = {"overall": overall, "per_country": per_country}
        with open(os.path.join(args.output, "test_results.json"), "w") as f:
            json.dump(results, f, indent=2)
        
        print(f"\n  Saved to {args.output}/test_results.json")


if __name__ == "__main__":
    main()
