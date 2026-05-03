"""
AquaSAR — Gradio Inference Demo
=================================
Web interface for flood prediction from SAR imagery.
Upload a Sentinel-1 GeoTIFF → get a flood extent map.
Optionally add Sentinel-2 optical for fusion-enhanced prediction.

Deployable on Hugging Face Spaces.
"""

import os
import sys
import numpy as np
import torch
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import gradio as gr
except ImportError:
    print("Install gradio: pip install gradio")
    sys.exit(1)

try:
    import rasterio
except ImportError:
    print("Install rasterio: pip install rasterio")
    sys.exit(1)

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


# ---- Globals (loaded once at startup) ----
MODEL = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model_once(checkpoint_path: str, modality: str = "sar"):
    """Load model at startup."""
    global MODEL
    if MODEL is not None:
        return
    
    from models.unet import build_unet
    
    MODEL = build_unet(
        modality=modality,
        encoder_name="resnet18",
    )
    
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        MODEL.load_state_dict(ckpt["model_state_dict"])
        print(f"[✓] Loaded checkpoint: {checkpoint_path}")
    else:
        print(f"[!] No checkpoint found at {checkpoint_path}. Using random weights.")
    
    MODEL.eval()
    MODEL.to(DEVICE)


def predict_flood(sar_file) -> tuple:
    """
    Run flood prediction on uploaded SAR GeoTIFF.
    
    Returns:
        Tuple of (flood_map_image, overlay_image, stats_text)
    """
    if sar_file is None:
        return None, None, "Please upload a SAR GeoTIFF file."
    
    # Load SAR data
    with rasterio.open(sar_file.name) as src:
        sar_data = src.read().astype(np.float32)  # (C, H, W)
        profile = src.profile
    
    # Handle different band counts
    if sar_data.shape[0] == 1:
        # Single band — duplicate for VV/VH
        sar_data = np.concatenate([sar_data, sar_data], axis=0)
    elif sar_data.shape[0] > 2:
        sar_data = sar_data[:2]  # Take first 2 bands as VV/VH
    
    # Normalize SAR (dB range)
    sar_data = np.clip(sar_data, -50.0, 0.0)
    sar_mean = np.array([-12.54, -20.19])
    sar_std = np.array([5.25, 5.73])
    for c in range(2):
        sar_data[c] = (sar_data[c] - sar_mean[c]) / (sar_std[c] + 1e-8)
    
    sar_data = np.nan_to_num(sar_data, nan=0.0)
    
    # Predict
    tensor = torch.from_numpy(sar_data).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=DEVICE.type == "cuda"):
        logits = MODEL(tensor)
        probs = torch.sigmoid(logits).cpu().numpy()[0, 0]
    
    pred_mask = (probs > 0.5).astype(np.float32)
    
    # Generate visualizations
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # SAR image
    axes[0].imshow(sar_data[0], cmap="gray")
    axes[0].set_title("SAR Input (VV)", fontweight="bold")
    axes[0].axis("off")
    
    # Probability map
    im = axes[1].imshow(probs, cmap="RdYlBu_r", vmin=0, vmax=1)
    axes[1].set_title("Flood Probability", fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046)
    
    # Binary prediction
    axes[2].imshow(pred_mask, cmap="Blues", vmin=0, vmax=1)
    axes[2].set_title("Flood Extent (Predicted)", fontweight="bold")
    axes[2].axis("off")
    
    plt.tight_layout()
    
    # Save to temp file
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    plt.savefig(tmp.name, dpi=150, bbox_inches="tight")
    plt.close()
    
    # Statistics
    total_pixels = pred_mask.size
    flood_pixels = pred_mask.sum()
    flood_percent = (flood_pixels / total_pixels) * 100
    
    stats = (
        f"**Flood Detection Summary**\n\n"
        f"- Image size: {sar_data.shape[1]} × {sar_data.shape[2]} pixels\n"
        f"- Flood pixels: {int(flood_pixels):,} / {total_pixels:,}\n"
        f"- Flood coverage: {flood_percent:.1f}%\n"
        f"- Max probability: {probs.max():.3f}\n"
        f"- Mean probability: {probs.mean():.3f}\n"
    )
    
    return tmp.name, stats


def create_demo():
    """Build the Gradio interface."""
    
    with gr.Blocks(
        title="AquaSAR — Flood Mapping from SAR",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            """
            # 🌊 AquaSAR — Rapid Flood Mapping from SAR
            
            Upload a **Sentinel-1 SAR GeoTIFF** to detect flood extent.
            SAR sees through clouds and darkness — critical during monsoon flooding 
            when optical satellites are blinded.
            
            **Model**: U-Net (ResNet-18) trained on [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) 
            (11 real flood events across the globe).
            """
        )
        
        with gr.Row():
            with gr.Column(scale=1):
                sar_input = gr.File(
                    label="Upload SAR GeoTIFF (.tif)",
                    file_types=[".tif", ".tiff"],
                )
                predict_btn = gr.Button("🔍 Detect Floods", variant="primary")
            
            with gr.Column(scale=2):
                output_image = gr.Image(label="Flood Detection Results", type="filepath")
                output_stats = gr.Markdown(label="Statistics")
        
        predict_btn.click(
            fn=predict_flood,
            inputs=[sar_input],
            outputs=[output_image, output_stats],
        )
        
        gr.Markdown(
            """
            ---
            **AquaSAR** | SAR-Optical Flood Mapping with Multi-Sensor Fusion  
            Built for GalaxEye's Mission Drishti — the world's first OptoSAR satellite.  
            Dataset: Sen1Floods11 (Bonafilia et al., CVPR 2020)
            """
        )
    
    return demo


if __name__ == "__main__":
    # Load model
    ckpt_path = os.environ.get("AQUASAR_CHECKPOINT", "./outputs/checkpoints/sar/best_model.pth")
    load_model_once(ckpt_path, modality="sar")
    
    # Launch demo
    demo = create_demo()
    demo.launch(share=False)
