"""
AquaSAR — U-Net Segmentation Model
====================================
Wraps segmentation_models_pytorch U-Net with configurable encoder
and input channels for SAR/optical/fusion modalities.

For GTX 1650 (4 GB): Use resnet18 encoder with AMP.
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from typing import Optional


class FloodUNet(nn.Module):
    """
    U-Net for binary flood segmentation.
    
    Wraps SMP's U-Net implementation with:
    - Configurable encoder (resnet18/34/50)
    - Configurable input channels (2 for SAR, 6 for optical, 8 for fusion)
    - Sigmoid output for binary classification
    - Optional pretrained encoder weights
    
    Args:
        in_channels:      Number of input channels
        encoder_name:     Encoder backbone (e.g., 'resnet18', 'resnet34')
        encoder_weights:  Pretrained weights ('imagenet' or None)
        num_classes:      Number of output classes (1 for binary)
    """
    
    def __init__(
        self,
        in_channels: int = 2,
        encoder_name: str = "resnet18",
        encoder_weights: Optional[str] = "imagenet",
        num_classes: int = 1,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.encoder_name = encoder_name
        
        # For non-3-channel inputs, we can't use ImageNet weights directly
        # SMP handles this by modifying the first conv layer
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None,  # We apply sigmoid in forward / loss handles it
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with AMP-safe decoder.
        
        The encoder runs in whatever precision AMP assigns (float16),
        but the decoder always runs in float32 to prevent NaN from
        transpose convolution overflow in half precision.
        
        Args:
            x: Input tensor (B, C, H, W)
        
        Returns:
            Logits tensor (B, 1, H, W) — apply sigmoid for probabilities
        """
        # Encoder (runs in AMP's fp16 — this is fine, no NaN here)
        self.model.encoder.eval() if not self.training else None
        features = self.model.encoder(x)
        
        # Cast all features to fp32 before decoder to prevent NaN
        features = [f.float() for f in features]
        
        # Decoder in fp32 (transpose convolutions overflow in fp16)
        with torch.amp.autocast('cuda', enabled=False):
            decoder_output = self.model.decoder(features)
            logits = self.model.segmentation_head(decoder_output)
        
        return logits
    
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Predict binary flood mask.
        
        Args:
            x: Input tensor (B, C, H, W)
            threshold: Classification threshold
        
        Returns:
            Binary mask (B, 1, H, W)
        """
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.sigmoid(logits)
            return (probs > threshold).float()
    
    def get_num_params(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def __repr__(self):
        params_m = self.get_num_params() / 1e6
        return (
            f"FloodUNet(\n"
            f"  encoder={self.encoder_name},\n"
            f"  in_channels={self.in_channels},\n"
            f"  params={params_m:.2f}M\n"
            f")"
        )


def build_unet(
    modality: str,
    encoder_name: str = "resnet18",
    encoder_weights: str = "imagenet",
    sar_channels: int = 2,
    optical_channels: int = 6,
) -> FloodUNet:
    """
    Factory function to build a U-Net for the specified modality.
    
    Args:
        modality:        'sar', 'optical', or 'fusion' (early fusion)
        encoder_name:    Backbone encoder
        encoder_weights: Pretrained weights
        sar_channels:    Number of SAR channels (default: 2 for VV/VH)
        optical_channels: Number of optical channels (default: 6)
    
    Returns:
        FloodUNet instance
    """
    if modality == "sar":
        in_channels = sar_channels
        # SAR has 2 channels — ImageNet weights (3ch) don't help much
        weights = None
    elif modality == "optical":
        in_channels = optical_channels
        weights = encoder_weights
    elif modality == "fusion":
        # Early fusion: concatenate SAR + optical
        in_channels = sar_channels + optical_channels
        weights = encoder_weights
    else:
        raise ValueError(f"Unknown modality: {modality}")
    
    model = FloodUNet(
        in_channels=in_channels,
        encoder_name=encoder_name,
        encoder_weights=weights,
    )
    
    print(f"[Model] Built {model}")
    return model


if __name__ == "__main__":
    # Quick test: verify forward pass for all modalities
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    for modality in ["sar", "optical", "fusion"]:
        if modality == "sar":
            x = torch.randn(2, 2, 256, 256).to(device)
        elif modality == "optical":
            x = torch.randn(2, 6, 256, 256).to(device)
        else:
            x = torch.randn(2, 8, 256, 256).to(device)
        
        model = build_unet(modality, encoder_name="resnet18").to(device)
        
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            out = model(x)
        
        print(f"  {modality}: input={x.shape} → output={out.shape}")
        
        del model, x, out
        if device.type == "cuda":
            torch.cuda.empty_cache()
    
    print("\n[✓] All modality forward passes successful!")
