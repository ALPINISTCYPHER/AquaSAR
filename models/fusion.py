"""
AquaSAR — Multi-Sensor Fusion Architectures
=============================================
Three fusion strategies for combining SAR and optical for flood mapping:
  1. Early Fusion:  Concatenate inputs → single encoder
  2. Late Fusion:   Dual encoders → merge at bottleneck → shared decoder
  3. Cross-Attention Fusion: Dual encoders with cross-modal attention at each scale
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from typing import List, Optional
from models.attention import FusionBlock


class EarlyFusionUNet(nn.Module):
    """
    Early Fusion: Concatenate SAR + optical channels → single U-Net.
    Simplest fusion — assumes modalities are complementary at pixel level.
    """
    
    def __init__(self, sar_ch: int = 2, opt_ch: int = 6, encoder: str = "resnet18"):
        super().__init__()
        self.model = smp.Unet(
            encoder_name=encoder, encoder_weights="imagenet",
            in_channels=sar_ch + opt_ch, classes=1, activation=None,
        )
    
    def forward(self, sar: torch.Tensor, optical: torch.Tensor) -> torch.Tensor:
        x = torch.cat([sar, optical], dim=1)
        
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


class LateFusionUNet(nn.Module):
    """
    Late Fusion: Two separate encoders → merge features at bottleneck → shared decoder.
    
    Better when modalities have different optimal feature hierarchies.
    Each encoder specializes in its modality's characteristics.
    """
    
    def __init__(self, sar_ch: int = 2, opt_ch: int = 6, encoder: str = "resnet18"):
        super().__init__()
        
        # Separate encoders for each modality
        self.sar_encoder = smp.encoders.get_encoder(
            encoder, in_channels=sar_ch, depth=5, weights=None
        )
        self.opt_encoder = smp.encoders.get_encoder(
            encoder, in_channels=opt_ch, depth=5, weights="imagenet"
        )
        
        # Get encoder output channels at each level
        sar_channels = self.sar_encoder.out_channels
        opt_channels = self.opt_encoder.out_channels
        
        # Channel reducers: merge dual-encoder features at each level
        # Combined channels → single encoder's channel count
        self.reducers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(s + o, s, kernel_size=1),
                nn.BatchNorm2d(s),
                nn.ReLU(inplace=True),
            )
            for s, o in zip(sar_channels, opt_channels)
        ])
        
        # Shared decoder (uses merged features)
        self.decoder = smp.Unet(
            encoder_name=encoder, encoder_weights=None,
            in_channels=sar_ch, classes=1, activation=None,
        ).decoder
        
        self.segmentation_head = smp.Unet(
            encoder_name=encoder, encoder_weights=None,
            in_channels=sar_ch, classes=1, activation=None,
        ).segmentation_head
        
        # Store expected channels for decoder
        self._decoder_channels = sar_channels
    
    def forward(self, sar: torch.Tensor, optical: torch.Tensor) -> torch.Tensor:
        # Encode each modality separately
        sar_features = self.sar_encoder(sar)      # List of feature maps
        opt_features = self.opt_encoder(optical)   # List of feature maps
        
        # Merge features at each encoder level
        merged = []
        for i, (sf, of, reducer) in enumerate(zip(sar_features, opt_features, self.reducers)):
            # Handle potential size mismatches
            if sf.shape[-2:] != of.shape[-2:]:
                of = nn.functional.interpolate(of, size=sf.shape[-2:], mode="bilinear", align_corners=False)
            combined = torch.cat([sf, of], dim=1)
            merged.append(reducer(combined))
        
        # Cast to fp32 and decode (prevents AMP NaN in decoder)
        merged = [f.float() for f in merged]
        with torch.amp.autocast('cuda', enabled=False):
            decoder_output = self.decoder(merged)
            return self.segmentation_head(decoder_output)


class CrossAttentionFusionUNet(nn.Module):
    """
    Cross-Attention Fusion: Dual encoders + cross-modal attention at each scale.
    
    Most powerful fusion — learns which spatial regions in one modality
    are informative for interpreting the other. The cross-attention
    mechanism allows SAR features to "query" optical features (and vice
    versa) to find complementary information.
    
    This is the architecture closest to what GalaxEye's AI team would build
    for their OptoSAR satellite data pipeline.
    """
    
    def __init__(self, sar_ch: int = 2, opt_ch: int = 6, encoder: str = "resnet18", num_heads: int = 4):
        super().__init__()
        
        # Separate encoders
        self.sar_encoder = smp.encoders.get_encoder(
            encoder, in_channels=sar_ch, depth=5, weights=None
        )
        self.opt_encoder = smp.encoders.get_encoder(
            encoder, in_channels=opt_ch, depth=5, weights="imagenet"
        )
        
        sar_channels = self.sar_encoder.out_channels
        
        # Cross-attention fusion blocks at each encoder level
        # Skip the first level (raw input) — too large for attention
        self.fusion_blocks = nn.ModuleList()
        for i, ch in enumerate(sar_channels):
            if ch > 0 and i > 0:  # Skip input level
                heads = min(num_heads, ch)
                # Ensure heads divides channels
                while ch % heads != 0 and heads > 1:
                    heads -= 1
                self.fusion_blocks.append(FusionBlock(channels=ch, num_heads=heads))
            else:
                self.fusion_blocks.append(None)
        
        # Shared decoder
        dummy_unet = smp.Unet(
            encoder_name=encoder, encoder_weights=None,
            in_channels=sar_ch, classes=1, activation=None,
        )
        self.decoder = dummy_unet.decoder
        self.segmentation_head = dummy_unet.segmentation_head
    
    def forward(self, sar: torch.Tensor, optical: torch.Tensor) -> torch.Tensor:
        sar_features = self.sar_encoder(sar)
        opt_features = self.opt_encoder(optical)
        
        # Apply cross-attention fusion at each level
        fused_features = []
        for i, (sf, of) in enumerate(zip(sar_features, opt_features)):
            if self.fusion_blocks[i] is not None:
                # Handle size mismatches
                if sf.shape[-2:] != of.shape[-2:]:
                    of = nn.functional.interpolate(of, size=sf.shape[-2:], mode="bilinear", align_corners=False)
                fused = self.fusion_blocks[i](sf, of)
                fused_features.append(fused)
            else:
                # First level: just average
                if sf.shape[-2:] != of.shape[-2:]:
                    of = nn.functional.interpolate(of, size=sf.shape[-2:], mode="bilinear", align_corners=False)
                fused_features.append((sf + of) / 2 if sf.shape[1] == of.shape[1] else sf)
        
        # Cast to fp32 and decode (prevents AMP NaN in decoder)
        fused_features = [f.float() for f in fused_features]
        with torch.amp.autocast('cuda', enabled=False):
            decoder_output = self.decoder(fused_features)
            return self.segmentation_head(decoder_output)


def build_fusion_model(
    fusion_type: str,
    sar_channels: int = 2,
    optical_channels: int = 6,
    encoder_name: str = "resnet18",
) -> nn.Module:
    """Factory function to build fusion models."""
    
    builders = {
        "early": EarlyFusionUNet,
        "late": LateFusionUNet,
        "cross_attention": CrossAttentionFusionUNet,
    }
    
    if fusion_type not in builders:
        raise ValueError(f"Unknown fusion_type: {fusion_type}. Options: {list(builders.keys())}")
    
    model = builders[fusion_type](
        sar_ch=sar_channels,
        opt_ch=optical_channels,
        encoder=encoder_name,
    )
    
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] {fusion_type} fusion — {params/1e6:.2f}M params")
    return model
