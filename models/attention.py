"""
AquaSAR — Cross-Modal Attention Module
========================================
Transformer-style cross-attention between SAR and optical feature maps.
SAR and optical capture different physics — cross-attention learns
WHERE in one modality to look based on features from the other.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention between two feature maps.
    Uses spatial reduction for memory efficiency on 4GB GPU.
    """
    
    def __init__(self, channels: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Conv2d(channels, channels, 1)
        self.k_proj = nn.Conv2d(channels, channels, 1)
        self.v_proj = nn.Conv2d(channels, channels, 1)
        self.out_proj = nn.Conv2d(channels, channels, 1)
        self.norm_a = nn.GroupNorm(min(8, channels), channels)
        self.norm_b = nn.GroupNorm(min(8, channels), channels)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor):
        """Bidirectional cross-attention. Returns enhanced (feat_a, feat_b)."""
        return self._cross_attend(feat_a, feat_b), self._cross_attend(feat_b, feat_a)
    
    def _cross_attend(self, query_feat: torch.Tensor, key_feat: torch.Tensor):
        B, C, H, W = query_feat.shape
        Q = self.q_proj(self.norm_a(query_feat)).reshape(B, self.num_heads, self.head_dim, H * W)
        K = self.k_proj(self.norm_b(key_feat)).reshape(B, self.num_heads, self.head_dim, H * W)
        V = self.v_proj(self.norm_b(key_feat)).reshape(B, self.num_heads, self.head_dim, H * W)
        
        # Spatial reduction for memory efficiency
        if H * W > 1024:
            pool_size = max(1, int((H * W / 1024) ** 0.5))
            K_p = F.avg_pool2d(K.reshape(B * self.num_heads, self.head_dim, H, W), pool_size)
            V_p = F.avg_pool2d(V.reshape(B * self.num_heads, self.head_dim, H, W), pool_size)
            _, _, Hp, Wp = K_p.shape
            K = K_p.reshape(B, self.num_heads, self.head_dim, Hp * Wp)
            V = V_p.reshape(B, self.num_heads, self.head_dim, Hp * Wp)
        
        attn = torch.matmul(Q.transpose(-2, -1), K) * self.scale
        attn = self.dropout(F.softmax(attn, dim=-1))
        out = torch.matmul(V, attn.transpose(-2, -1)).reshape(B, C, H, W)
        return query_feat + self.out_proj(out)


class FusionBlock(nn.Module):
    """Cross-attention + FFN fusion block. Merges two modalities into one."""
    
    def __init__(self, channels: int, num_heads: int = 4, ffn_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = CrossModalAttention(channels, num_heads, dropout)
        ffn_hidden = int(channels * ffn_ratio)
        self.ffn = nn.Sequential(
            nn.GroupNorm(min(8, channels * 2), channels * 2),
            nn.Conv2d(channels * 2, ffn_hidden, 1), nn.GELU(), nn.Dropout(dropout),
            nn.Conv2d(ffn_hidden, channels, 1), nn.Dropout(dropout),
        )
    
    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor):
        feat_a_enh, feat_b_enh = self.cross_attn(feat_a, feat_b)
        fused = self.ffn(torch.cat([feat_a_enh, feat_b_enh], dim=1))
        return fused + (feat_a + feat_b) / 2
