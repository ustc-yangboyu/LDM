"""Attention modules for LDM - includes UNet SpatialAttention and DiT attention"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class SpatialAttention(nn.Module):
    """
    Multi-head spatial attention mechanism for UNet.

    Args:
        channels: Number of input channels
        num_heads: Number of attention heads (default: 4)
        dropout: Dropout rate (default: 0.2)
    """

    def __init__(
        self,
        channels,
        num_heads=4,
        dropout=0.2
    ):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.q_conv = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0)
        self.k_conv = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0)
        self.v_conv = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0)
        self.dropout_layer = nn.Dropout(dropout) if dropout is not None else None
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0)

    def forward(self, X):
        B, C, H, W = X.shape
        Q, K, V = self.q_conv(X), self.k_conv(X), self.v_conv(X)

        Q = rearrange(Q, 'b (n d) h w -> b n (h w) d', n=self.num_heads, d=self.head_dim)
        K = rearrange(K, 'b (n d) h w -> b n (h w) d', n=self.num_heads, d=self.head_dim)
        V = rearrange(V, 'b (n d) h w -> b n (h w) d', n=self.num_heads, d=self.head_dim)

        # Use memory-efficient scaled dot product attention when possible
        try:
            # PyTorch 2.0+ with flash attention
            out = F.scaled_dot_product_attention(Q, K, V, attn_mask=None, dropout_p=0.0 if self.training else 0.0)
        except (AttributeError, TypeError):
            # Fallback for older PyTorch versions
            score = torch.einsum('b n i d, b n j d -> b n i j', Q, K)
            score = score * (self.channels ** -0.5)
            score = F.softmax(score, dim=-1)
            if self.dropout_layer is not None and self.training:
                score = self.dropout_layer(score)
            out = torch.einsum('b n i j, b n j d -> b n i d', score, V)

        out = rearrange(out, 'b n (h w) d -> b (n d) h w', h=H, w=W)

        if self.dropout_layer is not None and self.training:
            out = self.dropout_layer(out)
        out = self.proj(out)

        return out


class MemoryEfficientAttention(nn.Module):
    """
    Memory-efficient multi-head attention for DiT.

    Uses scaled_dot_product_attention which is more memory-efficient
    than manual attention computation, especially with flash attention.

    Args:
        dim: Input dimension
        num_heads: Number of attention heads
        dropout: Dropout rate (default: 0.0)
    """

    def __init__(self, dim, num_heads=6, dropout=0.0):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} must be divisible by num_heads {num_heads}"

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.dropout = dropout

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.dropout_layer = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x, attn_mask=None):
        """
        Forward pass.

        Args:
            x: Input tensor [B, N, D]
            attn_mask: Optional attention mask

        Returns:
            Output tensor [B, N, D]
        """
        B, N, D = x.shape

        # Compute Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, num_heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Memory-efficient scaled dot product attention
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0
        )

        out = out.transpose(1, 2).reshape(B, N, D)
        out = self.proj(out)

        if self.dropout_layer is not None and self.training:
            out = self.dropout_layer(out)

        return out
