"""Residual blocks and sampling layers for LDM"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """
    Residual block with time embedding.

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        time_embed_dim: Dimension of time embedding
        num_groups: Number of groups for InstanceNorm (default: 8)
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        time_embed_dim,
        num_groups=8
    ):
        super().__init__()
        self.norm1 = nn.InstanceNorm2d(in_channels, affine=True)
        self.silu1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.dropout = nn.Dropout(0.2)
        self.norm2 = nn.InstanceNorm2d(out_channels, affine=True)
        self.silu2 = nn.SiLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)

        self.residual_conn = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1) \
            if in_channels != out_channels else nn.Identity()

        self.time_embed = nn.Sequential(
            nn.Linear(time_embed_dim, out_channels),
            nn.SiLU()
        )

    def forward(self, X, time_embed):
        residual = X
        X = self.norm1(X)
        X = self.silu1(X)
        X = self.conv1(X)
        X = self.dropout(X)

        X += self.time_embed(time_embed).unsqueeze(-1).unsqueeze(-1)

        X = self.norm2(X)
        X = self.silu2(X)
        X = self.conv2(X)

        if self.residual_conn is not None:
            residual = self.residual_conn(residual)

        X += residual
        return X


class Downsample(nn.Module):
    """Downsampling layer using strided convolution."""

    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=0)

    def forward(self, X):
        X = F.pad(X, (0, 1, 0, 1), mode="constant", value=0)
        X = self.conv(X)
        return X


class Upsample(nn.Module):
    """Upsampling layer using interpolation and convolution."""

    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.ConvTranspose2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

    def forward(self, X):
        X = F.interpolate(X, scale_factor=2.0, mode="nearest")
        X = self.conv(X)
        return X
