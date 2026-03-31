"""UNet architecture for LDM noise prediction"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import SpatialAttention
from .residual import ResidualBlock, Downsample, Upsample


class UNet(nn.Module):
    """
    UNet for noise prediction in latent diffusion.

    Args:
        time_embed_dim: Dimension of time embedding (default: 512)
        max_step: Maximum diffusion steps (default: 1000)
        num_groups: Number of groups for InstanceNorm (default: 8)
        in_channels: Number of input channels (default: 4)
        out_channels: Number of output channels (default: 4)
    """

    def __init__(
        self,
        time_embed_dim=512,
        max_step=1000,
        num_groups=8,
        in_channels=4,
        out_channels=4
    ):
        super(UNet, self).__init__()
        self.Input_conv = nn.Conv2d(in_channels, 128, kernel_size=3, stride=1, padding=1)

        # Encoder
        self.ResidualBlock1 = ResidualBlock(128, 128, time_embed_dim, num_groups)
        self.SpatialAttention1 = SpatialAttention(128)
        self.ResidualBlock2 = ResidualBlock(128, 128, time_embed_dim, num_groups)
        self.SpatialAttention2 = SpatialAttention(128)
        self.Downsample1 = Downsample(128)

        self.ResidualBlock3 = ResidualBlock(128, 256, time_embed_dim, num_groups)
        self.SpatialAttention3 = SpatialAttention(256)
        self.ResidualBlock4 = ResidualBlock(256, 256, time_embed_dim, num_groups)
        self.SpatialAttention4 = SpatialAttention(256)
        self.Downsample2 = Downsample(256)

        self.ResidualBlock5 = ResidualBlock(256, 512, time_embed_dim, num_groups)
        self.SpatialAttention5 = SpatialAttention(512)
        self.ResidualBlock6 = ResidualBlock(512, 512, time_embed_dim, num_groups)
        self.SpatialAttention6 = SpatialAttention(512)
        self.Downsample3 = Downsample(512)

        # Middle
        self.ResidualBlock7 = ResidualBlock(512, 512, time_embed_dim, num_groups)
        self.ResidualBlock8 = ResidualBlock(512, 512, time_embed_dim, num_groups)
        self.ResidualBlock9 = ResidualBlock(512, 512, time_embed_dim, num_groups)
        self.SpatialAttention7 = SpatialAttention(512)
        self.ResidualBlock10 = ResidualBlock(512, 512, time_embed_dim, num_groups)
        self.ResidualBlock11 = ResidualBlock(1024, 512, time_embed_dim, num_groups)
        self.ResidualBlock12 = ResidualBlock(1024, 512, time_embed_dim, num_groups)
        self.ResidualBlock13 = ResidualBlock(1024, 512, time_embed_dim, num_groups)

        # Decoder
        self.Upsample1 = Upsample(512)
        self.ResidualBlock14 = ResidualBlock(1024, 512, time_embed_dim, num_groups)
        self.SpatialAttention8 = SpatialAttention(512)
        self.ResidualBlock15 = ResidualBlock(1024, 512, time_embed_dim, num_groups)
        self.SpatialAttention9 = SpatialAttention(512)
        self.ResidualBlock16 = ResidualBlock(768, 512, time_embed_dim, num_groups)
        self.SpatialAttention10 = SpatialAttention(512)
        self.Upsample2 = Upsample(512)

        self.ResidualBlock17 = ResidualBlock(768, 256, time_embed_dim, num_groups)
        self.SpatialAttention11 = SpatialAttention(256)
        self.ResidualBlock18 = ResidualBlock(512, 256, time_embed_dim, num_groups)
        self.SpatialAttention12 = SpatialAttention(256)
        self.ResidualBlock19 = ResidualBlock(384, 256, time_embed_dim, num_groups)
        self.SpatialAttention13 = SpatialAttention(256)
        self.Upsample3 = Upsample(256)

        self.ResidualBlock20 = ResidualBlock(384, 128, time_embed_dim, num_groups)
        self.SpatialAttention14 = SpatialAttention(128)
        self.ResidualBlock21 = ResidualBlock(256, 128, time_embed_dim, num_groups)
        self.SpatialAttention15 = SpatialAttention(128)
        self.ResidualBlock22 = ResidualBlock(256, 128, time_embed_dim, num_groups)
        self.SpatialAttention16 = SpatialAttention(128)

        self.Norm = nn.GroupNorm(num_groups=num_groups, num_channels=128, eps=1e-6)
        self.Output_conv = nn.Conv2d(128, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, X, time_embed, switch=False):
        """
        Forward pass.

        Args:
            X: Input tensor [B, C, H, W]
            time_embed: Time embedding tensor [B, time_embed_dim]
            switch: If True, offloads intermediate tensors to CPU to save VRAM

        Returns:
            Predicted noise tensor [B, C, H, W]
        """
        X_dep0 = self.Input_conv(X)
        if switch:
            X = X.to("cpu")

        # Encoder
        X_dep1 = self.ResidualBlock1(X_dep0, time_embed)
        if switch:
            X_dep0 = X_dep0.to("cpu")
        X_dep1 = self.SpatialAttention1(X_dep1)

        X_dep2 = self.ResidualBlock2(X_dep1, time_embed)
        if switch:
            X_dep1 = X_dep1.to("cpu")
        X_dep2 = self.SpatialAttention2(X_dep2)

        X_dep3 = self.Downsample1(X_dep2)
        if switch:
            X_dep2 = X_dep2.to("cpu")

        X_dep4 = self.ResidualBlock3(X_dep3, time_embed)
        if switch:
            X_dep3 = X_dep3.to("cpu")
        X_dep4 = self.SpatialAttention3(X_dep4)

        X_dep5 = self.ResidualBlock4(X_dep4, time_embed)
        if switch:
            X_dep4 = X_dep4.to("cpu")
        X_dep5 = self.SpatialAttention4(X_dep5)

        X_dep6 = self.Downsample2(X_dep5)
        if switch:
            X_dep5 = X_dep5.to("cpu")

        X_dep7 = self.ResidualBlock5(X_dep6, time_embed)
        if switch:
            X_dep6 = X_dep6.to("cpu")
        X_dep7 = self.SpatialAttention5(X_dep7)

        X_dep8 = self.ResidualBlock6(X_dep7, time_embed)
        if switch:
            X_dep7 = X_dep7.to("cpu")
        X_dep8 = self.SpatialAttention6(X_dep8)

        X_dep9 = self.Downsample3(X_dep8)
        if switch:
            X_dep8 = X_dep8.to("cpu")

        # Middle
        X_dep10 = self.ResidualBlock7(X_dep9, time_embed)
        if switch:
            X_dep9 = X_dep9.to("cpu")
        X_dep11 = self.ResidualBlock8(X_dep10, time_embed)
        if switch:
            X_dep10 = X_dep10.to("cpu")
        X_dep12 = self.ResidualBlock9(X_dep11, time_embed)
        X_dep12 = self.SpatialAttention7(X_dep12)
        X_dep12 = self.ResidualBlock10(X_dep12, time_embed)
        X_dep11 = self.ResidualBlock11(torch.cat([X_dep11, X_dep12], dim=1), time_embed)
        if switch:
            del X_dep12
            X_dep10 = X_dep10.to("cuda")
        X_dep10 = self.ResidualBlock12(torch.cat([X_dep10, X_dep11], dim=1), time_embed)
        if switch:
            del X_dep11
            X_dep9 = X_dep9.to("cuda")
        X_dep9 = self.ResidualBlock13(torch.cat([X_dep9, X_dep10], dim=1), time_embed)
        if switch:
            del X_dep10

        # Decoder
        X_dep9 = self.Upsample1(X_dep9)
        if switch:
            X_dep8 = X_dep8.to("cuda")
        X_dep8 = self.ResidualBlock14(torch.cat([X_dep8, X_dep9], dim=1), time_embed)
        if switch:
            del X_dep9
        X_dep8 = self.SpatialAttention8(X_dep8)
        if switch:
            X_dep7 = X_dep7.to("cuda")
        X_dep7 = self.ResidualBlock15(torch.cat([X_dep7, X_dep8], dim=1), time_embed)
        if switch:
            del X_dep8
        X_dep7 = self.SpatialAttention9(X_dep7)
        X_dep7 = self.SpatialAttention9(X_dep7)
        if switch:
            X_dep6 = X_dep6.to("cuda")
        X_dep6 = self.ResidualBlock16(torch.cat([X_dep6, X_dep7], dim=1), time_embed)
        if switch:
            del X_dep7
        X_dep6 = self.SpatialAttention10(X_dep6)
        X_dep6 = self.Upsample2(X_dep6)
        if switch:
            X_dep5 = X_dep5.to("cuda")
        X_dep5 = self.ResidualBlock17(torch.cat([X_dep5, X_dep6], dim=1), time_embed)
        if switch:
            del X_dep6
        X_dep5 = self.SpatialAttention11(X_dep5)
        X_dep5 = self.SpatialAttention11(X_dep5)
        if switch:
            X_dep4 = X_dep4.to("cuda")
        X_dep4 = self.ResidualBlock18(torch.cat([X_dep4, X_dep5], dim=1), time_embed)
        if switch:
            del X_dep5
        X_dep4 = self.SpatialAttention12(X_dep4)
        X_dep4 = self.SpatialAttention12(X_dep4)
        if switch:
            X_dep3 = X_dep3.to("cuda")
        X_dep3 = self.ResidualBlock19(torch.cat([X_dep3, X_dep4], dim=1), time_embed)
        if switch:
            del X_dep4
        X_dep3 = self.SpatialAttention13(X_dep3)
        X_dep3 = self.Upsample3(X_dep3)
        if switch:
            X_dep2 = X_dep2.to("cuda")
        X_dep2 = self.ResidualBlock20(torch.cat([X_dep2, X_dep3], dim=1), time_embed)
        if switch:
            del X_dep3
        X_dep2 = self.SpatialAttention14(X_dep2)
        if switch:
            X_dep1 = X_dep1.to("cuda")
        X_dep1 = self.ResidualBlock21(torch.cat([X_dep1, X_dep2], dim=1), time_embed)
        if switch:
            del X_dep2
        X_dep1 = self.SpatialAttention15(X_dep1)
        if switch:
            X_dep0 = X_dep0.to("cuda")
        X_dep0 = self.ResidualBlock22(torch.cat([X_dep0, X_dep1], dim=1), time_embed)
        if switch:
            del X_dep1
        X_dep0 = self.SpatialAttention16(X_dep0)

        if switch:
            X = X.to("cuda")
        X = X_dep0
        if switch:
            X_dep0 = X_dep0.to("cuda")

        X = self.Norm(X)
        X = self.Output_conv(X)
        return X

    def init_weights(self):
        """Initialize weights using Xavier uniform."""
        def init_func(m):
            if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.fill_(0.01)
        self.apply(init_func)
