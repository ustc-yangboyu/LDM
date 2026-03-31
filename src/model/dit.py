"""DiT (Diffusion Transformer) architecture for LDM noise prediction"""

import torch
import torch.nn as nn
import math
from einops import rearrange


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    Generate 1D sinusoidal position embeddings from grid.

    Args:
        embed_dim: Dimension of the embedding
        pos: Array of positions

    Returns:
        pos_embed: Position embeddings [len(pos), embed_dim]
    """
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=torch.float64)
    omega /= embed_dim / 2.
    omega = 1. / (10000 ** omega)

    pos = pos.reshape(-1).float()
    out = torch.einsum('m,d->md', pos, omega)

    emb_sin = torch.sin(out)
    emb_cos = torch.cos(out)

    emb = torch.cat([emb_sin, emb_cos], dim=1)
    return emb


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    """
    Generate 2D sinusoidal position embeddings from grid.

    Args:
        embed_dim: Dimension of the embedding (must be even)
        grid: Tuple of (H, W) position arrays

    Returns:
        pos_embed: Position embeddings [H*W, embed_dim]
    """
    assert embed_dim % 2 == 0
    H, W = grid
    assert embed_dim % 2 == 0

    pos_h = torch.arange(H, dtype=torch.float64)
    pos_w = torch.arange(W, dtype=torch.float64)

    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, pos_h)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, pos_w)

    emb = torch.cat([emb_h.unsqueeze(1).repeat(1, W, 1),
                     emb_w.unsqueeze(0).repeat(H, 1, 1)], dim=2)
    emb = emb.reshape(H * W, embed_dim)
    return emb


def modulate(x, shift, scale):
    """
    Apply AdaLN modulation: x * (1 + scale) + shift

    Args:
        x: Input tensor [..., dim]
        shift: Shift tensor [..., dim]
        scale: Scale tensor [..., dim]

    Returns:
        Modulated tensor
    """
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class PatchEmbed(nn.Module):
    """
    Convert image into patches and project to embedding dimension.

    Uses Conv2d as patchify operation.
    """

    def __init__(self, patch_size=2, in_channels=4, embed_dim=384):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        B, C, H, W = x.shape
        # Conv2d patchification
        x = self.proj(x)  # [B, embed_dim, H/p, W/p]
        x = x.flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]
        return x


class FinalLayer(nn.Module):
    """
    Final layer that predicts the noise for each patch.
    """

    def __init__(self, hidden_dim, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.proj = nn.Linear(hidden_dim, patch_size * patch_size * out_channels)
        self.patch_size = patch_size
        self.out_channels = out_channels

    def unpatchify(self, x):
        """Convert patch sequence back to image.

        Args:
            x: Input tensor [B, T, p*p*C] - already projected
        """
        B, T, _ = x.shape
        H = W = int(T ** 0.5)
        assert H * W == T

        x = x.reshape(B, H, W, self.patch_size, self.patch_size, self.out_channels)
        x = x.permute(0, 5, 1, 3, 2, 4)  # [B, C, H, p, W, p]
        x = x.reshape(B, self.out_channels, H * self.patch_size, W * self.patch_size)
        return x

    def forward(self, x):
        x = self.norm_final(x)
        x = self.proj(x)  # [B, T, p*p*C]
        x = self.unpatchify(x)
        return x


class MLP(nn.Module):
    """FFN layer with GELU activation."""

    def __init__(self, in_features, hidden_features, out_features=None, bias=True):
        super().__init__()
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class DiTBlock(nn.Module):
    """
    Single DiT block with AdaLN-Zero modulation.

    Architecture:
        Input -> AdaLN modulation -> LayerNorm -> Attention -> Residual
                    -> AdaLN modulation -> LayerNorm -> FFN -> Residual -> Output
    """

    def __init__(self, hidden_dim, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.mlp_ratio = mlp_ratio

        # AdaLN-Zero modulation: predict shift, scale, gate from time embedding
        self.norm1 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=1e-6)

        # AdaLN-Zero: 3*hidden_dim for shift, scale, and gate
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim)
        )

        # Attention
        self.attn_dropout = nn.Dropout(dropout)
        # Use memory-efficient attention
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=False)
        self.proj = nn.Linear(hidden_dim, hidden_dim)

        # FFN
        mlp_hidden_dim = int(hidden_dim * mlp_ratio)
        self.mlp = MLP(hidden_dim, mlp_hidden_dim)

        # Attention dropout
        self.attn_dropout = nn.Dropout(dropout)

        # Initialize adaLN modulation weights to zero for better gradient flow
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self, x, time_embed):
        # Get AdaLN modulation parameters
        # adaLN_modulation outputs: [B, 3*hidden_dim]
        modulation = self.adaLN_modulation(time_embed)  # [B, 6*hidden_dim]
        shift_msa, scale_msa, gate_msa = modulation.chunk(3, dim=1)

        # Self-attention with modulation
        x_norm = self.norm1(x)
        x_modulated = modulate(x_norm, shift_msa, scale_msa)

        # Multi-head attention
        B, N, D = x.shape
        qkv = self.qkv(x_modulated).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, num_heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Use scaled dot product attention (memory-efficient)
        x_attn = torch.nn.functional.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
            is_causal=False
        )
        x_attn = x_attn.transpose(1, 2).reshape(B, N, D)
        x_attn = self.proj(x_attn)
        x_attn = self.attn_dropout(x_attn)

        # Apply gate and residual
        x = x + gate_msa.unsqueeze(1) * x_attn

        # FFN with AdaLN-Zero
        modulation_out = self.adaLN_modulation(time_embed)
        shift_mlp, scale_mlp, gate_mlp = modulation_out.chunk(3, dim=1)

        x_norm = self.norm2(x)
        x_modulated = modulate(x_norm, shift_mlp, scale_mlp)
        x_mlp = self.mlp(x_modulated)
        x_mlp = gate_mlp.unsqueeze(1) * x_mlp

        x = x + x_mlp

        return x


class DiT(nn.Module):
    """
    DiT (Diffusion Transformer) for noise prediction in latent diffusion.

    Architecture:
        1. Patchify: Convert latent image to patches
        2. Position embedding: Add sinusoidal/linear position embeddings
        3. DiT blocks: Process through transformer blocks with time conditioning
        4. Final layer: Project back to image space

    Args:
        patch_size: Size of each patch (default: 2)
        in_channels: Number of input channels (default: 4, VAE latent channels)
        hidden_dim: Hidden dimension for transformer (default: 384)
        depth: Number of DiT blocks (default: 12)
        num_heads: Number of attention heads (default: 6)
        mlp_ratio: FFN expansion ratio (default: 4.0)
        out_channels: Number of output channels (default: 4)
        dropout: Dropout rate (default: 0.0)
        time_embed_dim: Dimension of input time embedding (default: 384)
    """

    def __init__(
        self,
        patch_size=2,
        in_channels=4,
        hidden_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        out_channels=4,
        dropout=0.0,
        time_embed_dim=None
    ):
        super().__init__()
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.num_heads = num_heads
        self.out_channels = out_channels
        self.time_embed_dim = time_embed_dim or hidden_dim

        # Patch embedding
        self.patch_embed = PatchEmbed(patch_size, in_channels, hidden_dim)

        # Position embedding - will be computed dynamically based on input size
        # We still store a placeholder for torch.nn.Parameter registration
        self.register_buffer('pos_embed', torch.zeros(1, 1, hidden_dim), persistent=False)

        # Time embedding projection (from time_embed_dim to hidden_dim)
        self.time_embed_proj = nn.Linear(self.time_embed_dim, hidden_dim)

        # DiT blocks
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])

        # Final layer
        self.final_layer = FinalLayer(hidden_dim, patch_size, out_channels)

        # Initialize weights
        self.init_weights()

    def _get_pos_embed(self, H, W):
        """Get position embeddings for given H, W grid size."""
        # Compute 2D sincos position embeddings
        pos_embed = get_2d_sincos_pos_embed_from_grid(self.hidden_dim, (H, W))
        return pos_embed.float()

    def init_weights(self):
        """Initialize weights using standard initialization."""
        def _init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.apply(_init)

        # Zero-initialize the final layer output projection for better gradient flow
        nn.init.zeros_(self.final_layer.proj.weight)
        nn.init.zeros_(self.final_layer.proj.bias)

    def forward(self, x, time_embed):
        """
        Forward pass.

        Args:
            x: Input tensor [B, C, H, W] - VAE latent
            time_embed: Time embedding tensor [B, time_embed_dim]

        Returns:
            Predicted noise tensor [B, C, H, W]
        """
        B, C, H, W = x.shape

        # Patchify and embed
        x = self.patch_embed(x)  # [B, num_patches, hidden_dim]
        _, N, D = x.shape  # N = (H//p) * (W//p)

        # Compute position embedding based on actual grid size
        H_p = H // self.patch_size
        W_p = W // self.patch_size
        pos_embed = self._get_pos_embed(H_p, W_p).to(x.device)  # [N, D]
        x = x + pos_embed.unsqueeze(0)  # [B, N, D]

        # Project time embedding to hidden_dim
        time_embed = self.time_embed_proj(time_embed)  # [B, hidden_dim]

        # Process through DiT blocks
        for block in self.blocks:
            x = block(x, time_embed)

        # Final layer
        x = self.final_layer(x)

        return x

    def forward_with_cfg(self, x, time_embed, cfg_scale=1.0):
        """
        Forward pass with classifier-free guidance.

        Args:
            x: Input tensor [B, C, H, W]
            time_embed: Time embedding [B, time_embed_dim]
            cfg_scale: Classifier-free guidance scale

        Returns:
            Predicted noise with guidance applied
        """
        raise NotImplementedError("CFG not implemented yet")


class TimeEmbedding(nn.Module):
    """
    Sinusoidal time embedding module.

    Projects scalar timesteps to a high-dimensional representation.
    """

    def __init__(self, dim, max_steps=1000):
        super().__init__()
        self.dim = dim
        self.max_steps = max_steps

        # Two-layer MLP for time embedding
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim)
        )

        # Initialize with sinusoidal base
        self._init()

    def _init(self):
        """Initialize time embedding projection."""
        # The base sinusoidal embedding is created externally
        # This MLP transforms it
        nn.init.zeros_(self.mlp[0].weight)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x):
        return self.mlp(x)
