"""Diffusion utilities for LDM"""

import math
import torch
import torch.nn.functional as F

# VAE latent scaling factor
LATENT_SCALE = 0.18215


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


def create_time_embedding(pe, t, device):
    """
    Get positional encoding for given timesteps.

    Args:
        pe: Positional encoding tensor [max_step, time_embed_dim]
        t: Timestep tensor
        device: Device to use

    Returns:
        Positional encodings for the given timesteps
    """
    return pe[t].to(device)


def timestep_embedding(t, dim, max_period=10000):
    """
    Create sinusoidal timestep embeddings.

    Args:
        t: Timesteps tensor [B]
        dim: Embedding dimension
        max_period: Maximum period for sinusoidal embedding

    Returns:
        Embeddings [B, dim]
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    )
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def encode_text(time_step, pe):
    """
    Get positional encoding for given timesteps.

    Args:
        time_step: Tensor of timesteps
        pe: Positional encoding tensor [max_step, time_embed_dim]

    Returns:
        Positional encodings for the given timesteps
    """
    return pe[time_step]


def cosine_beta_schedule(timesteps, s=0.008):
    """
    Generate cosine beta schedule for diffusion timesteps.

    Args:
        timesteps: Number of diffusion timesteps
        s: Smoothing parameter (default: 0.008)

    Returns:
        betas: Beta values for each timestep
        alphas_cumprod: Cumulative product of alphas
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999), alphas_cumprod


def create_positional_encoding(max_step, time_embed_dim):
    """
    Create sinusoidal positional encoding.

    Args:
        max_step: Maximum number of timesteps
        time_embed_dim: Dimension of time embedding

    Returns:
        pe: Positional encoding tensor [max_step, time_embed_dim]
    """
    pe = torch.zeros(max_step, time_embed_dim, dtype=torch.float32)
    for pos in range(max_step):
        for i in range(0, time_embed_dim, 2):
            pe[pos, i] = math.sin(pos / (10000 ** (i / time_embed_dim)))
            pe[pos, i + 1] = math.cos(pos / (10000 ** ((i + 1) / time_embed_dim)))
    return pe


def add_noise(img, time_step, noise, alphas_cumprod, device):
    """
    Add noise to image at given timesteps.

    Args:
        img: Input image tensor
        time_step: Timestep tensor
        noise: Noise tensor to add
        alphas_cumprod: Cumulative product of alphas
        device: Device to use

    Returns:
        noised_img: Noised image
        alpha0: sqrt(alphas_cumprod[time_step])
        alpha1: sqrt(1 - alphas_cumprod[time_step])
    """
    alphas = 1. - (alphas_cumprod[1:] / alphas_cumprod[:-1]) if alphas_cumprod.dim() == 1 else None

    if alphas_cumprod.dim() == 1:
        Alpha0 = torch.sqrt(alphas_cumprod)
        Alpha1 = torch.sqrt(1. - alphas_cumprod)
    else:
        Alpha0 = torch.sqrt(alphas_cumprod)
        Alpha1 = torch.sqrt(1. - alphas_cumprod)

    alpha0 = Alpha0[time_step].unsqueeze(1).unsqueeze(2).unsqueeze(3).to(device)
    alpha1 = Alpha1[time_step].unsqueeze(1).unsqueeze(2).unsqueeze(3).to(device)

    noised_img = alpha0 * img + alpha1 * noise
    return noised_img, alpha0, alpha1


def preprocess_timesteps(num_samples, max_step, device):
    """
    Preprocess random timesteps for training.

    Args:
        num_samples: Number of samples needed
        max_step: Maximum diffusion step
        device: Device to use

    Returns:
        Tensor of random timesteps [num_samples, max_step]
    """
    ID = torch.arange(max_step)
    preprocessed = []
    for _ in range(num_samples):
        indices = torch.randperm(ID.size(0))
        preprocessed.append(ID[torch.randperm(ID.size(0))].unsqueeze(0))
    return torch.cat(preprocessed, dim=0).to(device)
