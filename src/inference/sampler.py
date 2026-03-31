"""Diffusion sampler for LDM inference"""

import torch
import torch.nn.functional as F
from tqdm import tqdm
import math

from ..model.diffusion import cosine_beta_schedule, create_positional_encoding, LATENT_SCALE


def ddpm_sample(model, latent, max_step=1000, pe=None, time_embed_dim=512, device='cuda', save_dir=None):
    """
    DDPM sampling (reverse diffusion process).

    Args:
        model: Trained UNet model
        latent: Initial latent tensor [B, C, H, W]
        max_step: Maximum diffusion steps (default: 1000)
        pe: Positional encoding tensor (default: None, will be created)
        time_embed_dim: Time embedding dimension (default: 512)
        device: Device to use (default: 'cuda')
        save_dir: Directory to save intermediate results (default: None)

    Returns:
        Denoised latent tensor
    """
    model.eval()

    # Create positional encoding if not provided
    if pe is None:
        pe = create_positional_encoding(max_step, time_embed_dim).to(device)

    # Get diffusion schedule
    betas, alphas_cumprod = cosine_beta_schedule(max_step)
    betas = betas.to(device)
    alphas = 1.0 - betas
    alphas_cumprod = alphas_cumprod.to(device)

    # Start from random noise (already in latent space)
    X = latent.to(device)

    with torch.no_grad():
        for i in tqdm(range(max_step - 1, -1, -1), desc="DDPM Sampling", ncols=100):
            # Get time embedding
            time_embed = pe[i].unsqueeze(0).expand(X.shape[0], -1)

            # Predict noise
            predicted_noise = model(X, time_embed)

            # Compute alpha values
            alpha = alphas[i]
            alpha_cumprod = alphas_cumprod[i]
            beta = betas[i]

            # Compute previous sample
            if i > 0:
                noise = torch.randn_like(X)
                X = (X - torch.sqrt(1 - alpha_cumprod) * predicted_noise) / torch.sqrt(alpha)
                X = torch.sqrt(alpha) * X + torch.sqrt(1 - alpha) * noise
            else:
                X = (X - torch.sqrt(1 - alpha_cumprod) * predicted_noise) / torch.sqrt(alpha)

            # Normalize
            X = (X - X.mean()) / (X.std() + 1e-8)

            # Save intermediate result
            if save_dir is not None:
                import os
                os.makedirs(save_dir, exist_ok=True)
                # Note: Need to implement tensor_to_image for latent visualization
                # This would require VAE decoding which should be done externally

    return X


def ddim_sample(
    model,
    latent,
    max_step=1000,
    num_steps=50,
    eta=0.0,
    pe=None,
    time_embed_dim=512,
    device='cuda',
    save_dir=None
):
    """
    DDIM sampling (faster alternative to DDPM).

    Args:
        model: Trained UNet model
        latent: Initial latent tensor [B, C, H, W]
        max_step: Maximum diffusion steps (default: 1000)
        num_steps: Number of sampling steps (default: 50)
        eta: DDIM eta parameter (0 = deterministic, 1 = same as DDPM) (default: 0.0)
        pe: Positional encoding tensor (default: None, will be created)
        time_embed_dim: Time embedding dimension (default: 512)
        device: Device to use (default: 'cuda')
        save_dir: Directory to save intermediate results (default: None)

    Returns:
        Denoised latent tensor
    """
    model.eval()

    # Create positional encoding if not provided
    if pe is None:
        pe = create_positional_encoding(max_step, time_embed_dim).to(device)

    # Get diffusion schedule
    betas, alphas_cumprod = cosine_beta_schedule(max_step)
    betas = betas.to(device)
    alphas = 1.0 - betas
    alphas_cumprod = alphas_cumprod.to(device)

    # Create DDIM step sequence
    step_ratio = max_step // num_steps
    timesteps = torch.arange(0, max_step, step_ratio).long().to(device)

    # Start from random noise
    X = latent.to(device)

    with torch.no_grad():
        for i, t in enumerate(tqdm(timesteps, desc="DDIM Sampling", ncols=100)):
            # Get time embedding
            time_embed = pe[t].unsqueeze(0).expand(X.shape[0], -1)

            # Predict noise
            predicted_noise = model(X, time_embed)

            # Compute alpha values
            alpha_cumprod_t = alphas_cumprod[t]
            alpha_cumprod_prev = alphas_cumprod[timesteps[i + 1]] if i + 1 < len(timesteps) else alphas_cumprod[0]

            # Compute predicted original sample
            predicted_x0 = (X - torch.sqrt(1 - alpha_cumprod_t) * predicted_noise) / torch.sqrt(alpha_cumprod_t)

            # Compute direction pointing to x_t
            alpha_prev = alphas[timesteps[i + 1]] if i + 1 < len(timesteps) else alphas[0]
            pred_original_sample = torch.sqrt(alpha_cumprod_prev) * predicted_x0
            pred_sample_direction = torch.sqrt(1 - alpha_cumprod_prev) * predicted_noise

            # Compute previous sample
            X = pred_original_sample + pred_sample_direction

            # Add noise for non-deterministic sampling
            if eta > 0:
                noise = torch.randn_like(X)
                sigma = eta * torch.sqrt((1 - alpha_cumprod_prev) / (1 - alpha_cumprod_t)) * torch.sqrt(1 - alpha_cumprod_t / alpha_cumprod_prev)
                X = X + sigma * noise

    return X


def encode_text(time_step, pe):
    """
    Get time embedding for given timestep.

    Args:
        time_step: Timestep value
        pe: Positional encoding tensor

    Returns:
        Time embedding
    """
    return pe[time_step]
