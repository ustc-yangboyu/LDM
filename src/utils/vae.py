"""VAE utilities for LDM"""

import torch
from diffusers import AutoencoderKL
from PIL import Image

from ..data.transforms import preprocess_image as _preprocess_image, tensor_to_image as _tensor_to_image
from ..model.diffusion import LATENT_SCALE


def load_vae(vae_path, device, torch_dtype=torch.float32):
    """
    Load VAE model from pretrained path.

    Args:
        vae_path: Path to VAE model
        device: Device to load model to
        torch_dtype: Data type (default: torch.float32)

    Returns:
        AutoencoderKL model
    """
    vae = AutoencoderKL.from_pretrained(
        vae_path,
        torch_dtype=torch_dtype,
        use_safetensors=True
    ).to(device)

    # Freeze VAE parameters
    for param in vae.parameters():
        param.requires_grad = False

    return vae


def encode_image(vae, image_path, device):
    """
    Encode an image to latent space.

    Args:
        vae: VAE model
        image_path: Path to image
        device: Device to use

    Returns:
        Latent representation
    """
    image_tensor = _preprocess_image(image_path).to(device)
    with torch.no_grad():
        latent = vae.encode(image_tensor).latent_dist.sample()
        latent = latent * LATENT_SCALE
    return latent


def decode_latent(vae, latent, device):
    """
    Decode a latent representation to image.

    Args:
        vae: VAE model
        latent: Latent tensor
        device: Device to use

    Returns:
        Decoded image as PIL Image
    """
    with torch.no_grad():
        scaled_latents = latent / LATENT_SCALE
        reconstructed = vae.decode(scaled_latents).sample
    return _tensor_to_image(reconstructed)


def preprocess_image(image_path, size=512):
    """
    Preprocess an image for VAE encoding.

    Args:
        image_path: Path to image
        size: Target size (default: 512)

    Returns:
        Preprocessed image tensor
    """
    return _preprocess_image(image_path, size)
