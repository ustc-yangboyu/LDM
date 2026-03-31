#!/usr/bin/env python3
"""Inference script for LDM"""

import argparse
import torch
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import DiT
from src.model.diffusion import create_positional_encoding
from src.inference import ddpm_sample, ddim_sample
from src.utils import load_checkpoint, load_vae
from src.data.transforms import tensor_to_image


def parse_args():
    parser = argparse.ArgumentParser(description='Run LDM inference')
    parser.add_argument('--vae_path', type=str, default='./sd-vae-ft-mse', help='Path to VAE model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='./output', help='Directory for output images')
    parser.add_argument('--num_samples', type=int, default=1, help='Number of samples to generate')
    parser.add_argument('--max_step', type=int, default=1000, help='Maximum diffusion steps')
    parser.add_argument('--sampler', type=str, default='ddpm', choices=['ddpm', 'ddim'], help='Sampling method')
    parser.add_argument('--ddim_steps', type=int, default=50, help='Number of DDIM steps')
    parser.add_argument('--eta', type=float, default=0.0, help='DDIM eta parameter')
    parser.add_argument('--latent_h', type=int, default=64, help='Latent height')
    parser.add_argument('--latent_w', type=int, default=64, help='Latent width')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda or cpu)')
    parser.add_argument('--time_embed_dim', type=int, default=384, help='Time embedding dimension')
    parser.add_argument('--num_groups', type=int, default=8, help='Number of groups')
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Using device: {args.device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load VAE
    print(f"Loading VAE from {args.vae_path}")
    vae = load_vae(args.vae_path, args.device)
    vae.eval()

    # Create model (DiT)
    print("Creating DiT model")
    model = DiT(
        patch_size=2,
        hidden_dim=args.time_embed_dim,
        depth=12,
        num_heads=6,
        out_channels=4
    )

    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    load_checkpoint(args.checkpoint, model, device=args.device)
    model = model.to(args.device)
    model.eval()

    # Create positional encoding
    print(f"Creating positional encoding (max_step={args.max_step}, dim={args.time_embed_dim})")
    pe = create_positional_encoding(args.max_step, args.time_embed_dim).to(args.device)

    # Generate samples
    print(f"Generating {args.num_samples} samples using {args.sampler} sampling")
    for i in range(args.num_samples):
        print(f"\n--- Sample {i + 1}/{args.num_samples} ---")

        # Start from random noise
        latent = torch.randn(1, 4, args.latent_h, args.latent_w)

        if args.sampler == 'ddpm':
            denoised = ddpm_sample(
                model, latent, max_step=args.max_step, pe=pe,
                time_embed_dim=args.time_embed_dim, device=args.device
            )
        else:
            denoised = ddim_sample(
                model, latent, max_step=args.max_step, num_steps=args.ddim_steps,
                eta=args.eta, pe=pe, time_embed_dim=args.time_embed_dim, device=args.device
            )

        # Decode with VAE
        print("Decoding with VAE")
        with torch.no_grad():
            scaled_latents = denoised / 0.18215
            reconstructed = vae.decode(scaled_latents).sample

        # Save image
        image = tensor_to_image(reconstructed)
        output_path = os.path.join(args.output_dir, f"sample_{i + 1}.png")
        image.save(output_path)
        print(f"Saved to {output_path}")

    print("\nDone!")


if __name__ == '__main__':
    main()
