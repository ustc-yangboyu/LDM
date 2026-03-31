#!/usr/bin/env python3
"""Encode dataset to latents"""

import argparse
import torch
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import LatentDataset
from src.utils import load_vae


def parse_args():
    parser = argparse.ArgumentParser(description='Encode dataset to latents')
    parser.add_argument('--vae_path', type=str, default='./sd-vae-ft-mse', help='Path to VAE model')
    parser.add_argument('--data_dir', type=str, default='./dataset', help='Path to training images')
    parser.add_argument('--save_dir', type=str, default='./latent_img', help='Directory to save latents')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda or cpu)')
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Using device: {args.device}")

    # Load VAE
    print(f"Loading VAE from {args.vae_path}")
    vae = load_vae(args.vae_path, args.device)
    vae.eval()

    # Create dataset (will encode and cache latents)
    print(f"Encoding images from {args.data_dir}")
    dataset = LatentDataset(
        image_dir=args.data_dir,
        vae_model=vae,
        save_dir=args.save_dir
    )

    print(f"\nEncoded {len(dataset)} images")
    print(f"Latent shape: {dataset.latents.shape}")
    print(f"Latents saved to: {dataset.latent_save_path}")


if __name__ == '__main__':
    main()
