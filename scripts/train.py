#!/usr/bin/env python3
"""Training script for LDM with DiT or UNet backbone"""

import argparse
import torch
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import UNet, DiT, timestep_embedding
from src.data import create_data_loaders
from src.training import MuonAdamW, WarmupCosineLR, Trainer
from src.utils import load_vae, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description='Train LDM')
    parser.add_argument('--vae_path', type=str, default='./sd-vae-ft-mse', help='Path to VAE model')
    parser.add_argument('--data_dir', type=str, default='./dataset', help='Path to training images')
    parser.add_argument('--save_dir', type=str, default='./model', help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='./logs', help='Directory for logs')
    parser.add_argument('--latent_dir', type=str, default='./latent_img', help='Directory for cached latents')
    parser.add_argument('--batch_size', type=int, default=2, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--accumulate_steps', type=int, default=64, help='Gradient accumulation steps')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader workers')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda or cpu)')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--save_interval', type=int, default=10, help='Save checkpoint every N epochs')
    parser.add_argument('--test_split', type=float, default=0.015, help='Test split ratio')
    # Model selection
    parser.add_argument('--model', type=str, default='dit', choices=['unet', 'dit'],
                        help='Model architecture (dit recommended for 16GB VRAM)')
    # UNet parameters
    parser.add_argument('--time_embed_dim', type=int, default=512, help='Time embedding dimension for UNet')
    parser.add_argument('--max_step', type=int, default=1000, help='Maximum diffusion steps')
    parser.add_argument('--num_groups', type=int, default=8, help='Number of groups for InstanceNorm')
    # DiT parameters
    parser.add_argument('--dit_hidden_dim', type=int, default=384, help='Hidden dimension for DiT')
    parser.add_argument('--dit_depth', type=int, default=12, help='Number of DiT blocks')
    parser.add_argument('--dit_num_heads', type=int, default=6, help='Number of attention heads for DiT')
    return parser.parse_args()


def main():
    args = parse_args()

    # Setup logger
    logger = get_logger('ldm-train', log_dir=args.log_dir)
    logger.info(f"Starting training with args: {args}")

    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Load VAE
    logger.info(f"Loading VAE from {args.vae_path}")
    vae = load_vae(args.vae_path, device)
    vae.eval()

    # Create data loaders
    logger.info(f"Creating data loaders from {args.data_dir}")
    train_loader, test_loader = create_data_loaders(
        image_dir=args.data_dir,
        vae_model=vae,
        batch_size=args.batch_size,
        test_split=args.test_split,
        num_workers=args.num_workers
    )

    # Create model based on selection
    if args.model == 'dit':
        logger.info(f"Creating DiT model (hidden_dim={args.dit_hidden_dim}, depth={args.dit_depth}, num_heads={args.dit_num_heads})")
        model = DiT(
            patch_size=2,
            hidden_dim=args.dit_hidden_dim,
            depth=args.dit_depth,
            num_heads=args.dit_num_heads,
            out_channels=4
        )
        time_embed_dim = args.dit_hidden_dim  # DiT uses hidden_dim for time embedding
    else:
        logger.info("Creating UNet model")
        model = UNet(
            time_embed_dim=args.time_embed_dim,
            max_step=args.max_step,
            num_groups=args.num_groups
        )
        time_embed_dim = args.time_embed_dim

    # Create optimizer
    logger.info(f"Creating MuonAdamW optimizer (lr={args.lr}, weight_decay={args.weight_decay})")
    optimizer = MuonAdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
        muon_momentum=0.95
    )

    # Create scheduler
    total_steps = len(train_loader) * args.num_epochs * 10 // args.accumulate_steps
    warmup_steps = total_steps // 10
    logger.info(f"Creating WarmupCosineLR (total_steps={total_steps}, warmup_steps={warmup_steps})")
    scheduler = WarmupCosineLR(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        max_steps=total_steps,
        eta_min=1e-7
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        save_dir=args.save_dir,
        use_amp=True,
        logger=logger,
        time_embed_dim=time_embed_dim
    )

    # Resume from checkpoint if specified
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Train
    logger.info("Starting training")
    model = trainer.train(
        num_epochs=args.num_epochs,
        accumulate_steps=args.accumulate_steps,
        init_weights=True,
        save_interval=args.save_interval
    )

    # Save final model
    logger.info("Training completed, saving final checkpoint")
    trainer.save_checkpoint(args.num_epochs, filename='final_model.pth')

    logger.info("Done!")


if __name__ == '__main__':
    main()
