"""Checkpoint utilities for LDM"""

import torch
import os
from datetime import datetime


def save_checkpoint(model, optimizer, scheduler, scaler, epoch, save_dir, filename=None, config=None):
    """
    Save training checkpoint.

    Args:
        model: Model to save
        optimizer: Optimizer state
        scheduler: Scheduler state
        scaler: GradScaler state (can be None)
        epoch: Current epoch
        save_dir: Directory to save to
        filename: Optional custom filename
        config: Optional config dict to save with checkpoint
    """
    os.makedirs(save_dir, exist_ok=True)

    if filename is None:
        filename = f"unet_model_epoch{epoch}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pth"

    filepath = os.path.join(save_dir, filename)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "timestamp": datetime.now().isoformat(),
    }

    if scaler is not None:
        checkpoint["scaler_state_dict"] = scaler.state_dict()

    if config is not None:
        checkpoint["config"] = config

    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")
    return filepath


def load_checkpoint(filepath, model, optimizer=None, scheduler=None, scaler=None, device='cuda'):
    """
    Load training checkpoint.

    Args:
        filepath: Path to checkpoint file
        model: Model to load state into
        optimizer: Optional optimizer to load state into
        scheduler: Optional scheduler to load state into
        scaler: Optional GradScaler to load state into
        device: Device to map checkpoint to

    Returns:
        dict: Checkpoint info including 'epoch'
    """
    checkpoint = torch.load(filepath, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    print(f"Checkpoint loaded from {filepath}")
    return {
        "epoch": checkpoint.get("epoch", 0),
        "timestamp": checkpoint.get("timestamp", "unknown"),
        "config": checkpoint.get("config", None)
    }
