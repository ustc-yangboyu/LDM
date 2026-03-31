"""Trainer class for LDM with logging and progress bars"""

import torch
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm
import logging
from datetime import datetime

from ..model.diffusion import cosine_beta_schedule, LATENT_SCALE, timestep_embedding
from ..utils.visualization import LossAnimator


class Trainer:
    """
    Trainer for LDM with full state management, logging, and progress bars.

    Args:
        model: UNet or DiT model
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        train_loader: Training data loader
        test_loader: Test data loader
        device: Device to use (cuda or cpu)
        save_dir: Directory to save checkpoints (default: "model")
        use_amp: Use automatic mixed precision (default: True)
        logger: Logger instance (default: None)
        time_embed_dim: Time embedding dimension (default: 512)
    """

    def __init__(
        self,
        model,
        optimizer,
        scheduler,
        train_loader: DataLoader,
        test_loader: DataLoader,
        device,
        save_dir="model",
        use_amp=True,
        logger=None,
        time_embed_dim=512
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.save_dir = save_dir
        self.use_amp = use_amp
        self.logger = logger
        self.time_embed_dim = time_embed_dim

        # AMP scaler
        self.scaler = GradScaler('cuda') if use_amp else None

        # Training state
        self.current_epoch = 0
        self.global_step = 0

        # Diffusion parameters
        self.max_step = 1000
        betas, alphas_cumprod = cosine_beta_schedule(self.max_step)
        self.alphas_cumprod = alphas_cumprod.to(device)

        # Loss animator for visualization
        self.animator = None

    def _log(self, message):
        """Log message to logger and print."""
        if self.logger:
            self.logger.info(message)
        print(message)

    def _init_weights(self):
        """Initialize model weights."""
        self.model.apply(self._init_weights_func)

    @staticmethod
    def _init_weights_func(m):
        """Weight initialization function."""
        import torch.nn as nn
        if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                m.bias.data.fill_(0.01)

    def _data_maker(self, img, time_step):
        """
        Add noise to image at given timesteps.

        Args:
            img: Input image tensor
            time_step: Timestep tensor

        Returns:
            noised_img: Noised image
            time_embed: Time embedding
            noise: Added noise
        """
        noise = torch.randn_like(img).to(self.device)
        alpha0 = torch.sqrt(self.alphas_cumprod[time_step]).unsqueeze(1).unsqueeze(2).unsqueeze(3)
        alpha1 = torch.sqrt(1 - self.alphas_cumprod[time_step]).unsqueeze(1).unsqueeze(2).unsqueeze(3)
        alpha0 = alpha0.to(img.dtype).to(self.device)
        alpha1 = alpha1.to(img.dtype).to(self.device)
        noised_img = alpha0 * img + alpha1 * noise

        # Create proper time embedding using sinusoidal timestep embedding
        time_embed = timestep_embedding(time_step, self.time_embed_dim, max_period=10000).to(self.device)

        return noised_img, noise, time_embed

    def train(
        self,
        num_epochs,
        accumulate_steps=64,
        init_weights=True,
        save_interval=10
    ):
        """
        Train the model.

        Args:
            num_epochs: Number of epochs to train
            accumulate_steps: Gradient accumulation steps (default: 64)
            init_weights: Initialize weights before training (default: True)
            save_interval: Save checkpoint every N epochs (default: 10)

        Returns:
            self.model: Trained model
        """
        if init_weights:
            self._init_weights()

        self.model.to(self.device)
        self.model.train()
        self.optimizer.zero_grad()  # Initialize gradients before first epoch
        self._log(f"Start training for {num_epochs} epochs...")

        # Create animator if available
        try:
            self.animator = LossAnimator(
                xlabel='epoch',
                legend=['train loss', 'test loss']
            )
        except Exception:
            self.animator = None

        for epoch in range(num_epochs):
            self.current_epoch = epoch
            self.model.train()
            epoch_loss = 0.0
            num_batches = 0
            accum_count = 0  # Track gradient accumulation across epochs

            # Training progress bar
            pbar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch + 1}/{num_epochs}",
                ncols=120
            )

            for batch_idx, batch in enumerate(pbar):
                latents = batch['latent'].to(self.device)
                batch_size = latents.shape[0]

                # Generate random timesteps
                time_steps = torch.randint(
                    0, self.max_step, (batch_size,), device=self.device
                )

                # Add noise and get proper time embedding
                noised_img, noise, time_embed = self._data_maker(latents, time_steps)

                # Forward pass with AMP
                with autocast('cuda', enabled=self.use_amp):
                    outputs = self.model(noised_img, time_embed)
                    loss = F.mse_loss(outputs, noise) / accumulate_steps

                # Backward pass
                if self.scaler:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                epoch_loss += loss.item() * accumulate_steps
                num_batches += 1
                accum_count += 1

                # Update weights every accumulate_steps
                if accum_count >= accumulate_steps:
                    if self.scaler:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1
                    accum_count = 0  # Reset counter after optimizer step

                # Update progress bar
                pbar.set_postfix({
                    'loss': f'{loss.item() * accumulate_steps:.4f}',
                    'lr': f'{self.scheduler.get_last_lr()[0]:.2e}'
                })

            # Remaining gradients (accum_count < accumulate_steps) carry over to next epoch
            # DO NOT zero grad here, gradients will continue accumulating in next epoch

            # Compute average training loss
            avg_train_loss = epoch_loss / max(num_batches, 1)

            # Evaluate on test set
            avg_test_loss = self._evaluate()

            # Update animator
            if self.animator:
                self.animator.add(epoch + 1, (avg_train_loss, avg_test_loss))

            # Log epoch results
            self._log(
                f"Epoch {epoch + 1}/{num_epochs} - "
                f"Train Loss: {avg_train_loss:.4f}, "
                f"Test Loss: {avg_test_loss:.4f}, "
                f"LR: {self.scheduler.get_last_lr()[0]:.2e}"
            )

            # Save checkpoint
            if (epoch + 1) % save_interval == 0:
                self.save_checkpoint(epoch + 1)

        self._log("Training completed!")
        return self.model

    def _evaluate(self):
        """Evaluate model on test set."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in self.test_loader:
                latents = batch['latent'].to(self.device)
                actual_batch_size = latents.shape[0]
                time_steps = torch.randint(
                    0, self.max_step, (actual_batch_size,), device=self.device
                )

                noised_img, noise, time_embed = self._data_maker(latents, time_steps)

                outputs = self.model(noised_img, time_embed)
                total_loss += F.mse_loss(outputs, noise).item()
                num_batches += 1

        self.model.train()
        return total_loss / max(num_batches, 1)

    def save_checkpoint(self, epoch, filename=None):
        """Save training checkpoint."""
        import os
        os.makedirs(self.save_dir, exist_ok=True)

        if filename is None:
            filename = f"checkpoint_epoch_{epoch}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pth"

        filepath = os.path.join(self.save_dir, filename)

        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "epoch": epoch,
            "global_step": self.global_step,
            "timestamp": datetime.now().isoformat(),
        }

        if self.scaler:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        torch.save(checkpoint, filepath)
        self._log(f"Checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath):
        """Load training checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.current_epoch = checkpoint.get("epoch", 0)
        self.global_step = checkpoint.get("global_step", 0)

        if self.scaler and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        self._log(f"Checkpoint loaded from {filepath}")
        return self.current_epoch
