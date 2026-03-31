"""Tests for diffusion utilities"""

import torch
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model.diffusion import (
    cosine_beta_schedule,
    add_noise,
    create_positional_encoding,
    LATENT_SCALE
)


class TestCosineBetaSchedule:
    """Test cosine beta schedule."""

    def test_cosine_schedule_shape(self):
        """Test that schedule returns correct shapes."""
        timesteps = 1000
        betas, alphas = cosine_beta_schedule(timesteps)

        assert betas.shape == (timesteps,)
        assert alphas.shape == (timesteps + 1,)

    def test_cosine_schedule_values(self):
        """Test that betas are in valid range."""
        timesteps = 1000
        betas, alphas = cosine_beta_schedule(timesteps)

        assert betas.min() >= 0.0001
        assert betas.max() <= 0.9999
        assert alphas.min() >= 0
        assert alphas.max() <= 1

    def test_cosine_schedule_sum(self):
        """Test that alphas are properly normalized."""
        timesteps = 1000
        betas, alphas = cosine_beta_schedule(timesteps)

        # First alpha should be 1.0
        assert alphas[0] == pytest.approx(1.0)


class TestAddNoise:
    """Test noise addition."""

    def test_add_noise_shape(self):
        """Test that noised image has same shape."""
        img = torch.randn(1, 4, 64, 64)
        noise = torch.randn_like(img)
        time_step = torch.tensor([500])
        alphas_cumprod = torch.linspace(1, 0, 1001)

        noised, alpha0, alpha1 = add_noise(img, time_step, noise, alphas_cumprod, 'cpu')

        assert noised.shape == img.shape
        assert alpha0.shape[0] == 1  # batch dimension
        assert alpha1.shape[0] == 1

    def test_add_noise_deterministic(self):
        """Test that same inputs produce same outputs."""
        img = torch.randn(1, 4, 64, 64)
        noise = torch.randn(1, 4, 64, 64)
        time_step = torch.tensor([500])
        alphas_cumprod = torch.linspace(1, 0, 1001)

        noised1, _, _ = add_noise(img, time_step, noise, alphas_cumprod, 'cpu')
        noised2, _, _ = add_noise(img, time_step, noise, alphas_cumprod, 'cpu')

        assert torch.allclose(noised1, noised2)


class TestPositionalEncoding:
    """Test positional encoding."""

    def test_pe_shape(self):
        """Test PE has correct shape."""
        pe = create_positional_encoding(max_step=1000, time_embed_dim=512)
        assert pe.shape == (1000, 512)

    def test_pe_dtype(self):
        """Test PE has correct dtype."""
        pe = create_positional_encoding(max_step=1000, time_embed_dim=512)
        assert pe.dtype == torch.float32

    def test_pe_range(self):
        """Test PE values are in valid range."""
        pe = create_positional_encoding(max_step=1000, time_embed_dim=512)
        assert pe.min() >= -1.0
        assert pe.max() <= 1.0


class TestLatentScale:
    """Test latent scale constant."""

    def test_latent_scale_value(self):
        """Test latent scale is correct."""
        assert LATENT_SCALE == 0.18215


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
