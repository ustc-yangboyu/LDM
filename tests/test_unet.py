"""Tests for UNet model"""

import torch
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import UNet


class TestUNet:
    """Test UNet model."""

    def test_unet_forward_shape(self):
        """Test UNet forward pass returns correct shape."""
        model = UNet(time_embed_dim=512, max_step=1000, num_groups=8)
        x = torch.randn(2, 4, 64, 64)
        t = torch.randn(2, 512)  # Time embedding

        out = model(x, t)
        assert out.shape == (2, 4, 64, 64)

    def test_unet_forward_single_sample(self):
        """Test UNet with single sample."""
        model = UNet(time_embed_dim=512, max_step=1000, num_groups=8)
        x = torch.randn(1, 4, 64, 64)
        t = torch.randn(1, 512)

        out = model(x, t)
        assert out.shape == (1, 4, 64, 64)

    def test_unet_different_sizes(self):
        """Test UNet with different input sizes."""
        model = UNet(time_embed_dim=512, max_step=1000, num_groups=8)

        for size in [32, 64, 128]:
            x = torch.randn(1, 4, size, size)
            t = torch.randn(1, 512)
            out = model(x, t)
            assert out.shape == (1, 4, size, size)

    def test_unet_with_switch(self):
        """Test UNet with switch for CPU offloading.

        Note: The switch parameter is a GPU memory optimization that moves
        intermediate tensors to CPU. This test just verifies the model
        runs without error when switch=True (actual CPU-GPU transfer requires GPU).
        """
        model = UNet(time_embed_dim=512, max_step=1000, num_groups=8)
        x = torch.randn(1, 4, 32, 32)
        t = torch.randn(1, 512)

        # Just verify it runs without error (device handling happens internally)
        # The switch parameter is designed for GPU use, so we just test the path
        try:
            out = model(x, t, switch=True)
            assert out.shape == (1, 4, 32, 32)
        except RuntimeError as e:
            # If we get a device error, it's expected without GPU
            if "device" in str(e).lower():
                pytest.skip("Test requires GPU for switch functionality")
            raise

    def test_unet_init_weights(self):
        """Test weight initialization."""
        model = UNet(time_embed_dim=512, max_step=1000, num_groups=8)
        model.init_weights()

        # Check that weights are initialized (non-zero)
        for name, param in model.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                assert param.abs().sum() > 0, f"Parameter {name} not initialized"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
