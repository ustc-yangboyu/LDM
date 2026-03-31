"""Tests for SpatialAttention"""

import torch
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import SpatialAttention


class TestSpatialAttention:
    """Test SpatialAttention module."""

    def test_attention_shape(self):
        """Test attention output shape matches input."""
        attn = SpatialAttention(channels=128, num_heads=4)
        x = torch.randn(2, 128, 32, 32)
        out = attn(x)
        assert out.shape == x.shape

    def test_attention_single_head(self):
        """Test attention with single head."""
        attn = SpatialAttention(channels=64, num_heads=1)
        x = torch.randn(1, 64, 16, 16)
        out = attn(x)
        assert out.shape == x.shape

    def test_attention_multiple_heads(self):
        """Test attention with multiple heads."""
        attn = SpatialAttention(channels=256, num_heads=8)
        x = torch.randn(2, 256, 32, 32)
        out = attn(x)
        assert out.shape == x.shape

    def test_attention_gradient(self):
        """Test that gradients flow through attention."""
        attn = SpatialAttention(channels=128, num_heads=4)
        x = torch.randn(2, 128, 32, 32, requires_grad=True)
        out = attn(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None
        assert x.grad.shape == x.shape


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
