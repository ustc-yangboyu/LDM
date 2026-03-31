"""Tests for MuonAdamW optimizer"""

import torch
import torch.nn as nn
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training import MuonAdamW


class TestMuonAdamW:
    """Test MuonAdamW optimizer."""

    def test_optimizer_step(self):
        """Test that optimizer updates parameters."""
        model = nn.Linear(10, 10)
        opt = MuonAdamW(model.parameters(), lr=1e-4)

        before = list(model.parameters())[0].clone()

        loss = model(torch.randn(1, 10)).sum()
        loss.backward()
        opt.step()

        after = list(model.parameters())[0]
        assert not torch.allclose(before, after)

    def test_optimizer_zero_grad(self):
        """Test that gradients are zeroed after step."""
        model = nn.Linear(10, 10)
        opt = MuonAdamW(model.parameters(), lr=1e-4)

        loss = model(torch.randn(1, 10)).sum()
        loss.backward()
        opt.step()
        opt.zero_grad()

        for p in model.parameters():
            assert p.grad is None or p.grad.abs().sum() == 0

    def test_optimizer_with_different_lrs(self):
        """Test optimizer with different learning rates."""
        for lr in [1e-3, 1e-4, 1e-5]:
            model = nn.Linear(10, 10)
            opt = MuonAdamW(model.parameters(), lr=lr)

            loss = model(torch.randn(1, 10)).sum()
            loss.backward()
            opt.step()

            # Should not raise
            assert True

    def test_optimizer_with_weight_decay(self):
        """Test optimizer with weight decay."""
        model = nn.Linear(10, 10)
        opt = MuonAdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

        before = model.weight.clone()
        loss = model(torch.randn(1, 10)).sum()
        loss.backward()
        opt.step()

        # Weight should have decayed
        assert model.weight.abs().sum() < before.abs().sum()

    def test_optimizer_state_initialization(self):
        """Test that optimizer state is properly initialized."""
        model = nn.Linear(10, 10)
        opt = MuonAdamW(model.parameters(), lr=1e-4)

        # Do a step
        loss = model(torch.randn(1, 10)).sum()
        loss.backward()
        opt.step()

        # Check state exists
        for p in model.parameters():
            state = opt.state[p]
            assert 'step' in state
            assert 'm' in state
            assert 'v' in state
            assert 'muon_m' in state


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
