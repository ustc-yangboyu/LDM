"""Tests for WarmupCosineLR scheduler"""

import torch
import torch.nn as nn
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training import WarmupCosineLR, MuonAdamW


class TestWarmupCosineLR:
    """Test WarmupCosineLR scheduler."""

    def test_scheduler_warmup_phase(self):
        """Test scheduler in warmup phase."""
        model = nn.Linear(10, 10)
        opt = torch.optim.Adam(model.parameters(), lr=0.1)
        scheduler = WarmupCosineLR(opt, warmup_steps=10, max_steps=100)

        # In warmup phase, lr should increase linearly
        initial_lr = scheduler.get_lr()[0]
        scheduler.step()
        next_lr = scheduler.get_lr()[0]

        assert next_lr > initial_lr
        assert initial_lr == pytest.approx(0.0)

    def test_scheduler_cosine_phase(self):
        """Test scheduler in cosine phase."""
        model = nn.Linear(10, 10)
        opt = torch.optim.Adam(model.parameters(), lr=0.1)
        scheduler = WarmupCosineLR(opt, warmup_steps=10, max_steps=100)

        # Jump to cosine phase
        scheduler.last_epoch = 50

        lr = scheduler.get_lr()[0]
        assert lr > 0
        assert lr < 0.1

    def test_scheduler_completes_cosine(self):
        """Test scheduler completes full cosine annealing."""
        model = nn.Linear(10, 10)
        opt = torch.optim.Adam(model.parameters(), lr=0.1)
        scheduler = WarmupCosineLR(opt, warmup_steps=10, max_steps=100, eta_min=0.0)

        # Jump to end
        scheduler.last_epoch = 100

        lr = scheduler.get_lr()[0]
        assert lr == pytest.approx(0.0, abs=1e-5)

    def test_scheduler_with_eta_min(self):
        """Test scheduler with minimum learning rate."""
        model = nn.Linear(10, 10)
        opt = torch.optim.Adam(model.parameters(), lr=0.1)
        scheduler = WarmupCosineLR(opt, warmup_steps=10, max_steps=100, eta_min=1e-6)

        # Jump to end
        scheduler.last_epoch = 100

        lr = scheduler.get_lr()[0]
        assert lr >= 1e-6


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
