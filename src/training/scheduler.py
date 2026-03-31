"""Learning rate scheduler for LDM"""

import torch
from torch.optim.lr_scheduler import _LRScheduler
from typing import List


class WarmupCosineLR(_LRScheduler):
    """
    Linear warmup + Cosine annealing learning rate scheduler.

    Args:
        optimizer: Optimizer instance
        warmup_steps: Number of warmup steps
        max_steps: Total training steps
        eta_min: Minimum learning rate (default: 0.0)
        last_epoch: Last epoch (default: -1)
    """

    def __init__(
        self,
        optimizer,
        warmup_steps: int,
        max_steps: int,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ):
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        if self.last_epoch < self.warmup_steps:
            # Warmup phase: linear increase
            lr = [base_lr * self.last_epoch / self.warmup_steps for base_lr in self.base_lrs]
        else:
            # Cosine annealing phase
            progress = (self.last_epoch - self.warmup_steps) / (self.max_steps - self.warmup_steps)
            progress_tensor = torch.tensor(progress, dtype=torch.float32)
            lr = [
                self.eta_min + (base_lr - self.eta_min) * (1 + torch.cos(progress_tensor * torch.pi)) / 2
                for base_lr in self.base_lrs
            ]
        return lr
