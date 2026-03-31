"""Visualization wrapper for Show.py Animator"""

import sys
import os

# Add parent directory to path to import Show
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from Show import Animator


class LossAnimator:
    """
    Wrapper around Show.Animator for training visualization.

    Args:
        xlabel: X-axis label (default: 'epoch')
        ylabel: Y-axis label (default: 'loss')
        xlim: X-axis limits (default: None)
        ylim: Y-axis limits (default: None)
        legend: Legend entries (default: None)
        figsize: Figure size (default: (3.5, 2.5))
    """

    def __init__(
        self,
        xlabel='epoch',
        ylabel='loss',
        xlim=None,
        ylim=None,
        legend=None,
        figsize=(3.5, 2.5)
    ):
        self.animator = Animator(
            xlabel=xlabel,
            ylabel=ylabel,
            legend=legend,
            xlim=xlim,
            ylim=ylim,
            figsize=figsize
        )

    def add(self, x, losses):
        """
        Add data point to the animator.

        Args:
            x: X-axis value (epoch)
            losses: List of [train_loss, test_loss] or just [train_loss]
        """
        if isinstance(losses, tuple):
            self.animator.add(x, list(losses))
        else:
            self.animator.add(x, [losses])

    def show(self):
        """Show the animator figure."""
        self.animator.show()

    def close(self):
        """Close the animator figure."""
        self.animator.close()
