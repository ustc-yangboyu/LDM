"""Inference components for LDM"""
from .sampler import ddpm_sample, ddim_sample

__all__ = [
    "ddpm_sample",
    "ddim_sample",
]
