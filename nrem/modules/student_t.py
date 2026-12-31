"""Student-t robust energy.

    ρ_ν(δ) = (ν+1)/2 · log(1 + ‖δ‖²_mean / ν)

where ‖·‖²_mean = mean over the last dimension, so the energy scale is
independent of descriptor / residual dimension. Non-negative by construction.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class StudentTEnergy(nn.Module):
    """Non-negative robust energy based on the Student-t log-density.

    Parameters
    ----------
    nu : float
        Degrees of freedom. Lower values give heavier tails (more robust).
        Default 4.0 balances robustness with sensitivity to large deviations.
    """

    def __init__(self, nu: float = 4.0):
        super().__init__()
        self.nu = float(nu)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        """Mean-reduced squared distance followed by Student-t compression."""
        dist2 = (delta ** 2).mean(dim=-1)
        energy = 0.5 * (self.nu + 1.0) * torch.log1p(dist2 / self.nu)
        return torch.clamp_min(energy, 0.0)
