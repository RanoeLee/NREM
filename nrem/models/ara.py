"""Asymmetric Residual Anchoring on frozen SRE consensus descriptors."""
from __future__ import annotations

import torch
from torch import nn

from ..modules.student_t import StudentTEnergy


class AsymmetricResidualAnchoring(nn.Module):
    """One FP32 anchor. No learned predictor or temporal context."""

    def __init__(self, d_model: int = 128, nu: float = 4.0):
        super().__init__()
        self.energy = StudentTEnergy(nu)
        self.register_buffer("mu_ref", torch.zeros(d_model, dtype=torch.float32))

    @torch.no_grad()
    def estimate(self, random_views: torch.Tensor) -> torch.Tensor:
        """Pool all TRAIN products and windows, taking the lower median per feature."""
        if (random_views.ndim != 3 or not random_views.numel()
                or random_views.shape[-1] != self.mu_ref.numel()
                or random_views.dtype != torch.float32 or not torch.isfinite(random_views).all()):
            raise ValueError("Expected finite FP32 TRAIN descriptors [products, windows, features]")
        pooled = random_views.flatten(0, 1)
        return pooled.median(dim=0).values

    @torch.no_grad()
    def forward(self, alternating: torch.Tensor) -> torch.Tensor:
        """Score independent deterministic windows against the fitted anchor."""
        if alternating.ndim != 3 or alternating.shape[-1] != self.mu_ref.numel():
            raise ValueError("Expected [products, windows, features] descriptors")
        return self.energy(alternating - self.mu_ref)
