"""Residual Evidence Aggregation with frozen TRAIN statistics."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _finite_matrix(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or not array.size or not np.isfinite(array).all():
        raise ValueError(f'{name} must be a nonempty finite 2D matrix')
    return array


def fit_median_mad(reference):
    """Fit pooled window statistics, with equal product weights for fixed M.

    Only training-reference energies belong in this interface. NumPy's median
    averages the two central observations for an even number of elements.
    """
    reference = _finite_matrix(reference, 'Training reference')
    center = float(np.median(reference))
    mad = float(np.median(np.abs(reference - center)))
    scale = mad * 1.482602218505602
    if not np.isfinite(scale):
        raise ValueError('Training-reference MAD scale must be finite')
    return dict(center=center, mad=mad, scale=max(scale, 1e-6),
                n_products=reference.shape[0], n_windows=reference.shape[1])


def continuous_scores(u1, u2, calibrations):
    """Return real product scores [B] and signed-log stream means [B,2]."""
    u1, u2 = _finite_matrix(u1, 'u1'), _finite_matrix(u2, 'u2')
    if u1.shape != u2.shape or len(calibrations) != 2:
        raise ValueError('Matching window matrices and exactly two calibrations required')
    streams = []
    for energy, stats in zip([u1, u2], calibrations):
        center, scale = float(stats['center']), float(stats['scale'])
        if not np.isfinite([center, scale]).all() or scale <= 0:
            raise ValueError('Finite center and positive finite scale required')
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            z = (energy - center) / scale
        if not np.isfinite(z).all():
            raise ValueError('Nonfinite standardized energy; no fallback is allowed')
        streams.append((np.sign(z) * np.log1p(np.abs(z))).mean(axis=1))
    stream_scores = np.column_stack(streams)
    scores = .2 * stream_scores[:, 0] + .8 * stream_scores[:, 1]
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite continuous product scores')
    return scores, stream_scores


class ResidualEvidenceAggregator(nn.Module):
    """Rows hold (midpoint median, scaled MAD) for u1 and u2 respectively."""

    def __init__(self):
        super().__init__()
        self.register_buffer("stats", torch.zeros(2, 2, dtype=torch.float64))

    def calibrations(self):
        if (self.stats.dtype != torch.float64 or not torch.isfinite(self.stats).all()
                or (self.stats[:, 1] < 1e-6).any()):
            raise ValueError("Expected fitted FP64 TRAIN calibration. Run fit_reference first")
        return [dict(center=m, scale=s) for m, s in self.stats.tolist()]

    def forward(self, u1: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
        """Use exactly the same FP64 window reduction as the release evaluator."""
        score, _ = continuous_scores(u1.detach().cpu().numpy(), u2.detach().cpu().numpy(),
                                     self.calibrations())
        return torch.from_numpy(score).to(u1.device)
