from __future__ import annotations

import torch


def complementary_element_mask(
    x: torch.Tensor, mask_ratio: float = 0.5, training: bool = True,
    *, generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create complementary masks for window tensor [N, C, W]."""
    if training:
        draw = torch.rand(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        ma = (draw > float(mask_ratio)).float()
    else:
        # deterministic alternating time mask, same for every batch element/channel
        n, c, w = x.shape
        base = torch.arange(w, device=x.device).view(1, 1, w)
        ma = ((base % 2) == 0).float().expand(n, c, w)
    mb = 1.0 - ma
    return ma, mb
