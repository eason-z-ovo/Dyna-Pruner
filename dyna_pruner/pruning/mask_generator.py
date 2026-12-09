"""Mask Generator g_mask(X; phi)  (paper Sec. 2.3.1, Eq. 3).

A lightweight convolutional network conditioned on the dense input X that
produces a per-location Importance Score Map S in [0, 1]^{H x W}. S is the
single source from which BOTH the data mask and the model mask are derived,
which is what makes the co-pruning "synergistic" (Sec. 2.3.2).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MaskGenerator(nn.Module):
    """Input-conditioned importance-score generator.

    Args:
        in_ch:  channels of the (flattened T*C) input.
        hidden: width of the lightweight conv trunk.
    forward(x_flat) : [B, T*C, H, W] -> S : [B, 1, H, W] in [0, 1].
    """

    def __init__(self, in_ch: int, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1),
            nn.GroupNorm(1, hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, 1, 1),
        )

    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x_flat))          # S in [0,1], Eq.3
