"""SimVP-style CNN backbone for spatio-temporal prediction  (paper baseline [7]).

A compact encoder-translator-decoder that maps [B, T, C, H, W] -> [B, T, C, H, W].
The first encoder stage exposes ``n_gate_units`` channels that the Dyna-Pruner
Model Mask gates, realizing input-aware structured (filter) pruning.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)
        self.norm = nn.GroupNorm(1, cout)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class SimVP(nn.Module):
    """Minimal SimVP.

    Args:
        in_shape: (T, C, H, W).
        hidden:   base channel width. The first encoder conv outputs ``hidden``
                  channels == the number of prunable units gated by the model mask.
    forward(x, model_mask=None):
        x          : [B, T, C, H, W]
        model_mask : [B, hidden] optional channel gate applied after stage-1.
    """

    def __init__(self, in_shape, hidden: int = 32):
        super().__init__()
        t, c, h, w = in_shape
        self.t, self.c = t, c
        self.hidden = hidden
        cin = t * c

        self.enc1 = ConvBlock(cin, hidden)               # gated stage
        self.enc2 = ConvBlock(hidden, hidden * 2)
        self.mid = nn.Sequential(
            ConvBlock(hidden * 2, hidden * 2),
            ConvBlock(hidden * 2, hidden * 2),
        )
        self.dec2 = ConvBlock(hidden * 2, hidden)
        self.dec1 = ConvBlock(hidden, hidden)
        self.head = nn.Conv2d(hidden, cin, 1)

    @property
    def n_gate_units(self) -> int:
        return self.hidden

    def forward(self, x: torch.Tensor,
                model_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, c, h, w = x.shape
        z = x.reshape(b, t * c, h, w)

        z = self.enc1(z)                                 # [B, hidden, H, W]
        if model_mask is not None:
            # input-aware structured pruning: gate stage-1 channels
            z = z * model_mask.view(b, self.hidden, 1, 1)
        z = self.enc2(z)
        z = self.mid(z)
        z = self.dec2(z)
        z = self.dec1(z)
        out = self.head(z)                               # [B, T*C, H, W]
        return out.reshape(b, t, c, h, w)


def build_backbone(name: str, in_shape, hidden: int) -> nn.Module:
    name = name.lower()
    if name == "simvp":
        return SimVP(in_shape, hidden)
    raise ValueError(f"unknown backbone: {name} (available: simvp)")
