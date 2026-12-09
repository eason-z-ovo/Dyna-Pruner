"""DynaPruner: wraps any spatio-temporal backbone into a co-pruning model.

Pipeline (paper Fig. 1):
    X --g_mask--> S --> (data_mask, model_mask, I)
    X_sparse = X * data_mask   -->  backbone(X_sparse, model_mask)  -->  Y_hat
The unified loss is computed in the training engine from (Y_hat, S, I).
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from .backbones import build_backbone
from ..pruning import MaskGenerator, CollaborativePruner


class DynaPruner(nn.Module):
    """Model-agnostic dynamic co-pruning wrapper.

    Args:
        in_shape:   (T, C, H, W).
        backbone:   backbone name ("simvp").
        hidden:     backbone base width (== #prunable units).
        gen_hidden: mask-generator width.
        data_keep:  1 - s_d.
        model_keep: 1 - s_w.
    forward(x, hard) -> (y_hat, S, importance, data_mask, model_mask).
    """

    def __init__(self, in_shape, backbone: str = "simvp", hidden: int = 32,
                 gen_hidden: int = 16, data_keep: float = 0.3,
                 model_keep: float = 0.3):
        super().__init__()
        t, c, h, w = in_shape
        self.in_shape = in_shape
        self.backbone = build_backbone(backbone, in_shape, hidden)
        self.mask_gen = MaskGenerator(in_ch=t * c, hidden=gen_hidden)
        self.pruner = CollaborativePruner(
            n_units=self.backbone.n_gate_units,
            data_keep=data_keep, model_keep=model_keep,
        )

    def forward(self, x: torch.Tensor, hard: bool = False
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                           torch.Tensor, torch.Tensor]:
        b, t, c, h, w = x.shape
        x_flat = x.reshape(b, t * c, h, w)
        s = self.mask_gen(x_flat)                        # [B,1,H,W]  (Eq.3)
        d_mask, m_mask, importance = self.pruner(s, hard=hard)

        x_sparse = x * d_mask.unsqueeze(1)               # X ⊙ M_data  (broadcast T,C)
        y_hat = self.backbone(x_sparse, model_mask=m_mask)
        return y_hat, s, importance, d_mask, m_mask


def build_model(cfg) -> DynaPruner:
    m, d = cfg.model, cfg.data
    in_shape = (d.in_len, d.channels, d.height, d.width)
    return DynaPruner(
        in_shape=in_shape, backbone=m.backbone, hidden=m.hidden,
        gen_hidden=m.gen_hidden, data_keep=1.0 - m.data_sparsity,
        model_keep=1.0 - m.model_sparsity,
    )
