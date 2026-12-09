"""Collaborative pruning: derive data mask & model mask from a shared score S.

Implements the synergy/synchronization of paper Sec. 2.3.2:

  * Data Mask   : from S directly.  Train = soft (X * S); Infer = hard (STE).
  * Model Mask  : input-aware structured pruning. A per-filter "weighted
                  importance" I_k is computed by pooling S over each unit's
                  receptive field; units whose I_k is low get pruned.

Because both masks come from the *same* S, a region judged unimportant and the
computational units that process it are pruned *together* — the core driver of
Dyna-Pruner's accuracy-efficiency trade-off (Sec. 3.4 ablation).
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ste import ste_binarize, ste_topk_mask


class CollaborativePruner(nn.Module):
    """Turns an importance-score map S into (data_mask, model_mask, I).

    Args:
        n_units:    number of prunable structural units K (e.g. conv filters
                    of the first stage the model mask gates).
        data_keep:  1 - s_d, fraction of spatial locations to keep at inference.
        model_keep: 1 - s_w, fraction of structural units to keep.
        hard:       if True (inference), apply exact top-k STE masks; else soft.
    """

    def __init__(self, n_units: int, data_keep: float = 0.3,
                 model_keep: float = 0.3):
        super().__init__()
        self.n_units = n_units
        self.data_keep = data_keep
        self.model_keep = model_keep
        # learnable projection from spatial score stats -> per-unit importance
        self.unit_proj = nn.Linear(1, n_units)

    def data_mask(self, s: torch.Tensor, hard: bool) -> torch.Tensor:
        """s : [B, 1, H, W] -> data mask same shape.

        Train: soft mask = S (smooth gradients).
        Infer: hard mask via exact top-k STE at (1 - s_d) keep ratio.
        """
        if not hard:
            return s
        # per-sample top-k over spatial locations
        b = s.shape[0]
        masks = []
        for i in range(b):
            masks.append(ste_topk_mask(s[i], self.data_keep))
        return torch.stack(masks, 0)

    def unit_importance(self, s: torch.Tensor) -> torch.Tensor:
        """Weighted importance I_k per structural unit (paper Sec. 2.3.2).

        Pool S to a global descriptor, then project to K unit scores and
        squash to [0, 1]. Higher I_k => the unit processes important regions.
        s : [B, 1, H, W] -> I : [B, K].
        """
        pooled = F.adaptive_avg_pool2d(s, 1).reshape(s.shape[0], 1)  # [B,1]
        return torch.sigmoid(self.unit_proj(pooled))                # [B, K]

    def model_mask(self, importance: torch.Tensor, hard: bool) -> torch.Tensor:
        """importance : [B, K] -> model mask [B, K].

        Train: soft gate = I. Infer: exact top-k STE at (1 - s_w) keep ratio,
        computed on the batch-mean importance so a single sparse computational
        path is shared across the batch.
        """
        if not hard:
            return importance
        mean_imp = importance.mean(0)                               # [K]
        gate = ste_topk_mask(mean_imp, self.model_keep)             # [K]
        return gate.unsqueeze(0).expand_as(importance)

    def forward(self, s: torch.Tensor, hard: bool = False
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (data_mask [B,1,H,W], model_mask [B,K], importance I [B,K])."""
        importance = self.unit_importance(s)
        d_mask = self.data_mask(s, hard)
        m_mask = self.model_mask(importance, hard)
        return d_mask, m_mask, importance
