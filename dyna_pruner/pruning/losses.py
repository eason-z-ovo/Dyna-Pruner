"""Unified multi-objective loss  L_total  (paper Sec. 2.4.1, Eq. 4).

    L_total = L_task + lambda_d * ||S||_1 + lambda_w * ||I||_1

L1 norm is a differentiable proxy encouraging sparsity in the score map S and
the unit-importance scores I, trading task accuracy against data/model sparsity.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def unified_loss(pred: torch.Tensor,
                 target: torch.Tensor,
                 s: torch.Tensor,
                 importance: torch.Tensor,
                 lambda_d: float = 1e-3,
                 lambda_w: float = 1e-3
                 ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute L_total and a dict of its components (for logging).

    pred, target : [B, T, C, H, W]  (task tensors)
    s            : [B, 1, H, W]      importance score map
    importance   : [B, K]            per-unit importance
    """
    l_task = F.mse_loss(pred, target)
    l_data_sparsity = s.abs().mean()                # ||S||_1 (mean-normalized)
    l_model_sparsity = importance.abs().mean()      # ||I||_1
    total = l_task + lambda_d * l_data_sparsity + lambda_w * l_model_sparsity
    logs = {
        "L_task": l_task.item(),
        "L_data_sparsity": l_data_sparsity.item(),
        "L_model_sparsity": l_model_sparsity.item(),
        "L_total": total.item(),
    }
    return total, logs
