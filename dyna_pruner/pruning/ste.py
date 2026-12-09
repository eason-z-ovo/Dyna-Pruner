"""Straight-Through Estimator (STE) utilities  (paper Sec. 2.3.2, ref [18]).

Forward uses a hard/binarized value; backward passes the gradient straight
through as if the operation were the identity (or the soft surrogate).
"""
from __future__ import annotations

import torch


def ste_binarize(x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Binarize x -> {0,1} at ``threshold`` in the forward pass, while the
    backward gradient flows through the *soft* value x (identity surrogate).

        y = (x > t)  ; dy/dx := 1
    """
    hard = (x > threshold).to(x.dtype)
    return hard + x - x.detach()


def ste_topk_mask(scores: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    """Keep the top ``keep_ratio`` fraction of entries (mask=1), STE gradient.

    Enforces an *exact* sparsity level at inference regardless of the score
    distribution — complements the soft L1 penalty used during training.
    scores : 1-D or flattenable tensor of importance values.
    """
    flat = scores.reshape(-1)
    n = flat.numel()
    k = max(1, int(round(keep_ratio * n)))
    thresh = torch.topk(flat, k, largest=True).values.min()
    hard = (scores >= thresh).to(scores.dtype)
    return hard + scores - scores.detach()
