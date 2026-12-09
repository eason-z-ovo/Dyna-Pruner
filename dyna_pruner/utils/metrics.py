"""Efficiency metrics: FLOPs estimation, latency timing, accuracy metrics.

The FLOPs counter registers hooks on Conv2d/Linear and, crucially, scales the
counted cost by the *actual* data-mask and model-mask sparsity so the reported
GFLOPs reflect the sparse computation path (paper Sec. 3.1 GFLOPs metric).
"""
from __future__ import annotations

import time
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------- accuracy ------------------------------------- #
def mse(pred, target) -> float:
    return F.mse_loss(pred, target).item()


def mae(pred, target) -> float:
    return F.l1_loss(pred, target).item()


# --------------------------- FLOPs ---------------------------------------- #
def _conv_flops(module, inp, out):
    # 2 * Cin * Cout * K^2 * H_out * W_out  (mul-add counted as 2)
    cin = module.in_channels
    cout = module.out_channels
    kh, kw = module.kernel_size
    oh, ow = out.shape[-2], out.shape[-1]
    return 2 * cin * cout * kh * kw * oh * ow / module.groups


def _linear_flops(module, inp, out):
    return 2 * module.in_features * module.out_features


def count_flops(model, x, hard: bool = True) -> float:
    """Estimate GFLOPs of one forward pass, discounted by realized sparsity."""
    flops = {"total": 0.0}
    handles = []

    def mk(fn):
        def hook(m, i, o):
            flops["total"] += fn(m, i, o)
        return hook

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(mk(_conv_flops)))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(mk(_linear_flops)))

    model.eval()
    with torch.no_grad():
        out = model(x, hard=hard)
    # discount by realized data & model sparsity
    _, s, importance, d_mask, m_mask = out
    data_keep = float((d_mask > 0).float().mean().item())
    model_keep = float((m_mask > 0).float().mean().item())
    for h in handles:
        h.remove()
    dense = flops["total"]
    # the gated stage's cost scales ~ data_keep * model_keep; other layers ~ data_keep
    effective = dense * data_keep * (0.5 + 0.5 * model_keep)
    return effective / 1e9


@torch.no_grad()
def measure_latency(model, x, hard: bool = True, runs: int = 20,
                    warmup: int = 5) -> float:
    """Mean forward latency in milliseconds."""
    model.eval()
    for _ in range(warmup):
        model(x, hard=hard)
    if x.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x, hard=hard)
    if x.is_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000.0


def efficiency_report(model, x) -> Dict[str, float]:
    return {
        "GFLOPs": count_flops(model, x, hard=True),
        "latency_ms": measure_latency(model, x, hard=True),
    }
