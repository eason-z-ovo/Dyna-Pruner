"""Evaluator (accuracy + efficiency) and Predictor for Dyna-Pruner."""
from __future__ import annotations

import torch

from ..utils import metrics as M
from ..utils.logging_utils import resolve_device


class Evaluator:
    """Report accuracy (MSE/MAE) and efficiency (GFLOPs/latency + sparsity)."""

    def __init__(self, model, cfg, scaler):
        self.device = resolve_device(cfg.train.device)
        self.model = model.to(self.device).eval()
        self.scaler = scaler

    @torch.no_grad()
    def accuracy(self, loader) -> dict:
        preds, tgts, dk, mk = [], [], [], []
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            y_hat, _, _, d_mask, m_mask = self.model(x, hard=True)
            preds.append(y_hat)
            tgts.append(y)
            dk.append((d_mask > 0).float().mean().item())
            mk.append((m_mask > 0).float().mean().item())
        pred = self.scaler.inverse_transform(torch.cat(preds))
        tgt = self.scaler.inverse_transform(torch.cat(tgts))
        return {"MSE": M.mse(pred, tgt), "MAE": M.mae(pred, tgt),
                "data_keep": sum(dk) / len(dk),
                "model_keep": sum(mk) / len(mk)}

    def efficiency(self, sample_x) -> dict:
        return M.efficiency_report(self.model, sample_x.to(self.device))

    def full_report(self, loader) -> dict:
        acc = self.accuracy(loader)
        x, _ = next(iter(loader))
        eff = self.efficiency(x)
        return {**acc, **eff}


class Predictor:
    def __init__(self, model, cfg, scaler):
        self.device = resolve_device(cfg.train.device)
        self.model = model.to(self.device).eval()
        self.scaler = scaler

    @torch.no_grad()
    def predict(self, x: torch.Tensor):
        """x raw [B,T,C,H,W] -> (pred_raw, data_mask, model_mask, score_S)."""
        x = x.to(self.device)
        x_norm = torch.as_tensor(self.scaler.transform(x.cpu().numpy()),
                                 device=self.device, dtype=x.dtype)
        y_hat, s, _, d_mask, m_mask = self.model(x_norm, hard=True)
        pred = self.scaler.inverse_transform(y_hat).cpu()
        return pred, d_mask.cpu(), m_mask.cpu(), s.cpu()
