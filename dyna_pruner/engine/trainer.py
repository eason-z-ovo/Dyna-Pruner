"""Trainer: end-to-end optimization of the unified loss  (paper Sec. 2.4)."""
from __future__ import annotations

import os
import time

import torch

from ..pruning import unified_loss
from ..utils import metrics as M
from ..utils.logging_utils import (get_logger, save_checkpoint,
                                   load_checkpoint, resolve_device)


class Trainer:
    def __init__(self, model, cfg, train_loader, val_loader, scaler):
        self.cfg = cfg
        self.device = resolve_device(cfg.train.device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.scaler = scaler

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
        )
        os.makedirs(cfg.train.ckpt_dir, exist_ok=True)
        self.log = get_logger(
            "dyna.train",
            os.path.join(cfg.train.ckpt_dir, f"{cfg.train.exp_name}.log"))
        self.best_val = float("inf")
        self.best_path = os.path.join(cfg.train.ckpt_dir,
                                      f"{cfg.train.exp_name}_best.pt")

    def _sparsity_weights(self, epoch):
        """Warm up dense-ish, then ramp sparsity penalties to full strength."""
        w = self.cfg.train.warmup_epochs
        if epoch <= w:
            scale = epoch / max(1, w)
        else:
            scale = 1.0
        return self.cfg.train.lambda_d * scale, self.cfg.train.lambda_w * scale

    def _train_epoch(self, epoch):
        self.model.train()
        n, agg = 0, {"L_task": 0.0, "L_total": 0.0}
        lam_d, lam_w = self._sparsity_weights(epoch)
        for it, (x, y) in enumerate(self.train_loader):
            x, y = x.to(self.device), y.to(self.device)
            # soft masks during training for smooth gradients (Sec. 2.3.2)
            y_hat, s, importance, _, _ = self.model(x, hard=False)
            loss, logs = unified_loss(y_hat, y, s, importance, lam_d, lam_w)
            self.optimizer.zero_grad()
            loss.backward()
            if self.cfg.train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                               self.cfg.train.grad_clip)
            self.optimizer.step()

            bs = x.size(0)
            n += bs
            agg["L_task"] += logs["L_task"] * bs
            agg["L_total"] += logs["L_total"] * bs
            if (it + 1) % self.cfg.train.log_every == 0:
                self.log.info(
                    f"ep{epoch} it{it+1}/{len(self.train_loader)} "
                    f"L_task {logs['L_task']:.4f} L_total {logs['L_total']:.4f} "
                    f"|S|1 {logs['L_data_sparsity']:.3f} "
                    f"|I|1 {logs['L_model_sparsity']:.3f}")
        return {k: v / n for k, v in agg.items()}, (lam_d, lam_w)

    @torch.no_grad()
    def _validate(self):
        """Validate with HARD masks — the real inference-time sparse path."""
        self.model.eval()
        preds, tgts, dk, mk = [], [], [], []
        for x, y in self.val_loader:
            x, y = x.to(self.device), y.to(self.device)
            y_hat, _, _, d_mask, m_mask = self.model(x, hard=True)
            preds.append(y_hat)
            tgts.append(y)
            dk.append((d_mask > 0).float().mean().item())
            mk.append((m_mask > 0).float().mean().item())
        pred = self.scaler.inverse_transform(torch.cat(preds))
        tgt = self.scaler.inverse_transform(torch.cat(tgts))
        return {
            "MSE": M.mse(pred, tgt), "MAE": M.mae(pred, tgt),
            "data_keep": sum(dk) / len(dk), "model_keep": sum(mk) / len(mk),
        }

    def fit(self):
        patience = 0
        for epoch in range(1, self.cfg.train.epochs + 1):
            t0 = time.time()
            tr, (lam_d, lam_w) = self._train_epoch(epoch)
            val = self._validate()
            self.log.info(
                f"[epoch {epoch}] train L_task {tr['L_task']:.4f} "
                f"L_total {tr['L_total']:.4f} (lam_d {lam_d:.1e} lam_w {lam_w:.1e}) "
                f"| val MSE {val['MSE']:.4f} MAE {val['MAE']:.4f} "
                f"keep(data {val['data_keep']:.2f} model {val['model_keep']:.2f}) "
                f"| {time.time()-t0:.1f}s")
            if val["MSE"] < self.best_val:
                self.best_val = val["MSE"]
                save_checkpoint(self.best_path, self.model, self.optimizer,
                                epoch, self.best_val, extra={"val": val})
                self.log.info(f"  -> new best (val MSE {self.best_val:.4f}) saved")
                patience = 0
            else:
                patience += 1
                if patience >= self.cfg.train.early_stop_patience:
                    self.log.info(f"early stop at epoch {epoch}")
                    break
        # Leave the model holding the best weights, not the last epoch's, so any
        # evaluation that follows fit() reports the checkpoint that was saved.
        if os.path.exists(self.best_path):
            load_checkpoint(self.best_path, self.model, map_location=self.device)
            self.log.info(f"restored best weights from {self.best_path}")
        return self.best_path, self.best_val
