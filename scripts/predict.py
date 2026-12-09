#!/usr/bin/env python
"""Run inference and save predictions + learned masks.

Example:
    python scripts/predict.py --config configs/synthetic.yaml \
        --ckpt outputs/ckpt/dyna_synthetic_best.pt --out outputs/preds.npz
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dyna_pruner.data import build_dataloaders
from dyna_pruner.engine import Predictor
from dyna_pruner.models import build_model
from dyna_pruner.utils import (load_config, add_cli_overrides, parse_overrides,
                               set_seed, get_logger, load_checkpoint)


def main():
    parser = argparse.ArgumentParser()
    add_cli_overrides(parser)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out", type=str, default="outputs/preds.npz")
    args = parser.parse_args()

    cfg = load_config(args.config, parse_overrides(args.set))
    set_seed(cfg.train.seed)
    log = get_logger("dyna")

    _, _, test_loader, scaler = build_dataloaders(cfg)
    model = build_model(cfg)
    load_checkpoint(args.ckpt, model)

    predictor = Predictor(model, cfg, scaler)
    x, y = next(iter(test_loader))
    pred, d_mask, m_mask, s = predictor.predict(x)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, input=x.numpy(), target=y.numpy(),
             prediction=pred.numpy(), data_mask=d_mask.numpy(),
             model_mask=m_mask.numpy(), score_map=s.numpy())
    log.info(f"saved: pred {tuple(pred.shape)} data_mask {tuple(d_mask.shape)} "
             f"model_mask {tuple(m_mask.shape)} -> {args.out}")
    log.info(f"realized sparsity: data drop "
             f"{100*(1-(d_mask>0).float().mean()):.1f}% | model drop "
             f"{100*(1-(m_mask>0).float().mean()):.1f}%")


if __name__ == "__main__":
    main()
