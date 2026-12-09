#!/usr/bin/env python
"""Evaluate a trained Dyna-Pruner checkpoint (accuracy + efficiency).

Also compares against the DENSE path (no pruning) to reproduce the paper's
accuracy-efficiency trade-off table.

Example:
    python scripts/evaluate.py --config configs/synthetic.yaml \
        --ckpt outputs/ckpt/dyna_synthetic_best.pt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dyna_pruner.data import build_dataloaders
from dyna_pruner.engine import Evaluator
from dyna_pruner.models import build_model
from dyna_pruner.utils import (load_config, add_cli_overrides, parse_overrides,
                               set_seed, get_logger, load_checkpoint)
from dyna_pruner.utils import metrics as M


def main():
    parser = argparse.ArgumentParser()
    add_cli_overrides(parser)
    parser.add_argument("--ckpt", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config, parse_overrides(args.set))
    set_seed(cfg.train.seed)
    log = get_logger("dyna")

    _, _, test_loader, scaler = build_dataloaders(cfg)
    model = build_model(cfg)
    load_checkpoint(args.ckpt, model)
    log.info(f"loaded checkpoint {args.ckpt}")

    evaluator = Evaluator(model, cfg, scaler)
    report = evaluator.full_report(test_loader)
    log.info(f"Dyna-Pruner  TEST: {report}")

    # dense reference: force keep-all masks
    x, _ = next(iter(test_loader))
    x = x.to(evaluator.device)
    dense_gflops = M.count_flops(model, x, hard=False)
    log.info(f"dense-path GFLOPs (soft, ~keep-all): {dense_gflops:.4f} | "
             f"pruned GFLOPs: {report['GFLOPs']:.4f} | "
             f"reduction {100*(1-report['GFLOPs']/max(dense_gflops,1e-9)):.1f}%")


if __name__ == "__main__":
    main()
