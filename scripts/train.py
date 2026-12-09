#!/usr/bin/env python
"""Train Dyna-Pruner.

Examples:
    python scripts/train.py --config configs/synthetic.yaml
    python scripts/train.py --set model.data_sparsity=0.9 model.model_sparsity=0.9
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dyna_pruner.data import build_dataloaders
from dyna_pruner.engine import Trainer, Evaluator
from dyna_pruner.models import build_model
from dyna_pruner.utils import (load_config, add_cli_overrides, parse_overrides,
                               set_seed, get_logger, dump_json)


def main():
    parser = argparse.ArgumentParser()
    add_cli_overrides(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, parse_overrides(args.set))
    set_seed(cfg.train.seed)
    log = get_logger("dyna")
    log.info(f"config: {cfg.to_dict()}")

    train_loader, val_loader, test_loader, scaler = build_dataloaders(cfg)
    log.info(f"data: train {len(train_loader.dataset)} val {len(val_loader.dataset)} "
             f"test {len(test_loader.dataset)} | grid "
             f"{cfg.data.channels}x{cfg.data.height}x{cfg.data.width}")

    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"model: Dyna-Pruner[{cfg.model.backbone}] {n_params:,} params "
             f"(s_d={cfg.model.data_sparsity}, s_w={cfg.model.model_sparsity})")

    trainer = Trainer(model, cfg, train_loader, val_loader, scaler)
    best_path, best_val = trainer.fit()
    log.info(f"best val MSE {best_val:.4f} @ {best_path}")

    evaluator = Evaluator(model, cfg, scaler)
    report = evaluator.full_report(test_loader)
    log.info(f"TEST report: {report}")
    out = os.path.join(cfg.train.ckpt_dir, f"{cfg.train.exp_name}_test.json")
    dump_json(out, {"test": report, "best_val_mse": best_val,
                    "config": cfg.to_dict()})
    log.info(f"report written to {out}")


if __name__ == "__main__":
    main()
