"""Config system: nested dataclasses with YAML load/merge and CLI overrides."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, asdict
from typing import Any, Dict

import yaml


@dataclass
class ModelConfig:
    backbone: str = "simvp"          # simvp
    hidden: int = 32
    gen_hidden: int = 16
    data_sparsity: float = 0.7       # s_d
    model_sparsity: float = 0.7      # s_w


@dataclass
class DataConfig:
    name: str = "synthetic"          # "synthetic" | "npz"
    path: str = ""
    channels: int = 1
    height: int = 32
    width: int = 32
    in_len: int = 4
    out_len: int = 4                 # kept == in_len for this backbone
    n_samples: int = 400
    val_ratio: float = 0.2
    test_ratio: float = 0.1
    batch_size: int = 8
    num_workers: int = 0
    normalize: bool = True


@dataclass
class TrainConfig:
    epochs: int = 15
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    lambda_d: float = 1e-3           # data-sparsity loss weight
    lambda_w: float = 1e-3           # model-sparsity loss weight
    warmup_epochs: int = 2           # train dense-ish first, then anneal sparsity
    early_stop_patience: int = 8
    seed: int = 0
    device: str = "auto"
    log_every: int = 20
    ckpt_dir: str = "outputs/ckpt"
    exp_name: str = "dyna_run"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def sync(self):
        self.data.out_len = self.data.in_len
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge(dc, updates: dict):
    for k, v in updates.items():
        if hasattr(dc, k):
            cur = getattr(dc, k)
            if hasattr(cur, "__dataclass_fields__") and isinstance(v, dict):
                _merge(cur, v)
            else:
                setattr(dc, k, v)


def load_config(path: str | None = None, overrides: dict | None = None) -> Config:
    cfg = Config()
    if path:
        with open(path) as f:
            _merge(cfg, yaml.safe_load(f) or {})
    if overrides:
        _merge(cfg, overrides)
    return cfg.sync()


def add_cli_overrides(parser: argparse.ArgumentParser):
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--set", nargs="*", default=[],
                        help="dotted overrides, e.g. train.epochs=50 model.data_sparsity=0.9")


def parse_overrides(pairs) -> dict:
    out: dict = {}
    for p in pairs:
        key, _, val = p.partition("=")
        node = out
        parts = key.split(".")
        for k in parts[:-1]:
            node = node.setdefault(k, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out
