# Dyna-Pruner

[![Code](https://img.shields.io/badge/Code-Github-blue)](https://github.com/eason-z-ovo/Dyna-Pruner)
[![Project Page](https://img.shields.io/badge/Project%20Page-Web-brightgreen)](https://eason-z-ovo.github.io/Dyna-Pruner/)
[![Paper](https://img.shields.io/badge/paper-arxiv-red)](https://arxiv.org/abs/2606.15346)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Code for **DYNA-PRUNER: Input-Adaptive Data-Model Co-Pruning for Efficient and Scalable Spatio-Temporal Media Prediction** (ICME 2026, Spotlight).

[Fuyan Zhang](https://eason-z-ovo.github.io/)<sup>1</sup>, Yuqi Li<sup>2</sup>, Qing Xu<sup>3</sup>, Yingli Tian<sup>2</sup>, Edmond S.L. Ho<sup>4</sup>

<sup>1</sup>University of Edinburgh, <sup>2</sup>The City College of New York, City University of New York, <sup>3</sup>Institute of Computing Technology, Chinese Academy of Sciences, <sup>4</sup>University of Glasgow

## Abstract

Spatio-temporal prediction supports radar/satellite nowcasting and city-scale traffic monitoring, but modern models are often too expensive for real-time deployment. This stems from a mismatch between dense computation and strong input-dependent redundancy (e.g., calm seas or clear skies). To enable automated, resource-aware architecture optimization in scalable media analysis, we propose Dyna-Pruner, an end-to-end framework for input-dependent co-pruning of data and model structure. A shared-importance synchronization mechanism generates coupled masks that prune redundant regions and their corresponding computational units (e.g., convolutional filters), yielding per-sample sparse sub-networks at inference time. Experiments on WeatherBench, SEVIR, and TaxiBJ show seamless integration with CNN, RNN, and Transformer backbones, reducing FLOPs by up to 70% and achieving a 2.5× speedup on NVIDIA Jetson AGX Orin with negligible accuracy loss (< 1%).

## Method

![Overview of the Dyna-Pruner framework](docs/assets/framework.png)

*An overview of the Dyna-Pruner framework. The collaborative pruning module dynamically generates a Data Mask and a Model Mask from the input data. These masks guide a sparse model to process data efficiently, and the entire system is optimized end-to-end.*

A lightweight mask generator maps each input sequence `X` to a 2D importance map `S`. Both masks are derived from this one map:

- **Data Mask** `M_data` drops the spatial locations with the lowest importance.
- **Model Mask** `M_weight` drops the structural units (e.g., convolutional filters) whose importance, aggregated from `S` over their receptive field, is lowest.

Training uses soft masks with a Straight-Through Estimator and a single objective, `L_total = L_task + λ_d·‖S‖₁ + λ_w·‖I‖₁`. At inference the masks are binarized to the target sparsities `s_d` and `s_w`, so each sample runs through its own sparse sub-network.

## What this repository contains

A compact PyTorch implementation of the framework with a SimVP-style CNN backbone, a synthetic dataset for a quick end-to-end check, and a loader for your own gridded data. It does not ship the WeatherBench, SEVIR, or TaxiBJ pipelines or the ConvLSTM and TAU backbones used in the paper.

```
Dyna-Pruner/
├── configs/
│   ├── synthetic.yaml            # runs out of the box on synthetic data
│   └── npz_template.yaml         # template for your own dataset
├── dyna_pruner/
│   ├── pruning/
│   │   ├── mask_generator.py     # g_mask(X) -> importance map S
│   │   ├── collaborative.py      # data mask and model mask from the shared S
│   │   ├── ste.py                # straight-through estimators (binarize, top-k)
│   │   └── losses.py             # unified loss L_total
│   ├── models/
│   │   ├── backbones.py          # SimVP with a gateable stage
│   │   └── dyna_pruner_model.py  # DynaPruner wrapper around a backbone
│   ├── data/dataset.py           # synthetic and .npz grid datasets [T, C, H, W]
│   ├── engine/
│   │   ├── trainer.py            # training loop, sparsity warm-up, checkpoints
│   │   └── inference.py          # Evaluator (accuracy, FLOPs, latency), Predictor
│   └── utils/                    # config, logging, metrics
└── scripts/                      # train.py, evaluate.py, predict.py
```

## How to run

### 1. Install

Requires Python 3.8+ and PyTorch 2.0+.

```bash
git clone https://github.com/eason-z-ovo/Dyna-Pruner.git
cd Dyna-Pruner
pip install -r requirements.txt
```

### 2. Train

```bash
python scripts/train.py --config configs/synthetic.yaml
```

The synthetic config trains on CPU in under a minute. The best checkpoint, the training log, and a test report are written to `outputs/ckpt/`.

### 3. Evaluate

```bash
python scripts/evaluate.py --config configs/synthetic.yaml --ckpt outputs/ckpt/dyna_synthetic_best.pt
```

This reports MSE, MAE, the realized keep ratios, and FLOPs for the pruned path against the dense path.

### 4. Predict

```bash
python scripts/predict.py --config configs/synthetic.yaml --ckpt outputs/ckpt/dyna_synthetic_best.pt --out outputs/preds.npz
```

The output file holds the inputs, targets, predictions, data masks, model masks, and importance maps.

### Changing settings

Any config value can be overridden from the command line with dotted keys, for example to sweep the sparsity targets:

```bash
python scripts/train.py --config configs/synthetic.yaml --set model.data_sparsity=0.9 model.model_sparsity=0.9
```

### Using your own dataset

Save your data as an `.npz` file with a key `data` of shape `[T_total, C, H, W]` (float32). Copy `configs/npz_template.yaml`, set `data.path`, `channels`, `height`, `width`, and `in_len`, then train with that config:

```bash
python scripts/train.py --config configs/npz_template.yaml
```

### Using another backbone

`DynaPruner` wraps a backbone rather than modifying it. To add one, implement a module in `dyna_pruner/models/backbones.py` that exposes `n_gate_units` and accepts `forward(x, model_mask)`, then register it in `build_backbone`.

### Expected output on the synthetic config

These numbers are a sanity check for the install, not results from the paper. With `configs/synthetic.yaml` (`s_d = s_w = 0.7`) on CPU:

| Metric | Value |
| --- | --- |
| Test MSE / MAE | 0.0285 / 0.1145 |
| Data dropped | 70.0% |
| Model units dropped | 68.8% |
| GFLOPs, dense → pruned | 0.254 → 0.050 (80.3% reduction) |

## License

Released under the [MIT License](LICENSE).

## Citation

If you find this work useful, please cite:

```bibtex
@misc{zhang2026dynapruner,
  title         = {DYNA-PRUNER: Input-Adaptive Data-Model Co-Pruning for Efficient and Scalable Spatio-Temporal Media Prediction},
  author        = {Zhang, Fuyan and Li, Yuqi and Xu, Qing and Tian, Yingli and Ho, Edmond S. L.},
  year          = {2026},
  eprint        = {2606.15346},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2606.15346},
  url           = {https://arxiv.org/abs/2606.15346},
  note          = {ICME 2026 Spotlight Paper}
}
```
