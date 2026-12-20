# DRNLSE

Official code for **DRNLSE: A Dilated Residual Network With Learnable Structure
Enhancement for Optical-SAR Image Matching**.

This release contains the paper configuration only. Ablation branches and
experiment scripts are omitted.

## Method

- **LSEM**: per-branch bank of `N=8` learnable `7x7` high-pass kernels.
- **DRFEM**: nine-block full-resolution dilated residual hourglass, dilations
  `(1,2,5,11,23,11,5,2,1)`, channels `32,48,64,80,96,80,64,48,32`.
- **Shared projection**: `1x1` convolution, `32 -> 8`, no bias, no activation.
- **Matching**: FFT-accelerated dense SSD; the `65x65` response map minimum is
  the predicted offset.
- **Joint loss**: `L = NSAW + lambda * TP`, with `lambda=5` and `kappa=5` px.

## Layout

```text
DRNLSE_release/
├── checkpoints/best_model_SOMA-1M.pth
├── configs/
│   ├── soma1m.yaml
│   └── OSdataset_256.yaml
├── losses/loss.py
├── models/
│   ├── d_resnet.py
│   └── drnlse.py
├── scripts/
│   ├── train.py
│   └── test.py
├── utils/
│   ├── fft_utils.py
│   └── visualizer.py
├── README.md
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Training and inference use FP32. The paper experiments used one NVIDIA RTX
5090 (32 GB).

## Data

- **SOMA-1M**: 3,000 original 512x512 pairs, split 7:1.5:1.5 and cut into
  non-overlapping 256x256 patches (8,400 / 1,800 / 1,800 for train/val/test).
- **OSDataset**: test subset of 1,696 256x256 patches from 424 pairs.

Set `dataset.root_dir` in the YAML files. The defaults are `./data/SOMA1M_256`
and `./data/OSdataset_256`, each with `train/`, `val/` and `test/`
subdirectories.

The dataset loader package (`OSDataset` and `SOMADataset`) is not included.
Place it under `datasets/`, set `dataset.code_dir`, or set `DRNLSE_DATASETS_DIR`.

## Training

```bash
python scripts/train.py --config configs/soma1m.yaml --device cuda:0 --seed 42
```

Protocol: `256x256` optical search patch, `192x192` SAR template, 
`R=32`, `65x65` response map. AdamW (`lr=1e-3`,
`weight_decay=1e-3`), cosine annealing to `1e-4`, batch size 8, 60 epochs.
The best validation `CMR@3` checkpoint is saved as
`best_model_{dataset}.pth`.

Resume:

```bash
python scripts/train.py --config configs/soma1m.yaml \
    --resume checkpoints/best_model_SOMA-1M.pth
```

## Evaluation

SOMA-1M:

```bash
python scripts/test.py --config configs/soma1m.yaml \
    --checkpoint checkpoints/best_model_SOMA-1M.pth --mode test
```

OSDataset transfer evaluation (SOMA-1M weights, no fine-tuning):

```bash
python scripts/test.py --config configs/OSdataset_256.yaml \
    --checkpoint checkpoints/best_model_SOMA-1M.pth --mode test
```

Metrics: `CMR@1..5`, `RMSE` and `AvgL2`. `single_inference_ms` is the
forward-only latency; `full_pipeline_ms` includes cropping, FFT matching and
argmin. Add `--vis_samples N` to save matching figures under
`results/test_viz/`.

## Paper configuration

| Item | Value |
|------|-------|
| LSEM | `N=8`, `k=7`, one bank per branch |
| DRFEM depth | `L=9` |
| Dilations | `1,2,5,11,23,11,5,2,1` |
| Channels | `32,48,64,80,96,80,64,48,32` |
| Shared projection | `1x1`, `32 -> 8`, 256 parameters |
| Search radius | `R=32` |
| Positive block | `7x7`, clipped at the response-map edge |
| Loss | NSAW (log-mean-exp) + `5 * TP` (`kappa=5`) |
| Optimizer / scheduler | AdamW / CosineAnnealingLR |
| Batch size / epochs | 8 / 60 |

`checkpoints/best_model_SOMA-1M.pth` is one SOMA-1M training run selected by
validation `CMR@3`. The paper reports the mean of three seeds (42, 43, 44).

If you use this code, please cite the paper.
