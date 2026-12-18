# Rs-Net: A Data-Aware Reversible Network for VSP Wavefield Separation

Official PyTorch implementation of **Rs-Net**, a data-aware reversible decoupling network for paired vertical seismic profiling (VSP) and DAS-VSP wavefield separation, including **upgoing/downgoing**, **P/S**, and **signal/tube-wave** separation.

> **Status:** Manuscript currently under review. Pretrained checkpoints and full benchmark datasets will be released upon publication.

---

## Overview

![Rs-Net Architecture](assets/architecture.png)

### Key Highlights
- **Reversible Decoupling Backbone:** Four reversible columns (`C1–C4`) with a weight-shared hierarchical decoder and deep supervision preserve weak seismic reflection energy across deep layers.
- **Data-Aware Channel Modulation (DACM):** Estimates input-conditioned channel gains to adaptively emphasize coherent wavefield channels while suppressing noise-dominated or poorly structured channels.
- **Physics-Guided Multi-Domain Loss:** Combines inverse-amplitude spatial supervision with $f\text{–}k$ spectral loss (and masked LPIPS perceptual loss for P/S separation), calibrated via backpropagated gradient balance.
- **Full-Gather SEG-Y Inference:** Supports overlapping Hann-window tiled inference with EMA weights, as well as P-arrival moveout flattening for P/S separation.

---

## Representative Field DAS-VSP Results

### Upgoing / Downgoing Separation
![Field DAS-VSP Upgoing and Downgoing Separation](assets/field_updown.png)

### P / S Wavefield Separation
![Field DAS-VSP P and S Separation](assets/field_ps.png)

### Signal / Tube-Wave Separation
![Field DAS-VSP Signal and Tube-Wave Separation](assets/field_tubewave.png)

---

## Repository Structure

```text
Rs-Net/
├── options/
│   ├── train_updown_rsnet.yml             # Upgoing/downgoing training config
│   ├── train_ps_rsnet.yml                 # Standard P/S (and tube-wave) training config
│   └── train_ps_rsnet_256_pflatten.yml    # P-flattened P/S training config
├── scripts/
│   └── build_flattened_dataset.py         # P-arrival flattening dataset generator
├── rsnet/
│   ├── archs/                             # Rs-Net (RSNetPS), reversible columns, DACM, U-Net stem
│   ├── data/                              # MAT datasets, normalization, weak-sample filtering
│   ├── losses/                            # Inverse-amplitude, f–k, and masked LPIPS losses
│   ├── models/                            # RSNetUpDownModel & RSNetPSModel (PyTorch Lightning)
│   ├── tools/                             # Training and overlapping SEG-Y inference pipelines
│   └── utils/                             # EMA, cosine-hold scheduler, P-flattening utilities
├── train_updown.py                        # Upgoing/downgoing training entry
├── inference_updown.py                    # Upgoing/downgoing SEG-Y inference entry
├── train.py                               # P/S training entry
├── inference.py                           # Standard P/S SEG-Y inference entry
├── inference_flatten.py                   # P-flattened P/S SEG-Y inference entry
└── requirements.txt
```

---

## Quick Start

### 1. Installation

```bash
conda create -n rsnet python=3.10 -y
conda activate rsnet
pip install -r requirements.txt
```

### 2. Data Preparation

- **Training / Validation (`.mat` patches):**
  - **Upgoing / Downgoing:** Place paired `.mat` patches under `target_up/` and `target_down/` inside your train/val directories, and update `datasets.train.rgb_dir` and `datasets.val_datasets` in `options/train_updown_rsnet.yml`.
  - **P / S:** Place paired `.mat` patches under `target_p/` and `target_s/` (and optional `input/`), and update paths in `options/train_ps_rsnet.yml` or `options/train_ps_rsnet_256_pflatten.yml`.
- **Inference:** Standard 2D `.sgy` / `.segy` shot gathers.

### 3. Training

```bash
# Upgoing / Downgoing separation
python train_updown.py --config options/train_updown_rsnet.yml

# P / S separation (standard)
python train.py --config options/train_ps_rsnet.yml

# P / S separation (P-arrival flattened)
python train.py --config options/train_ps_rsnet_256_pflatten.yml
```

### 4. SEG-Y Inference

```bash
# Upgoing / Downgoing separation
python inference_updown.py \
  --config options/train_updown_rsnet.yml \
  --ckpt /path/to/updown_last.ckpt \
  --input_sgy /path/to/input.sgy \
  --output_dir ./outputs/updown \
  --patch_size 1024 --overlap 512 --batch_size 4

# P / S separation (standard)
python inference.py \
  --config options/train_ps_rsnet.yml \
  --ckpt /path/to/ps_last.ckpt \
  --input_sgy /path/to/input.sgy \
  --output_dir ./outputs/ps \
  --patch_size 1024 --overlap 512 --batch_size 4

# P / S separation (P-arrival flattened)
python inference_flatten.py \
  --config options/train_ps_rsnet_256_pflatten.yml \
  --ckpt /path/to/ps_pflatten_last.ckpt \
  --input_sgy /path/to/input.sgy \
  --output_dir ./outputs/ps_flatten \
  --sampling-x 1
```

---

## Acknowledgements

The reversible multi-column decoupling backbone is inspired by the following works:

- Cai, Y., Y. Zhou, Q. Han, J. Sun, X. Kong, J. Li, and X. Zhang, 2023, Reversible column networks: *11th International Conference on Learning Representations (ICLR)*.
- Zhao, H., M. Li, Q. Hu, and X. Guo, 2025, Reversible decoupling network for single image reflection removal: *arXiv preprint arXiv:2410.08063v2*.
