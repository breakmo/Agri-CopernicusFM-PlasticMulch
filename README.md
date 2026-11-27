# PhysFM-PMF & Agri-CopernicusFM: Sub-Pixel Plastic Mulch Fraction Mapping

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![Sentinel-1/2](https://img.shields.io/badge/Sensors-Sentinel--1%20%2B%20Sentinel--2%20L1C-009688.svg)]()

Official model code, reproducible training pipeline, and dual-purpose pretrained weights for **Agri-CopernicusFM** within the **PhysFM-PMF** (Physics-Guided Weakly Supervised Foundation Model for Plastic Mulch Fraction) framework.

---

## Overview

Accurate 10-m estimation of **continuous sub-pixel Plastic Mulch Fraction (PMF)** across arid and semi-arid farmlands is critical for regional plastic residue accounting, film-laying frequency tracking, mulched-crop discrimination, and surface hydrological parameterization. However, operational mapping faces two long-standing bottlenecks:
- Conventional 10-m approaches typically simplify mixed pixels into coarse **binary maps** (mulch vs. non-mulch), losing sub-pixel coverage information.
- Continuous sub-pixel regression lacks scalable pixel-level ground truth and suffers from severe **spectral confusion** over bright saline or irrigated soils.

**PhysFM-PMF** addresses both challenges by combining annotation-free physics weak supervision with a cropland-adapted multimodal foundation model (**Agri-CopernicusFM**):

```text
Co-registered Sentinel-1 (VV/VH) + Sentinel-2 L1C (13 bands) + Spatiotemporal Metadata
   │
   ├──► [1. Physics Weak Supervision]
   │      Sequential 3-endmember unmixing (bounded index space) + cascaded spatiotemporal QC
   │      ──► Continuous PMF weak labels & reliability masks (14,391 patches, zero manual labels)
   │
   └──► [2. Agri-CopernicusFM (Cropland-Adapted Foundation Model)]
          • 15-channel optical–SAR dynamic spectral hypernetwork
          • Dynamic image-level scale + WGS84 coordinate + phenological time Fourier encoding
          • Unsupervised continued pre-training on 1.15M cropland patches ──► agri_copernicusfm_backbone.pth
          • End-to-end fine-tuning (Feature2Pyramid + UPerHead + FCNHead)
            under quality-masked weighted MSE loss ────────────────────────► agri_copernicusfm_mulch.pth
```

### What's Included in This Release

1. **`agri_copernicusfm_backbone.pth`** (`139.45M` params, `532.03 MB`) — Pure ViT-Base encoder continue-pretrained on **1.15 million cropland patches**, ready for general agricultural multimodal feature extraction and downstream fine-tuning.
2. **`agri_copernicusfm_mulch.pth`** (`180.58M` params, `688.93 MB`) — Full end-to-end fine-tuned PMF regressor for out-of-the-box 10-m continuous `[0.0, 1.0]` plastic mulch mapping and cross-region transfer.
3. **Production-Ready Inference & Training Code** — Memory-bounded row-strip streaming GeoTIFF tiling with 2D Hanning seamless mosaicking, automatic radiometric scaling, MNDWI water gating, and Hydra-based reproducible fine-tuning.

---

## Key Capabilities & Findings

- **Cropland-Adapted Multimodal Backbone**: Extends Copernicus-FM to 15 co-registered optical–SAR bands, replaces fixed single-patch area metadata with **dynamic image-level scale encoding**, and strengthens agricultural representation via continued pre-training on 1.15M cropland patches.
- **Strong Label-Noise Suppression**: Compared with the supervisory physical weak labels (RMSE = `19.14%`, bias = `+0.1378`), end-to-end fine-tuned **Agri-CopernicusFM** reduces RMSE by **8.13 percentage points** (`11.01%`) and cuts positive bias by **74.2%** (`+0.0355`) on independent reference plots.
- **Outperforms Major Remote Sensing Baselines**: Consistently surpasses official Copernicus-FM (`11.27%`), ViT-Base (`11.80%`), DOFA (`11.96%`), and SatMAE (`13.57%`) under identical evaluation protocols.
- **Dual-Weight Safety & Ease of Use**: Dedicated `AgriCopernicusFMBackbone` (feature extraction) and `AgriCopernicusFMPredictor` (PMF mapping) interfaces with built-in `weight_type` guardrails to prevent accidental checkpoint mismatch.

---

## Independent External Validation Results

Evaluated on **100 independent 10 m × 10 m plots** with sub-decimeter aerial/UAV orthophoto ground truth verified via manual review:

| Model / Baseline | $R^2$ ↑ | RMSE ↓ | MAE ↓ | Bias | Training Paradigm |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Weak Label (Physics Unmixing) | -0.4448 | 19.14% | 15.22% | +0.1378 | Unsupervised 2D simplex unmixing |
| SatMAE (ViT-Large) | 0.2738 | 13.57% | 10.42% | +0.0358 | Head-Only (frozen backbone) |
| DOFA (ViT-Base) | 0.4356 | 11.96% | 9.27% | +0.0379 | One-Stage full fine-tuning |
| ViT-Base (15-band) | 0.4509 | 11.80% | 8.70% | +0.0158 | One-Stage full fine-tuning |
| CopernicusFM (Official) | 0.4985 | 11.27% | 8.79% | +0.0380 | One-Stage full fine-tuning |
| **Agri-CopernicusFM (Ours)** | **0.5218** | **11.01%** | **8.30%** | **+0.0355** | **Continue-pretrained + full fine-tuning** |

<p align="center">
  <img src="assets/scatter_comparison.png" alt="Scatter Comparison of Models" width="96%"/>
</p>

<p align="center">
  <img src="assets/representative_samples.png" alt="Representative Samples Comparison" width="92%"/>
</p>

---

## Model Zoo (Released Weights)

Download from **GitHub Releases** and place into `weights/` (both files are clean FP32 `weights_only=True` checkpoints with verified `max_abs_diff = 0.0` against full training checkpoints):

| Weight File | Scope | Parameters | Size | Recommended Usage | SHA-256 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`agri_copernicusfm_backbone.pth`** | Continued-pretraining ViT-Base Encoder (203 tensors) | 139.45M | **532.03 MB** | Feature extraction for arbitrary agricultural tasks; initializing custom downstream fine-tuning | `ac92441fc49127a102b4dd4985821fe3c740cd167691b719e14915d11f211c6a` |
| **`agri_copernicusfm_mulch.pth`** | Full Plastic Mulch Regressor (Encoder + UPerHead + FCNHead, 296 tensors) | 180.58M | **688.93 MB** | Out-of-the-box 10 m plastic mulch coverage mapping; cross-region warm-start fine-tuning | `a1b8aae4f8ae9d6e0d2e251bae140c64e46cff0e21d0fe07de8e4448e9a8fd0a` |

See [`weights/README.md`](weights/README.md) for checksum verification commands.

---

## Input Specification

### 1. Multi-Modal Spectral Bands (15 Channels, 10 m Resolution)

| Channel Index | Sensor | Band | Wavelength (nm) | Bandwidth (nm) | Expected Unit / Scale |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | Sentinel-1 | VV | 3750 | 1e9 | Backscatter in dB (auto-converted if linear power) |
| `1` | Sentinel-1 | VH | 3750 | 1e9 | Backscatter in dB (auto-converted if linear power) |
| `2–14` | Sentinel-2 L1C | B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B10, B11, B12 | 443–2190 | 15–180 | TOA reflectance × 10000 DN (auto-scaled if `[0, 1]`) |

> **Sentinel-1 Optional Mode**: If Sentinel-1 imagery is unavailable for a scene, omit `--s1`; channels `0–1` are automatically populated with training-domain mean backscatter (`VV = -11.81 dB`, `VH = -20.52 dB`).
> **Band Normalization**: Normalization strictly uses the pretraining global band statistics in [`configs/model/agri_copernicusfm_reg.yaml`](configs/model/agri_copernicusfm_reg.yaml) to prevent covariate shift.

### 2. Spatiotemporal Metadata Vector (4D)

`[lon_wgs84, lat_wgs84, time_days, patch_area_km2]` — automatically computed per sliding window from GeoTIFF CRS/transform and acquisition date(s).

---

## Quick Start

### 1. Environment Setup

```bash
conda create -n agri_cfm python=3.10 -y
conda activate agri_cfm
pip install -r requirements.txt
```

### 2. Verify Installation & Both Weights

Place `agri_copernicusfm_backbone.pth` and `agri_copernicusfm_mulch.pth` into `weights/`, then run:

```bash
python scripts/verify_release.py
```

### 3. Usage A — Agricultural Foundation Feature Extraction (`agri_copernicusfm_backbone.pth`)

Use the continued-pretraining encoder directly for custom agricultural tasks (crop classification, segmentation, yield/soil estimation):

```python
import sys
sys.path.insert(0, "src")

import torch
from inference import AgriCopernicusFMBackbone

backbone = AgriCopernicusFMBackbone(
    weights_path="weights/agri_copernicusfm_backbone.pth",
    device="cuda",
)

# 15-band raw patch: [2 S1 dB + 13 S2 L1C TOA DN]
patch = torch.randn(15, 224, 224, dtype=torch.float32)
meta = torch.tensor([100.45, 38.93, 18742.0, 5.0176], dtype=torch.float32)

out = backbone.extract_features([patch], [meta])
multi_scale_feats = out["multi_scale_features"]  # 4 tensors of shape [1, 768, 14, 14]
global_embedding  = out["global_embedding"]      # shape [1, 768]
```

### 4. Usage B — Plastic Mulch Fractional Coverage Inference (`agri_copernicusfm_mulch.pth`)

#### Command-Line Large-Scene GeoTIFF Mapping

```bash
python scripts/predict_geotiff.py \
  --s2 path/to/sentinel2_l1c_13band.tif \
  --s1 path/to/sentinel1_vv_vh_db.tif \
  --date-s2 2025-04-25 \
  --date-s1 2025-04-24 \
  --weights weights/agri_copernicusfm_mulch.pth \
  --stride 168 \
  --output outputs/mulch_fraction.tif \
  --preview outputs/mulch_preview.png
```

- Output GeoTIFF is a compressed single-band `Float32` raster in `[0.0, 1.0]` (`NoData = -9999.0`), preserving the exact CRS and geotransform of the Sentinel-2 input.
- Pass `--no-water-filter` to disable MNDWI water masking (`MNDWI > 0.0 -> 0.0`).

#### Python Programmatic Inference

```python
import sys
sys.path.insert(0, "src")

import torch
from inference import AgriCopernicusFMPredictor

predictor = AgriCopernicusFMPredictor(
    weights_path="weights/agri_copernicusfm_mulch.pth",
    device="cuda",
)

patch = torch.randn(15, 224, 224, dtype=torch.float32)
meta = torch.tensor([100.45, 38.93, 18742.0, 5.0176], dtype=torch.float32)
pred = predictor.predict_batch([patch], [meta])  # shape: [1, 224, 224], values in [0.0, 1.0]
```

### 5. Usage C — Reproducible End-to-End Fine-Tuning

Prepare CSV splits (`train.csv`, `val.csv`, `test.csv`) with columns `grid_location`, `processed_s1_path`, `processed_s2_l1c_path`, `date_s1`, `date_s2`, `label_path`, `mask_path`:

- **Option 1: Fine-tuning from continued-pretraining backbone** (loads `encoder`, initializes UPerHead/FCNHead):
```bash
python scripts/train.py \
  dataset.csv_files.train=data/train.csv \
  dataset.csv_files.val=data/val.csv \
  dataset.csv_files.test=data/test.csv \
  model.pretrained_path=weights/agri_copernicusfm_backbone.pth
```

- **Option 2: Cross-region warm-start transfer from fine-tuned mulch model** (loads full `encoder + neck + decoder + aux_head`):
```bash
python scripts/train.py \
  dataset.csv_files.train=data/new_region/train.csv \
  dataset.csv_files.val=data/new_region/val.csv \
  dataset.csv_files.test=data/new_region/test.csv \
  model.pretrained_path=null \
  warm_start_ckpt=weights/agri_copernicusfm_mulch.pth \
  lr=1e-5
```

- **Export compact release weights from trained checkpoints**:
```bash
# Export pure encoder backbone (.pth)
python scripts/export_release_weights.py --mode backbone --ckpt path/to/pretrain_ckpt.pth

# Export full fine-tuned regression weights (.pth)
python scripts/export_release_weights.py --mode finetuned --ckpt outputs/agri_copernicusfm_mulch/checkpoints/best.ckpt
```

---

## Repository Structure

```text
Agri-CopernicusFM-PlasticMulch/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── assets/
│   ├── scatter_comparison.png
│   └── representative_samples.png
├── configs/
│   ├── train.yaml
│   └── model/
│       ├── base_model.yaml
│       └── agri_copernicusfm_reg.yaml
├── src/
│   ├── factory.py
│   ├── datasets/
│   │   ├── base_dataset_wrapper.py
│   │   ├── custom_fuzzy_regression_wrapper.py
│   │   └── data_module.py
│   ├── inference/
│   │   ├── backbone.py
│   │   ├── predictor.py
│   │   └── tiler.py
│   ├── losses/
│   │   └── masked_weighted_loss.py
│   ├── util/
│   │   └── misc.py
│   └── models/
│       ├── lightning_task.py
│       ├── agri_copernicusfm_wrapper.py
│       └── backbone/
│           ├── model_vit.py
│           ├── dynamic_hypernetwork.py
│           ├── aurora/
│           ├── flexivit/
│           └── util/
├── scripts/
│   ├── train.py
│   ├── predict_geotiff.py
│   ├── export_release_weights.py
│   └── verify_release.py
└── weights/
    ├── README.md
    └── SHA256SUMS.txt
```

---

## Acknowledgements

This work builds upon several open-source remote sensing and computer vision foundations:
- [Copernicus-FM](https://github.com/zhu-xlab/Copernicus-FM) & [DOFA](https://github.com/zhu-xlab/DOFA) (dynamic wavelength hypernetwork & ViT backbone)
- [Microsoft Aurora](https://github.com/microsoft/aurora) (Fourier spatiotemporal expansion)
- [FlexiViT](https://github.com/google-research/big_vision) (pseudo-inverse patch embedding resizing)
- [OpenMMLab MMSegmentation](https://github.com/open-mmlab/mmsegmentation) (`Feature2Pyramid`, `UPerHead`, `FCNHead`)

---

## Citation

If you find this code or model useful in your research, please consider citing:

```bibtex
@misc{agri_copernicusfm_mulch_2026,
  title  = {Large-Area Sub-Pixel Agricultural Plastic Mulch Fractional Coverage Estimation via Physics-Informed Weak Supervision and Domain-Adapted Remote Sensing Foundation Models},
  author = {Your Name and Co-authors},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## License

Released under the [Apache License 2.0](LICENSE). See `LICENSE` for third-party attribution notices.
