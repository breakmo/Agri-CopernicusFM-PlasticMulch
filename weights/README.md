# Model Weights (`weights/`)

Large model weight files (`*.pth`, `*.ckpt`) are excluded from regular Git commits via `.gitignore` (GitHub enforces a 100 MB per-file Git limit) and are distributed via **GitHub Releases**.

## Released Weights (Model Zoo)

| File | Weight Type | Modules Included | Parameters | Size | Primary Use Case | SHA-256 |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **`agri_copernicusfm_backbone.pth`** | `backbone_pretrained` | Pure `CopernicusFMViT` ViT-Base Encoder (203 tensors) | 139.45M | **532.03 MB** | General agricultural RS feature extraction (`AgriCopernicusFMBackbone`) & downstream fine-tuning initialization (`scripts/train.py`) | `ac92441fc49127a102b4dd4985821fe3c740cd167691b719e14915d11f211c6a` |
| **`agri_copernicusfm_mulch.pth`** | `task_finetuned_mulch` | Encoder + `Feature2Pyramid` + `UPerHead` + `FCNHead` (296 tensors) | 180.58M | **688.93 MB** | Ready-to-use 10 m sub-pixel plastic mulch fractional coverage inference (`scripts/predict_geotiff.py`) & cross-region warm-start fine-tuning | `a1b8aae4f8ae9d6e0d2e251bae140c64e46cff0e21d0fe07de8e4448e9a8fd0a` |

Both checkpoints are stored in clean FP32 tensor format compatible with PyTorch 2.6+ `weights_only=True` and verified for bit-exact forward equivalence (`max_abs_diff = 0.0`) against their full training checkpoints.

## Setup & Integrity Check

1. Download the desired `.pth` file(s) from the **Releases** page into this `weights/` directory.
2. Verify SHA-256 checksums:

```bash
# Linux / macOS
sha256sum -c weights/SHA256SUMS.txt

# Windows PowerShell
Get-FileHash weights/agri_copernicusfm_backbone.pth, weights/agri_copernicusfm_mulch.pth -Algorithm SHA256
```

## Publishing Both Weights to GitHub Releases

```bash
gh release create v1.0.0 \
  weights/agri_copernicusfm_backbone.pth \
  weights/agri_copernicusfm_mulch.pth \
  weights/SHA256SUMS.txt \
  --title "Agri-CopernicusFM — Backbone & Plastic Mulch Weights" \
  --notes "Includes lossless FP32 continued-pretraining backbone (532.03 MB) and full fine-tuned plastic mulch regression weights (688.93 MB). Both weights_only=True compatible."
```
