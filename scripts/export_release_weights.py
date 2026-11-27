# -*- coding: utf-8 -*-
"""
Export clean FP32 release weights (.pth) compatible with PyTorch 2.6+ `weights_only=True`.

Supports two release modes:
  1. `--mode backbone`:  Extracts pure ViT-Base encoder weights (203 tensors, ~532 MB) from
                         the continued-pretraining checkpoint (stripping optimizer/scaler/MAE decoder).
  2. `--mode finetuned`: Extracts complete plastic mulch regression weights (296 tensors, ~689 MB)
                         from a full PyTorch Lightning checkpoint (stripping optimizer/scheduler states).
"""

import argparse
import hashlib
import sys
from pathlib import Path

import torch
import yaml
from omegaconf import DictConfig, OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from factory import create_model
from inference.predictor import BAND_WAVELENGTHS, BAND_BANDWIDTHS
from models.backbone.model_vit import vit_base_patch16


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def update_checksum_file(checksum_file: Path, filename: str, digest: str) -> None:
    entries = {}
    if checksum_file.exists():
        for line in checksum_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 2:
                entries[parts[1]] = parts[0]
    entries[filename] = digest
    lines = [f"{entries[fn]}  {fn}\n" for fn in sorted(entries.keys())]
    checksum_file.write_text("".join(lines), encoding="utf-8")


def export_backbone(ckpt_path: Path, out_path: Path, verify: bool = True) -> None:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Source continued-pretraining checkpoint not found: {ckpt_path}")

    enc = vit_base_patch16(
        num_classes=0,
        return_intermediate=True,
        intermediate_indices=[2, 5, 8, 11],
        global_pool=False,
    )
    enc_keys = set(enc.state_dict().keys())

    print(f"[Export:Backbone] Loading source checkpoint: {ckpt_path}")
    raw_ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    raw_sd = raw_ckpt["model"] if isinstance(raw_ckpt, dict) and "model" in raw_ckpt else raw_ckpt

    filtered_sd = {k: v.detach().cpu().contiguous() for k, v in raw_sd.items() if k in enc_keys}
    missing = enc_keys - set(filtered_sd.keys())
    if missing:
        raise RuntimeError(f"Missing {len(missing)} encoder keys: {sorted(missing)[:5]}")

    payload = {
        "state_dict": filtered_sd,
        "metadata": {
            "weight_type": "backbone_pretrained",
            "model_name": "Agri-CopernicusFM Continued-Pretraining Backbone",
            "architecture": "CopernicusFM ViT-Base Encoder (Dynamic Spectral Hypernetwork + Fourier Meta)",
            "input_channels": 15,
            "input_order": "S1(VV,VH dB) + S2_L1C(B1,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B10,B11,B12 TOA DN)",
            "epoch": int(raw_ckpt.get("epoch", 29)) if isinstance(raw_ckpt, dict) else 29,
            "source_checkpoint": ckpt_path.name,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_path))

    src_mb = ckpt_path.stat().st_size / (1024 * 1024)
    dst_mb = out_path.stat().st_size / (1024 * 1024)
    digest = sha256_file(out_path)
    num_params = sum(v.numel() for v in filtered_sd.values())
    print(f"[Export:Backbone] Saved clean encoder weights: {out_path}")
    print(f"                  Parameters : {num_params:,} ({len(filtered_sd)} tensors)")
    print(f"                  Size       : {src_mb:.2f} MB -> {dst_mb:.2f} MB ({dst_mb / src_mb * 100:.1f}%)")
    print(f"                  SHA-256    : {digest}")

    checksum_file = out_path.parent / "SHA256SUMS.txt"
    update_checksum_file(checksum_file, out_path.name, digest)
    print(f"[Export:Backbone] Updated checksum file: {checksum_file}")

    if verify:
        reloaded = torch.load(str(out_path), map_location="cpu", weights_only=True)
        enc_a = vit_base_patch16(num_classes=0, return_intermediate=True, intermediate_indices=[2, 5, 8, 11], global_pool=False).eval()
        enc_b = vit_base_patch16(num_classes=0, return_intermediate=True, intermediate_indices=[2, 5, 8, 11], global_pool=False).eval()
        enc_a.load_state_dict({k: v for k, v in raw_sd.items() if k in enc_keys}, strict=True)
        enc_b.load_state_dict(reloaded["state_dict"], strict=True)

        torch.manual_seed(42)
        x = torch.randn(1, 15, 224, 224)
        meta = torch.tensor([[100.45, 38.93, 18742.0, 5.0176]], dtype=torch.float32)
        with torch.no_grad():
            _, feats_a = enc_a(x, meta, BAND_WAVELENGTHS, BAND_BANDWIDTHS, None, "spectral", 16)
            _, feats_b = enc_b(x, meta, BAND_WAVELENGTHS, BAND_BANDWIDTHS, None, "spectral", 16)
        max_diff = max(float((fa - fb).abs().max().item()) for fa, fb in zip(feats_a, feats_b))
        assert max_diff == 0.0, f"Backbone output mismatch: max_diff={max_diff}"
        print(f"[Verify:Backbone] Bit-exact equivalence verified (weights_only=True, max_abs_diff={max_diff:.1e})!")


def export_finetuned(ckpt_path: Path, out_path: Path, verify: bool = True) -> None:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Source fine-tuned checkpoint not found: {ckpt_path}")

    with open(REPO_ROOT / "configs" / "model" / "agri_copernicusfm_reg.yaml", "r", encoding="utf-8") as f:
        model_cfg = DictConfig(yaml.safe_load(f))
    model_cfg.pretrained_path = None

    cfg = OmegaConf.create({
        "task": "regression",
        "dataset": {
            "image_resolution": 224,
            "num_channels": 15,
            "num_classes": 1,
            "sensor_mix": "s1s2",
            "input_mode": "spectral",
            "kernel_size": 16,
            "band_wavelengths": BAND_WAVELENGTHS,
            "band_bandwidths": BAND_BANDWIDTHS,
            "key": "s1s2",
            "language_embed": None,
            "band_stats": {
                "mean": model_cfg.band_stats.mean,
                "std": model_cfg.band_stats.std,
            },
        },
    })

    model = create_model(cfg, model_cfg, cfg.dataset)
    model_keys = set(model.state_dict().keys())

    print(f"[Export:FineTuned] Loading source Lightning checkpoint: {ckpt_path}")
    raw_ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    raw_sd = raw_ckpt.get("state_dict", raw_ckpt)

    filtered_sd = {k: v.detach().cpu().contiguous() for k, v in raw_sd.items() if k in model_keys}
    missing = model_keys - set(filtered_sd.keys())
    if missing:
        raise RuntimeError(f"Missing {len(missing)} required model keys: {sorted(missing)[:5]}")

    payload = {
        "state_dict": filtered_sd,
        "metadata": {
            "weight_type": "task_finetuned_mulch",
            "model_name": "Agri-CopernicusFM (Plastic Mulch Fractional Coverage)",
            "architecture": "CopernicusFM ViT-Base + Feature2Pyramid + UPerHead + FCNHead",
            "input_channels": 15,
            "input_order": "S1(VV,VH dB) + S2_L1C(B1,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B10,B11,B12 TOA DN)",
            "output_range": [0.0, 1.0],
            "epoch": int(raw_ckpt.get("epoch", 26)),
            "val_rmse": 0.0347,
            "independent_test_metrics_n100": {
                "r2": 0.5218,
                "rmse": 0.1101,
                "mae": 0.0830,
                "bias": 0.0355,
            },
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_path))

    src_mb = ckpt_path.stat().st_size / (1024 * 1024)
    dst_mb = out_path.stat().st_size / (1024 * 1024)
    digest = sha256_file(out_path)
    num_params = sum(v.numel() for v in filtered_sd.values())
    print(f"[Export:FineTuned] Saved clean weights: {out_path}")
    print(f"                   Parameters : {num_params:,} ({len(filtered_sd)} tensors)")
    print(f"                   Size       : {src_mb:.2f} MB -> {dst_mb:.2f} MB ({dst_mb / src_mb * 100:.1f}%)")
    print(f"                   SHA-256    : {digest}")

    checksum_file = out_path.parent / "SHA256SUMS.txt"
    update_checksum_file(checksum_file, out_path.name, digest)
    print(f"[Export:FineTuned] Updated checksum file: {checksum_file}")

    if verify:
        reloaded = torch.load(str(out_path), map_location="cpu", weights_only=True)
        model_a = create_model(cfg, model_cfg, cfg.dataset).eval()
        model_b = create_model(cfg, model_cfg, cfg.dataset).eval()
        model_a.load_state_dict({k: v for k, v in raw_sd.items() if k in model_keys}, strict=True)
        model_b.load_state_dict(reloaded["state_dict"], strict=True)

        torch.manual_seed(42)
        x = torch.randn(1, 15, 224, 224)
        meta = torch.tensor([[100.45, 38.93, 18742.0, 5.0176]], dtype=torch.float32)
        with torch.no_grad():
            out_a, _ = model_a(x, meta)
            out_b, _ = model_b(x, meta)
        max_diff = float((out_a - out_b).abs().max().item())
        assert max_diff == 0.0, f"Output mismatch detected: max_diff={max_diff}"
        print(f"[Verify:FineTuned] Bit-exact equivalence verified (weights_only=True, max_abs_diff={max_diff:.1e})!")


def main():
    parser = argparse.ArgumentParser(description="Export clean FP32 release weights (backbone or finetuned).")
    parser.add_argument("--mode", choices=["backbone", "finetuned"], default="finetuned", help="Export mode")
    parser.add_argument("--ckpt", type=Path, required=True, help="Input checkpoint path (.pth or .ckpt)")
    parser.add_argument("--out", type=Path, default=None, help="Output clean .pth path")
    parser.add_argument("--no-verify", action="store_true", help="Skip bit-exact forward equivalence test")
    args = parser.parse_args()

    if args.mode == "backbone":
        out = args.out or (REPO_ROOT / "weights" / "agri_copernicusfm_backbone.pth")
        export_backbone(args.ckpt, out, verify=not args.no_verify)
    else:
        out = args.out or (REPO_ROOT / "weights" / "agri_copernicusfm_mulch.pth")
        export_finetuned(args.ckpt, out, verify=not args.no_verify)


if __name__ == "__main__":
    main()
