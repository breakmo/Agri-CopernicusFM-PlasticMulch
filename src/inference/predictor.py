# -*- coding: utf-8 -*-
"""Standalone inference wrapper for Agri-CopernicusFM."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import torch
import yaml
from omegaconf import DictConfig, OmegaConf

from factory import create_model

# 15-channel spectral encodings: 2x Sentinel-1 (VV, VH) + 13x Sentinel-2 L1C (B1..B12)
BAND_WAVELENGTHS = [3750, 3750, 443, 490, 560, 665, 705, 740, 783, 842, 865, 945, 1375, 1610, 2190]
BAND_BANDWIDTHS = [1000000000, 1000000000, 20, 65, 35, 30, 15, 15, 20, 115, 20, 20, 30, 90, 180]

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_CONFIG = REPO_ROOT / "configs" / "model" / "agri_copernicusfm_reg.yaml"
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "weights" / "agri_copernicusfm_mulch.pth"


def _safe_torch_load(path: Path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(str(path), map_location="cpu", weights_only=False)


class AgriCopernicusFMPredictor:
    """
    Standalone inference engine for Agri-CopernicusFM plastic mulch mapping.
    Loads either lightweight release weights (.pth) or a full Lightning checkpoint (.ckpt).
    """

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        model_config_path: Optional[str | Path] = None,
        device: str = "cuda",
        use_amp: bool = True,
        patch_size: int = 224,
    ):
        self.patch_size = patch_size
        self.use_amp = use_amp
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

        cfg_path = Path(model_config_path) if model_config_path else DEFAULT_MODEL_CONFIG
        if not cfg_path.exists():
            raise FileNotFoundError(f"Model config not found: {cfg_path}")
        with open(cfg_path, "r", encoding="utf-8") as f:
            model_cfg = DictConfig(yaml.safe_load(f))

        # Skip backbone pretraining file when full fine-tuned weights are loaded
        model_cfg.pretrained_path = None
        self.band_stats = model_cfg.band_stats

        cfg = OmegaConf.create({
            "task": "regression",
            "use_amp": self.use_amp and self.device.type == "cuda",
            "dataset": {
                "image_resolution": self.patch_size,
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
                    "mean": self.band_stats.mean,
                    "std": self.band_stats.std,
                },
            },
        })

        self.model = create_model(cfg, model_cfg, cfg.dataset)

        ckpt_file = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
        if not ckpt_file.exists():
            raise FileNotFoundError(
                f"Weights file not found: {ckpt_file}. "
                "Download 'agri_copernicusfm_mulch.pth' into weights/ or specify --weights."
            )

        checkpoint = _safe_torch_load(ckpt_file)
        if isinstance(checkpoint, dict):
            meta_info = checkpoint.get("metadata", {})
            if isinstance(meta_info, dict) and meta_info.get("weight_type") == "backbone_pretrained":
                raise ValueError(
                    f"'{ckpt_file.name}' is a continued-pretraining BACKBONE checkpoint (without the fine-tuned "
                    "plastic mulch decoder head). Use 'agri_copernicusfm_mulch.pth' for mulch inference, "
                    "or use AgriCopernicusFMBackbone / scripts/train.py to load backbone weights."
                )
        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        model_keys = set(self.model.state_dict().keys())
        filtered_sd = {k: v for k, v in state_dict.items() if k in model_keys}
        if len(filtered_sd) < len(model_keys):
            missing_n = len(model_keys - set(filtered_sd.keys()))
            raise ValueError(
                f"Checkpoint '{ckpt_file.name}' is missing {missing_n} decoder/head parameters required for "
                "plastic mulch inference. Please pass the full fine-tuned weights ('agri_copernicusfm_mulch.pth')."
            )
        msg = self.model.load_state_dict(filtered_sd, strict=True)
        print(
            f"[Predictor] Loaded {ckpt_file.name} on {self.device} "
            f"(missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)})"
        )

        self.model = self.model.to(self.device).eval()
        self.mean_t = torch.tensor(self.band_stats.mean, dtype=torch.float32).view(-1, 1, 1).to(self.device)
        self.std_t = torch.tensor(self.band_stats.std, dtype=torch.float32).view(-1, 1, 1).to(self.device)

    @torch.no_grad()
    def predict_batch(self, patch_list: List[torch.Tensor], meta_list: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            patch_list: List[Tensor] of shape [15, 224, 224] (2x S1 dB + 13x S2 L1C TOA DN).
            meta_list:  List[Tensor] of shape [4] -> [lon_wgs84, lat_wgs84, time_days, patch_area_km2].
        Returns:
            Float32 CPU Tensor of shape [B, 224, 224] in [0.0, 1.0].
        """
        if not patch_list:
            return torch.empty(0, self.patch_size, self.patch_size)

        patches = torch.stack(patch_list).to(self.device)
        metas = torch.stack(meta_list).to(self.device)
        norm_patches = (patches - self.mean_t) / self.std_t

        use_cuda_amp = (self.device.type == "cuda" and self.use_amp)
        with torch.amp.autocast("cuda", enabled=use_cuda_amp):
            out, _ = self.model(norm_patches, metas)

        return torch.clamp(out.squeeze(1), 0.0, 1.0).cpu()
