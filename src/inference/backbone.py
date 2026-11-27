# -*- coding: utf-8 -*-
"""Standalone multi-modal feature extractor for the Agri-CopernicusFM continued-pretraining backbone."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import yaml
from omegaconf import DictConfig

from models.backbone.model_vit import vit_base_patch16
from .predictor import BAND_WAVELENGTHS, BAND_BANDWIDTHS, DEFAULT_MODEL_CONFIG, REPO_ROOT, _safe_torch_load

DEFAULT_BACKBONE_WEIGHTS = REPO_ROOT / "weights" / "agri_copernicusfm_backbone.pth"


class AgriCopernicusFMBackbone:
    """
    Standalone feature extractor wrapping the domain-adapted Agri-CopernicusFM ViT-Base encoder.
    Supports:
      - Clean backbone release weights (`weights/agri_copernicusfm_backbone.pth`, strict=True)
      - Raw continued-pretraining checkpoints (`checkpoint-29.pth`, automatically filters encoder keys)
      - Fine-tuned checkpoints (`weights/agri_copernicusfm_mulch.pth`, extracts `encoder.*` weights)
    """

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        model_config_path: Optional[str | Path] = None,
        device: str = "cuda",
        use_amp: bool = True,
        intermediate_indices: Tuple[int, ...] = (2, 5, 8, 11),
    ):
        self.use_amp = use_amp
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

        cfg_path = Path(model_config_path) if model_config_path else DEFAULT_MODEL_CONFIG
        if not cfg_path.exists():
            raise FileNotFoundError(f"Model config not found: {cfg_path}")
        with open(cfg_path, "r", encoding="utf-8") as f:
            model_cfg = DictConfig(yaml.safe_load(f))
        self.band_stats = model_cfg.band_stats

        self.encoder = vit_base_patch16(
            num_classes=0,
            return_intermediate=True,
            intermediate_indices=list(intermediate_indices),
            global_pool=False,
        )

        ckpt_file = Path(weights_path) if weights_path else DEFAULT_BACKBONE_WEIGHTS
        if not ckpt_file.exists():
            raise FileNotFoundError(
                f"Backbone weights not found: {ckpt_file}. "
                "Download 'agri_copernicusfm_backbone.pth' from GitHub Releases into weights/."
            )

        ckpt = _safe_torch_load(ckpt_file)
        if isinstance(ckpt, dict):
            sd = ckpt.get("state_dict", ckpt.get("model", ckpt))
        else:
            sd = ckpt

        if any(k.startswith("encoder.") for k in sd.keys()):
            sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}

        enc_keys = set(self.encoder.state_dict().keys())
        filtered_sd = {k: v for k, v in sd.items() if k in enc_keys}
        msg = self.encoder.load_state_dict(filtered_sd, strict=True)
        print(
            f"[Backbone] Loaded {ckpt_file.name} on {self.device} "
            f"(missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)})"
        )

        self.encoder = self.encoder.to(self.device).eval()
        self.mean_t = torch.tensor(self.band_stats.mean, dtype=torch.float32).view(-1, 1, 1).to(self.device)
        self.std_t = torch.tensor(self.band_stats.std, dtype=torch.float32).view(-1, 1, 1).to(self.device)

    @torch.no_grad()
    def extract_features(
        self,
        patch_list: List[torch.Tensor],
        meta_list: List[torch.Tensor],
    ) -> Dict[str, object]:
        """
        Extract multi-scale spatial feature maps and pooled global embeddings.

        Args:
            patch_list: List[Tensor] of shape [15, 224, 224] (2x S1 dB + 13x S2 L1C TOA DN).
            meta_list:  List[Tensor] of shape [4] -> [lon_wgs84, lat_wgs84, time_days, patch_area_km2].

        Returns:
            dict with:
              - "multi_scale_features": List[Tensor] (4 feature maps, each [B, 768, 14, 14] on CPU)
              - "global_embedding":     Tensor of shape [B, 768] (spatial mean of final layer on CPU)
        """
        if not patch_list:
            return {"multi_scale_features": [], "global_embedding": torch.empty(0, 768)}

        patches = torch.stack(patch_list).to(self.device)
        metas = torch.stack(meta_list).to(self.device)
        norm_patches = (patches - self.mean_t) / self.std_t

        use_cuda_amp = (self.device.type == "cuda" and self.use_amp)
        with torch.amp.autocast("cuda", enabled=use_cuda_amp):
            _, feats = self.encoder(
                norm_patches,
                metas,
                BAND_WAVELENGTHS,
                BAND_BANDWIDTHS,
                None,
                "spectral",
                16,
            )

        feats_cpu = [f.float().cpu() for f in feats]
        global_emb = feats_cpu[-1].mean(dim=(2, 3))
        return {
            "multi_scale_features": feats_cpu,
            "global_embedding": global_emb,
        }
