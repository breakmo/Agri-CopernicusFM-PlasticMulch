from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np
import rasterio
import torch
import torch.nn.functional as F

from .base_dataset_wrapper import _BaseCustomS1S2Dataset


class _CustomFuzzyRegressionDataset(_BaseCustomS1S2Dataset):
    def __init__(self, config, split: str):
        self.label_column = getattr(config, "label_column", "label_path")
        self.mask_column = getattr(config, "mask_column", "mask_path")
        
        # PAMR (Parcel-Aware Masked Regularization) 空间正则轨参数
        pamr_cfg = getattr(config, "pamr", None)
        self.pamr_enabled = False
        if pamr_cfg is not None and getattr(pamr_cfg, "enabled", False):
            self.pamr_enabled = True
            self.pamr_drop_min = float(getattr(pamr_cfg, "drop_ratio_min", 0.30))
            self.pamr_drop_max = float(getattr(pamr_cfg, "drop_ratio_max", 0.50))
            self.pamr_block_size = int(getattr(pamr_cfg, "block_size", 16))
            if split == "train":
                print(f"[*] [Dataset:train] PAMR 空间正则轨激活: "
                      f"动态网格丢弃=[{self.pamr_drop_min*100:.0f}%, {self.pamr_drop_max*100:.0f}%], "
                      f"块大小={self.pamr_block_size}x{self.pamr_block_size}")

        super().__init__(config, split)

    def _build_entry(self, row: Dict[str, str]) -> Optional[Dict[str, Any]]:
        entry = super()._build_entry(row)
        if entry is None:
            return None
            
        # Parse label and mask paths
        try:
            entry["label_path"] = row[self.label_column]
            entry["mask_path"] = row[self.mask_column]
        except KeyError as exc:
            raise KeyError(f"CSV is missing column for label or mask") from exc
            
        if not (entry["label_path"] and entry["label_path"].strip()):
            raise ValueError(f"label column '{self.label_column}' cannot be empty.")
            
        if not (entry["mask_path"] and entry["mask_path"].strip()):
            raise ValueError(f"mask column '{self.mask_column}' cannot be empty.")
            
        entry["label_path"] = self._resolve_path(entry["label_path"], None)
        entry["mask_path"] = self._resolve_path(entry["mask_path"], None)
        
        # In processed fuzzy dataset, we use 'processed_s1' / 'processed_s1_path' and 'processed_s2_path'
        # Crucial: Foundation models are pretrained on L1C rasters; full fine-tuning must input L1C!
        if "processed_s1_path" in row and row["processed_s1_path"].strip():
            entry["s1_path"] = self._resolve_path(row["processed_s1_path"], None)
        elif "processed_s1" in row and row["processed_s1"].strip():
            entry["s1_path"] = self._resolve_path(row["processed_s1"], None)

        s2_col = getattr(self.dataset_config, "s2_column", None)
        if s2_col and s2_col in row and row[s2_col].strip():
            entry["s2_path"] = self._resolve_path(row[s2_col], None)
        elif getattr(self.dataset_config, "prefer_l1c", True) and "processed_s2_l1c_path" in row and row["processed_s2_l1c_path"].strip():
            entry["s2_path"] = self._resolve_path(row["processed_s2_l1c_path"], None)
        elif "processed_s2_path" in row and row["processed_s2_path"].strip():
            entry["s2_path"] = self._resolve_path(row["processed_s2_path"], None)

        if self.validate_files:
            if not os.path.exists(entry["label_path"]):
                return None
            if not os.path.exists(entry["mask_path"]):
                return None
            if entry["s1_path"] and not os.path.exists(entry["s1_path"]):
                return None
            if not os.path.exists(entry["s2_path"]):
                return None
                
        return entry

    def _load_single_band_tensor(self, path: str, is_float=True) -> torch.Tensor:
        with rasterio.open(path) as src:
            data = src.read(1)
            
        if is_float:
            data = data.astype(np.float32)
        else:
            data = data.astype(np.float32) # even mask should be float for computation

        tensor = torch.from_numpy(data)
        tensor = tensor.unsqueeze(0).unsqueeze(0) # [1, 1, H, W]
        
        tensor = F.interpolate(
            tensor,
            size=(self.image_resolution, self.image_resolution),
            mode="nearest",
        )
        return tensor.squeeze(0) # [1, H, W]

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        entry = self.entries[idx]
        
        # 1. Load Images
        s2 = self._read_raster(entry["s2_path"])
        expected_channels = self.mean_tensor.shape[0] if self.mean_tensor is not None else None
        
        if expected_channels == 10:
            # SatMAE standard 10 optical bands: [B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12]
            # In 13-band Sentinel-2 [B1..B12], indices are [1, 2, 3, 4, 5, 6, 7, 8, 11, 12]
            if s2.shape[0] >= 13:
                satmae_indices = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12]
                image = s2[satmae_indices, :, :]
            elif s2.shape[0] == 10:
                image = s2
            else:
                image = s2[:10, :, :]
        elif expected_channels == 13:
            # Optical S2 only (13 bands)
            image = s2
        else:
            # S1 + S2 (15 bands, e.g., CopernicusFM, DOFA)
            if entry.get("s1_path"):
                s1 = self._read_raster(entry["s1_path"])
                image = torch.cat([s1, s2], dim=0) # [15, H, W]
            else:
                image = s2
            
        image = self._normalize(image)
        
        # 2. Load Labels and Masks
        label = self._load_single_band_tensor(entry["label_path"], is_float=True) # [1, H, W]
        mask = self._load_single_band_tensor(entry["mask_path"], is_float=True) # [1, H, W]
        
        # PAMR (Parcel-Aware Masked Regularization) 空间正则轨：
        # 仅在训练阶段按地块网格尺度动态随机遮挡，迫使模型利用全局上下文表征，防止记忆高频局部噪声
        if self.split == "train" and self.pamr_enabled:
            _, H, W = mask.shape
            bs = self.pamr_block_size
            gh = max(1, H // bs)
            gw = max(1, W // bs)
            
            # 随机采样当前样本的丢弃比例
            drop_ratio = torch.empty(1).uniform_(self.pamr_drop_min, self.pamr_drop_max).item()
            # 构造网格级保留掩码 (1 为保留, 0 为丢弃)
            grid_keep = (torch.rand((1, 1, gh, gw)) >= drop_ratio).float()
            # 最近邻上采样回特征图尺寸
            spatial_mask = F.interpolate(grid_keep, size=(H, W), mode="nearest").squeeze(0) # [1, H, W]
            
            # 复合掩码：真实语义去噪掩码 * 动态空间网格正则掩码
            if spatial_mask.sum() > 0:
                mask = mask * spatial_mask

        # 3. Concatenate Label and Mask into Targets [2, H, W]
        targets = torch.cat([label, mask], dim=0)
        
        # 4. Augmentations (Flip)
        # Note: _random_flip_pair expects integer mask in typical segmentation
        # We will implement custom flip since our targets are floats
        if self.random_flip and torch.rand(1).item() > 0.5:
            image = torch.flip(image, dims=[2])
            targets = torch.flip(targets, dims=[2])
            
        if self.random_flip and torch.rand(1).item() > 0.5:
            image = torch.flip(image, dims=[1])
            targets = torch.flip(targets, dims=[1])

        meta = self._build_meta(entry)
        
        return image, targets, meta


class CustomFuzzyRegressionDatasetWrapper:
    def __init__(self, config):
        self.dataset_config = config

    def create_dataset(self):
        train = _CustomFuzzyRegressionDataset(self.dataset_config, "train")
        val = _CustomFuzzyRegressionDataset(self.dataset_config, "val")
        test = _CustomFuzzyRegressionDataset(self.dataset_config, "test")
        return train, val, test
