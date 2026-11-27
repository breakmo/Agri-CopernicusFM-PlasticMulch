from __future__ import annotations

import csv
import math
import os
from datetime import date
from typing import Any, Dict, List, Optional

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class _BaseCustomS1S2Dataset(Dataset):
    """Shared logic for parsing CSV rows, loading S1/S2 rasters and building metadata."""

    REF_DATE = date(1970, 1, 1)

    def __init__(self, config, split: str):
        super().__init__()
        self.dataset_config = config
        self.split = split
        self.image_resolution = config.image_resolution
        self.s1_root = getattr(config, "s1_root", None)
        self.s2_root = getattr(config, "s2_root", None)
        self.validate_files = getattr(config, "validate_files", False)
        self.pixel_size_m = getattr(config, "pixel_size_m", 10)
        self.patch_area = getattr(
            config,
            "patch_area",
            (self.image_resolution * self.pixel_size_m / 1000.0) ** 2,
        )
        self.random_flip = getattr(config, "random_flip", True)

        band_stats = getattr(config, "band_stats", None)
        if band_stats is not None:
            mean = torch.tensor(band_stats["mean"], dtype=torch.float32)
            std = torch.tensor(band_stats["std"], dtype=torch.float32)
            self.mean_tensor = mean.view(-1, 1, 1)
            self.std_tensor = std.view(-1, 1, 1)
        else:
            self.mean_tensor = None
            self.std_tensor = None

        columns = getattr(config, "csv_columns", {})
        self.col_coord = columns.get("grid", "grid_location_str")
        self.col_s1 = columns.get("s1_path", "s1_path")
        self.col_s2 = columns.get("s2_path", "s2_path")
        self.col_date_s1 = columns.get("date_s1", "date_s1")
        self.col_date_s2 = columns.get("date_s2", "date_s2")

        self.entries = self._load_csv(split)

    def _csv_files(self) -> Any:
        csv_group = getattr(self.dataset_config, "csv_files", None)
        if csv_group is None:
            raise ValueError(
                "dataset config is missing csv_files; please point train/val/test to CSV files."
            )
        return csv_group

    def _resolve_csv_path(self, split: str) -> str:
        csv_group = self._csv_files()
        path = None
        if isinstance(csv_group, dict):
            path = csv_group.get(split)
        else:
            try:
                path = csv_group[split]
            except Exception:
                path = getattr(csv_group, split, None)
        if path is None:
            raise ValueError(f"csv_files does not provide a path for split '{split}'.")
        return os.path.expanduser(path)

    def _load_csv(self, split: str) -> List[Dict[str, Any]]:
        csv_path = self._resolve_csv_path(split)
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"{split} CSV {csv_path} was not found.")

        entries: List[Dict[str, Any]] = []
        with open(csv_path, "r", encoding="utf-8", newline="") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                entry = self._build_entry(row)
                if entry is None:
                    continue
                entries.append(entry)

        if not entries:
            raise ValueError(f"No valid samples parsed from {split} CSV {csv_path}.")
        return entries

    def _resolve_path(self, path_value: str, root: Optional[str]) -> str:
        if os.path.isabs(path_value):
            return path_value
        if root:
            return os.path.join(root, path_value)
        return path_value

    @staticmethod
    def _parse_coord(coord_str: str) -> torch.Tensor:
        parts = coord_str.replace(" ", "").split("_")
        if len(parts) < 2:
            raise ValueError(f"grid_location_str has to be 'lon_lat', got: {coord_str}")
        lon = float(parts[0])
        lat = float(parts[1])
        return torch.tensor([lon, lat], dtype=torch.float32)

    @classmethod
    def _parse_time(cls, value: str) -> float:
        try:
            year = int(value[:4])
            month = int(value[4:6])
            day = int(value[6:8])
            return float((date(year, month, day) - cls.REF_DATE).days)
        except Exception:
            return float("nan")

    @staticmethod
    def _combine_times(values: List[float]) -> float:
        valid = [v for v in values if not math.isnan(v)]
        if not valid:
            return float("nan")
        return float(sum(valid) / len(valid))

    def _build_entry(self, row: Dict[str, str]) -> Optional[Dict[str, Any]]:
        try:
            coord = self._parse_coord(row[self.col_coord])
            time_s1 = self._parse_time(row.get(self.col_date_s1, ""))
            time_s2 = self._parse_time(row.get(self.col_date_s2, ""))
            entry = {
                "s1_path": self._resolve_path(row[self.col_s1], self.s1_root),
                "s2_path": self._resolve_path(row[self.col_s2], self.s2_root),
                "coord": coord,
                "time": self._combine_times([time_s1, time_s2]),
            }
        except KeyError as exc:
            raise KeyError(f"CSV is missing a required column: {exc}") from exc

        if self.validate_files:
            if not (os.path.exists(entry["s1_path"]) and os.path.exists(entry["s2_path"])):
                print(
                    f"[WARN] sample skipped because files are missing: "
                    f"{entry['s1_path']} / {entry['s2_path']}"
                )
                return None
        return entry

    def _read_raster(self, path: str) -> torch.Tensor:
        with rasterio.open(path) as src:
            array = src.read().astype(np.float32)
        tensor = torch.from_numpy(array)
        tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
        tensor = tensor.unsqueeze(0)
        tensor = F.interpolate(
            tensor,
            size=(self.image_resolution, self.image_resolution),
            mode="bilinear",
            align_corners=False,
        )
        return tensor.squeeze(0)

    def _normalize(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.mean_tensor is None or self.std_tensor is None:
            return tensor
        return (tensor - self.mean_tensor) / self.std_tensor

    def _random_flip_pair(
        self, image: torch.Tensor, mask: Optional[torch.Tensor] = None
    ):
        if not self.random_flip or self.split != "train":
            return image, mask
        if torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=[1])
            if mask is not None:
                mask = torch.flip(mask, dims=[0])
        if torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=[2])
            if mask is not None:
                mask = torch.flip(mask, dims=[1])
        return image, mask

    def _build_meta(self, entry: Dict[str, Any]) -> torch.Tensor:
        lon, lat = entry["coord"]
        return torch.tensor(
            [float(lon), float(lat), float(entry["time"]), float(self.patch_area)],
            dtype=torch.float32,
        )


class _CustomS1S2ClassificationDataset(_BaseCustomS1S2Dataset):
    def __init__(self, config, split: str):
        self.label_column = getattr(config, "label_column", "label")
        super().__init__(config, split)

    def _build_entry(self, row: Dict[str, str]) -> Optional[Dict[str, Any]]:
        entry = super()._build_entry(row)
        if entry is None:
            return None
        try:
            entry["label"] = int(row[self.label_column])
        except ValueError as exc:
            raise ValueError(
                f"Column '{self.label_column}' must contain integer labels."
            ) from exc
        except KeyError as exc:
            raise KeyError(f"CSV is missing column '{self.label_column}'") from exc
        return entry

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        entry = self.entries[idx]
        s1 = self._read_raster(entry["s1_path"])
        s2 = self._read_raster(entry["s2_path"])
        image = torch.cat([s1, s2], dim=0)
        image = self._normalize(image)
        image, _ = self._random_flip_pair(image, None)
        meta = self._build_meta(entry)
        label = entry["label"]
        return image, label, meta


class CustomS1S2CSVClassificationDataset:
    """Hydra dataset factory so factory.create_dataset can instantiate splits."""

    def __init__(self, config):
        self.dataset_config = config

    def create_dataset(self):
        train = _CustomS1S2ClassificationDataset(self.dataset_config, "train")
        val = _CustomS1S2ClassificationDataset(self.dataset_config, "val")
        test = _CustomS1S2ClassificationDataset(self.dataset_config, "test")
        return train, val, test
