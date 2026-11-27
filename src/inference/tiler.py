# -*- coding: utf-8 -*-
"""Row-strip streaming GeoTIFF sliding-window inference & seamless mosaicking."""

from __future__ import annotations

import datetime
import math
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window
import torch


def create_2d_blend_window(patch_size: int) -> np.ndarray:
    """2D Hanning/cosine window (1.0 at center, decaying smoothly toward edges)."""
    w1d = np.sin(np.linspace(0.0, np.pi, patch_size)) ** 2
    w2d = np.outer(w1d, w1d)
    return np.maximum(w2d, 1e-4).astype(np.float32)


class GeoTilerAndStitcher:
    REF_DATE = datetime.date(1970, 1, 1)

    @classmethod
    def validate_sources(cls, s2_path: str, s1_path: Optional[str] = None) -> None:
        if not s2_path or not Path(s2_path).exists():
            raise FileNotFoundError(f"Sentinel-2 GeoTIFF not found: {s2_path}")

        with rasterio.open(s2_path) as s2_ds:
            if s2_ds.count < 13:
                raise ValueError(f"Sentinel-2 requires 13 bands (B1..B12), got {s2_ds.count}: {s2_path}")
            if s2_ds.crs is None:
                raise ValueError(f"Sentinel-2 GeoTIFF missing CRS: {s2_path}")
            s2_crs, s2_shape, s2_trans = s2_ds.crs, (s2_ds.height, s2_ds.width), s2_ds.transform

        if s1_path and Path(s1_path).exists():
            with rasterio.open(s1_path) as s1_ds:
                if s1_ds.count < 2:
                    raise ValueError(f"Sentinel-1 requires >= 2 bands (VV, VH), got {s1_ds.count}: {s1_path}")
                if s1_ds.crs != s2_crs:
                    raise ValueError(f"CRS mismatch: S1={s1_ds.crs} vs S2={s2_crs}")
                if (s1_ds.height, s1_ds.width) != s2_shape:
                    raise ValueError(f"Shape mismatch: S1={(s1_ds.height, s1_ds.width)} vs S2={s2_shape}")
                if not np.allclose(list(s1_ds.transform), list(s2_trans), atol=1e-3):
                    raise ValueError("Affine transform mismatch between Sentinel-1 and Sentinel-2.")

    @classmethod
    def _parse_single_date(cls, date_str: Optional[str]) -> float:
        if not date_str or not str(date_str).strip():
            return float("nan")
        try:
            clean = str(date_str).replace("-", "").replace("/", "").strip()
            m, d = int(clean[4:6]), int(clean[6:8])
            return float((datetime.date(2021, m, d) - cls.REF_DATE).days)
        except Exception:
            try:
                parts = [int(x) for x in str(date_str).replace("/", "-").split("-")]
                return float((datetime.date(2021, parts[1], parts[2]) - cls.REF_DATE).days)
            except Exception:
                return float("nan")

    @classmethod
    def compute_combined_time_days(
        cls,
        date_s2: Optional[str] = None,
        date_s1: Optional[str] = None,
    ) -> float:
        t_s2 = cls._parse_single_date(date_s2)
        t_s1 = cls._parse_single_date(date_s1)
        valid = [v for v in (t_s2, t_s1) if not math.isnan(v)]
        return float(sum(valid) / len(valid)) if valid else 18742.0

    @classmethod
    def run_sliding_window_inference(
        cls,
        s2_path: str,
        predictor,
        s1_path: Optional[str] = None,
        date_s2: str = "2025-04-25",
        date_s1: Optional[str] = None,
        patch_size: int = 224,
        stride: int = 168,
        batch_size: int = 8,
        nodata_s2: Optional[float] = None,
        nodata_s1: Optional[float] = None,
        filter_water: bool = True,
        water_threshold: float = 0.0,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[np.ndarray, dict]:
        cls.validate_sources(s2_path, s1_path)

        with rasterio.open(s2_path) as s2_ds:
            H, W = s2_ds.height, s2_ds.width
            crs, trans = s2_ds.crs, s2_ds.transform
            s2_meta = s2_ds.meta.copy()
            s2_nodata = s2_ds.nodata

            s1_ds = rasterio.open(s1_path) if (s1_path and Path(s1_path).exists()) else None
            s1_nodata = s1_ds.nodata if s1_ds is not None else None

            # Auto-detect radiometric scaling on a small center sample
            cw, ch = min(400, W), min(400, H)
            sample_win = Window(max(0, W // 2 - cw // 2), max(0, H // 2 - ch // 2), cw, ch)
            s2_sample = s2_ds.read(1, window=sample_win).astype(np.float32)
            s2_pos = s2_sample[s2_sample > 0]
            if len(s2_pos) == 0:
                s2_sample = s2_ds.read(1, window=Window(0, 0, cw, ch)).astype(np.float32)
                s2_pos = s2_sample[s2_sample > 0]
            scale_s2 = 10000.0 if (len(s2_pos) > 0 and float(np.max(s2_pos)) <= 2.0) else 1.0

            convert_s1_db = False
            if s1_ds is not None:
                s1_sample = s1_ds.read(1, window=sample_win).astype(np.float32)
                s1_pos = s1_sample[np.isfinite(s1_sample) & (s1_sample != 0)]
                if len(s1_pos) == 0:
                    s1_sample = s1_ds.read(1, window=Window(0, 0, cw, ch)).astype(np.float32)
                    s1_pos = s1_sample[np.isfinite(s1_sample) & (s1_sample != 0)]
                if len(s1_pos) > 0 and np.all(s1_pos > 0) and float(np.max(s1_pos)) <= 5.0:
                    convert_s1_db = True

            patch_area = float((patch_size * 10 / 1000.0) ** 2)
            time_days = cls.compute_combined_time_days(date_s2=date_s2, date_s1=date_s1)

            # Small-image fallback (< 224x224)
            if H < patch_size or W < patch_size:
                s2_full = s2_ds.read(list(range(1, 14))).astype(np.float32) * scale_s2
                if s1_ds is not None:
                    s1_full = s1_ds.read([1, 2]).astype(np.float32)
                    if convert_s1_db:
                        s1_full = 10.0 * np.log10(np.maximum(s1_full, 1e-6))
                    s1_ds.close()
                else:
                    s1_full = np.empty((2, H, W), dtype=np.float32)
                    s1_full[0], s1_full[1] = -11.81, -20.52

                val_mask = np.all(np.isfinite(s2_full), axis=0) & np.any(s2_full > 0, axis=0)
                scene = np.nan_to_num(np.concatenate([s1_full, s2_full], axis=0), nan=0.0, posinf=0.0, neginf=0.0)
                scene_pad = np.pad(scene, ((0, 0), (0, max(0, patch_size - H)), (0, max(0, patch_size - W))), mode="reflect")
                x_geo, y_geo = trans * (patch_size // 2, patch_size // 2)
                lons, lats = transform(crs, "EPSG:4326", [x_geo], [y_geo])
                meta_t = torch.tensor([float(lons[0]), float(lats[0]), time_days, patch_area], dtype=torch.float32)

                pred = predictor.predict_batch([torch.from_numpy(scene_pad)], [meta_t]).numpy()[0][:H, :W]
                final_map = pred.copy()
                final_map[~val_mask] = -9999.0
                if filter_water:
                    b3, b11 = s2_full[2], s2_full[11]
                    mndwi = (b3 - b11) / (b3 + b11 + 1e-6)
                    final_map[(b3 > 0) & (b11 > 0) & (mndwi > water_threshold) & val_mask] = 0.0
                if progress_callback:
                    progress_callback(1, 1)
                return final_map, s2_meta

            # Standard sliding-window grid
            r_starts = list(range(0, max(1, H - patch_size + 1), stride))
            if r_starts[-1] + patch_size < H:
                r_starts.append(H - patch_size)
            c_starts = list(range(0, max(1, W - patch_size + 1), stride))
            if c_starts[-1] + patch_size < W:
                c_starts.append(W - patch_size)

            total_windows = len(r_starts) * len(c_starts)
            print(f"[Tiler] Scene: {W}x{H} px | Patch: {patch_size}, Stride: {stride} | Windows: {total_windows}")

            sum_canvas = np.zeros((H, W), dtype=np.float32)
            weight_canvas = np.zeros((H, W), dtype=np.float32)
            blend_weight = create_2d_blend_window(patch_size)
            water_mask = np.zeros((H, W), dtype=bool) if filter_water else None

            batch_patches, batch_metas, batch_positions, batch_masks = [], [], [], []
            processed, inferred, skipped = 0, 0, 0

            def _flush_batch():
                nonlocal inferred
                if not batch_patches:
                    return
                preds = predictor.predict_batch(batch_patches, batch_metas).numpy()
                for idx, (pr, pc) in enumerate(batch_positions):
                    w = blend_weight * batch_masks[idx].astype(np.float32)
                    sum_canvas[pr:pr + patch_size, pc:pc + patch_size] += preds[idx] * w
                    weight_canvas[pr:pr + patch_size, pc:pc + patch_size] += w
                inferred += len(batch_patches)
                batch_patches.clear()
                batch_metas.clear()
                batch_positions.clear()
                batch_masks.clear()
                if progress_callback:
                    progress_callback(processed, total_windows)

            for r in r_starts:
                s2_strip = s2_ds.read(list(range(1, 14)), window=Window(0, r, W, patch_size)).astype(np.float32)
                if scale_s2 != 1.0:
                    s2_strip *= scale_s2
                s2_strip = np.nan_to_num(s2_strip, nan=0.0, posinf=0.0, neginf=0.0)

                if filter_water and water_mask is not None:
                    b3, b11 = s2_strip[2], s2_strip[11]
                    mndwi = (b3 - b11) / (b3 + b11 + 1e-6)
                    water_mask[r:r + patch_size, :] |= (b3 > 0.0) & (b11 > 0.0) & (mndwi > water_threshold)

                if s1_ds is not None:
                    s1_strip = s1_ds.read([1, 2], window=Window(0, r, W, patch_size)).astype(np.float32)
                    if convert_s1_db:
                        s1_strip = 10.0 * np.log10(np.maximum(s1_strip, 1e-6))
                    s1_strip = np.nan_to_num(s1_strip, nan=0.0, posinf=0.0, neginf=0.0)
                else:
                    s1_strip = np.empty((2, patch_size, W), dtype=np.float32)
                    s1_strip[0], s1_strip[1] = -11.81, -20.52

                for c in c_starts:
                    processed += 1
                    p_s2 = s2_strip[:, :, c:c + patch_size]
                    p_s1 = s1_strip[:, :, c:c + patch_size]

                    if nodata_s2 is not None and not np.isnan(nodata_s2):
                        is_s2_nd = np.all(np.abs(p_s2) < 1e-4, axis=0) if abs(nodata_s2) < 1e-4 else np.all(np.isclose(p_s2, nodata_s2, atol=1e-3), axis=0)
                    elif s2_nodata is not None and not np.isnan(s2_nodata):
                        is_s2_nd = np.all(np.isclose(p_s2, s2_nodata, atol=1e-3), axis=0)
                    else:
                        is_s2_nd = np.all(p_s2 <= 0.0, axis=0) | np.all(np.isclose(p_s2, -9999.0, atol=1e-3), axis=0)
                    valid_mask = ~is_s2_nd & np.all(np.isfinite(p_s2), axis=0)

                    if s1_ds is not None:
                        if nodata_s1 is not None and not np.isnan(nodata_s1):
                            is_s1_nd = np.all(np.abs(p_s1) < 1e-4, axis=0) if abs(nodata_s1) < 1e-4 else np.all(np.isclose(p_s1, nodata_s1, atol=1e-3), axis=0)
                        elif s1_nodata is not None and not np.isnan(s1_nodata):
                            is_s1_nd = np.all(np.isclose(p_s1, s1_nodata, atol=1e-3), axis=0)
                        else:
                            is_s1_nd = np.all(np.isclose(p_s1, -9999.0, atol=1e-3), axis=0)
                        valid_mask &= ~is_s1_nd & np.all(np.isfinite(p_s1), axis=0)

                    if not np.any(valid_mask):
                        skipped += 1
                        continue

                    patch_15b = np.nan_to_num(np.concatenate([p_s1, p_s2], axis=0), nan=0.0, posinf=0.0, neginf=0.0)
                    x_geo, y_geo = trans * (c + patch_size // 2, r + patch_size // 2)
                    lons, lats = transform(crs, "EPSG:4326", [x_geo], [y_geo])
                    meta_t = torch.tensor([float(lons[0]), float(lats[0]), time_days, patch_area], dtype=torch.float32)

                    batch_patches.append(torch.from_numpy(patch_15b))
                    batch_metas.append(meta_t)
                    batch_positions.append((r, c))
                    batch_masks.append(valid_mask)

                    if len(batch_patches) == batch_size:
                        _flush_batch()

            _flush_batch()
            if s1_ds is not None:
                s1_ds.close()

            final_map = np.full((H, W), -9999.0, dtype=np.float32)
            computed = weight_canvas > 0.0
            final_map[computed] = np.clip(sum_canvas[computed] / np.maximum(weight_canvas[computed], 1e-6), 0.0, 1.0)

            if filter_water and water_mask is not None:
                final_map[water_mask & computed] = 0.0

            print(f"[Tiler] Done: inferred={inferred}, skipped_nodata={skipped}, valid_px={int(computed.sum()):,}")
            return final_map, s2_meta

    @classmethod
    def save_geotiff(cls, pred_map: np.ndarray, s2_meta: dict, output_path: str) -> None:
        out_meta = s2_meta.copy()
        out_meta.update({
            "driver": "GTiff",
            "count": 1,
            "dtype": "float32",
            "nodata": -9999.0,
            "compress": "lzw",
        })
        with rasterio.open(output_path, "w", **out_meta) as dst:
            dst.write(pred_map.astype(np.float32), 1)
        print(f"[Tiler] Saved GeoTIFF: {output_path}")

    @classmethod
    def save_preview_png(cls, pred_map: np.ndarray, output_path: str) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
        masked_map = np.ma.masked_equal(pred_map, -9999.0)
        cmap = plt.cm.YlOrRd.copy()
        cmap.set_bad(color="#090d16")

        im = ax.imshow(masked_map, vmin=0.0, vmax=1.0, cmap=cmap)
        ax.set_title("Plastic Mulch Fractional Coverage Map (Agri-CopernicusFM)", fontsize=11, fontweight="bold", pad=10)
        ax.axis("off")
        cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.04)
        cbar.set_label("Fractional Coverage (0.0 - 1.0)", fontsize=9)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Tiler] Saved PNG preview: {output_path}")
