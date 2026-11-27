# -*- coding: utf-8 -*-
"""
Command-line GeoTIFF inference for Agri-CopernicusFM.

Example:
    python scripts/predict_geotiff.py \
        --s2 path/to/sentinel2_l1c_13band.tif \
        --s1 path/to/sentinel1_vv_vh_db.tif \
        --date-s2 2025-04-25 \
        --weights weights/agri_copernicusfm_mulch.pth \
        --output outputs/mulch_fraction.tif \
        --preview outputs/mulch_preview.png
"""

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from inference import AgriCopernicusFMPredictor, GeoTilerAndStitcher


def main():
    parser = argparse.ArgumentParser(description="Agri-CopernicusFM GeoTIFF Plastic Mulch Inference")
    parser.add_argument("--s2", required=True, help="13-band Sentinel-2 L1C GeoTIFF path (B1..B12)")
    parser.add_argument("--s1", default=None, help="Optional co-registered 2-band Sentinel-1 (VV, VH) GeoTIFF path")
    parser.add_argument("--date-s2", default="2025-04-25", help="Sentinel-2 acquisition date (YYYY-MM-DD)")
    parser.add_argument("--date-s1", default=None, help="Optional Sentinel-1 acquisition date (YYYY-MM-DD)")
    parser.add_argument(
        "--weights",
        default=str(REPO_ROOT / "weights" / "agri_copernicusfm_mulch.pth"),
        help="Path to release weights (.pth) or Lightning checkpoint (.ckpt)",
    )
    parser.add_argument("--output", required=True, help="Output Float32 fractional coverage GeoTIFF path")
    parser.add_argument("--preview", default=None, help="Optional output PNG quick-look preview path")
    parser.add_argument("--stride", type=int, default=168, help="Sliding-window stride (default: 168 = 25%% overlap)")
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Inference device")
    parser.add_argument("--nodata-s2", type=float, default=None, help="Explicit Sentinel-2 NoData value")
    parser.add_argument("--nodata-s1", type=float, default=None, help="Explicit Sentinel-1 NoData value")
    parser.add_argument("--no-water-filter", action="store_true", help="Disable MNDWI water masking")
    parser.add_argument("--water-threshold", type=float, default=0.0, help="MNDWI threshold for water masking")
    args = parser.parse_args()

    t0 = time.time()
    predictor = AgriCopernicusFMPredictor(weights_path=args.weights, device=args.device)

    pred_map, s2_meta = GeoTilerAndStitcher.run_sliding_window_inference(
        s2_path=args.s2,
        predictor=predictor,
        s1_path=args.s1,
        date_s2=args.date_s2,
        date_s1=args.date_s1,
        stride=args.stride,
        batch_size=args.batch_size,
        nodata_s2=args.nodata_s2,
        nodata_s1=args.nodata_s1,
        filter_water=not args.no_water_filter,
        water_threshold=args.water_threshold,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    GeoTilerAndStitcher.save_geotiff(pred_map, s2_meta, str(out_path))

    if args.preview:
        prev_path = Path(args.preview)
        prev_path.parent.mkdir(parents=True, exist_ok=True)
        GeoTilerAndStitcher.save_preview_png(pred_map, str(prev_path))

    print(f"[Done] Completed in {time.time() - t0:.2f}s -> {out_path}")


if __name__ == "__main__":
    main()
