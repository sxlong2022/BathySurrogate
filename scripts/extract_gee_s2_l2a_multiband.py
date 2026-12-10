#!/usr/bin/env python3
"""Export Sentinel-2 L2A multi-band composites (median, p10, clear-mosaic) via GEE.

Samples B2, B3, B4, B5, B8A, B11 at native 10 m scale for all 447 canonical
soundings and downloads a 150 m spatial grid for Stage B (E6) turbidity
and optical negative-transfer diagnostics.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Final

import ee
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import data_root, load_config, require_file, resolve_input, resolve_stage_dir  # noqa: E402

BANDS: Final = ("B2", "B3", "B4", "B5", "B8A", "B11")
DEFAULT_PROJECT: Final = os.environ.get("GEE_PROJECT_ID", "YOUR_GEE_PROJECT_ID")
GRID_SCALE_M: Final = 150
POINT_SCALE_M: Final = 10
CRS_UTM: Final = "EPSG:32651"


def build_clean_s2_collection(aoi: ee.Geometry, start_date: str, end_date: str) -> ee.ImageCollection:
    """Load S2_SR_HARMONIZED masked by Cloud Score+ (cs >= 0.65) and SCL."""
    cs_plus = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 50))
        .linkCollection(cs_plus, ["cs"])
    )

    def _mask_and_scale(img: ee.Image) -> ee.Image:
        scl = img.select("SCL")
        clean_scl = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
        # Cloud Score+ 'cs' band encodes clear-sky usability (0 = occluded/cloudy, 1 = clear).
        valid_cs = img.select("cs").gte(0.65).And(clean_scl)
        sr = img.select(list(BANDS)).clip(aoi).multiply(0.0001).float().updateMask(valid_cs)
        positive = sr.select("B2").gt(0.005).And(sr.select("B3").gt(0.005)).And(sr.select("B4").gt(0.005))
        sr = sr.updateMask(positive)
        return sr.addBands(sr.select("B4").multiply(-1.0).rename("neg_b4"))

    return s2.map(_mask_and_scale)


def build_stacked_composite(collection: ee.ImageCollection) -> ee.Image:
    """Stack median, 10th-percentile (p10), clearest-B4 mosaic, and n_obs into one image."""
    band_list = list(BANDS)
    base = collection.select(band_list)
    med = base.median().rename([f"med_{b}" for b in band_list])
    p10 = base.reduce(ee.Reducer.percentile([10])).rename([f"p10_{b}" for b in band_list])
    clear = collection.qualityMosaic("neg_b4").select(band_list).rename([f"clear_{b}" for b in band_list])
    obs_count = base.select("B4").count().float().rename("n_obs")
    return ee.Image.cat([med, p10, clear, obs_count])


def sample_points_from_gee(
    image: ee.Image,
    coords_norm: np.ndarray,
    extent: tuple[float, float, float, float],
    batch_size: int = 450,
) -> dict[str, np.ndarray]:
    """Sample GEE composite at canonical North-up normalized coordinates at 10 m."""
    west, south, east, north = extent
    n_pts = coords_norm.shape[0]
    band_names = list(image.bandNames().getInfo())
    out: dict[str, np.ndarray] = {b: np.full(n_pts, np.nan, dtype=np.float64) for b in band_names}
    for start in range(0, n_pts, batch_size):
        stop = min(start + batch_size, n_pts)
        features = []
        for idx in range(start, stop):
            y_norm, x_norm = float(coords_norm[idx, 0]), float(coords_norm[idx, 1])
            lon = west + x_norm * (east - west)
            lat = north - y_norm * (north - south)
            features.append(ee.Feature(ee.Geometry.Point([lon, lat]), {"pid": int(idx)}))
        fc = ee.FeatureCollection(features)
        sampled = image.sampleRegions(
            collection=fc,
            properties=["pid"],
            scale=POINT_SCALE_M,
            projection=CRS_UTM,
            tileScale=4,
            geometries=False,
        ).getInfo()
        for feat in sampled.get("features", []):
            props = feat["properties"]
            pid = int(props["pid"])
            for band in band_names:
                val = props.get(band)
                if val is not None:
                    out[band][pid] = float(val)
    return out


def download_grid_npy(image: ee.Image, aoi: ee.Geometry, scale_m: int = GRID_SCALE_M) -> dict[str, np.ndarray]:
    """Download a North-up EPSG:4326 composite grid as dict of 2D float64 arrays."""
    url = image.getDownloadURL({"region": aoi, "scale": scale_m, "crs": "EPSG:4326", "format": "NPY"})
    raw = urllib.request.urlopen(url, timeout=120).read()
    structured = np.load(io.BytesIO(raw))
    return {name: np.asarray(structured[name], dtype=np.float64) for name in structured.dtype.names}


def write_points_csv(path: Path, depths: np.ndarray, coords: np.ndarray, data: dict[str, np.ndarray]) -> None:
    """Write point-level extracted multi-band reflectance table."""
    cols = ["point_id", "coord_y", "coord_x", "true_depth"] + sorted(data.keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for idx in range(depths.size):
            row: dict[str, Any] = {
                "point_id": idx,
                "coord_y": f"{coords[idx, 0]:.8f}",
                "coord_x": f"{coords[idx, 1]:.8f}",
                "true_depth": f"{depths[idx]:.4f}",
            }
            for key in sorted(data.keys()):
                val = float(data[key][idx])
                row[key] = "" if not np.isfinite(val) else f"{val:.6f}"
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract Sentinel-2 L2A multi-band composites for Stage B E6.")
    parser.add_argument("--project", default=DEFAULT_PROJECT, help="GEE Cloud project ID")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached outputs exist")
    args = parser.parse_args()

    out_dir = resolve_stage_dir("stage_b", base="intermediate_results", create=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    pts_npz = out_dir / "s2_l2a_multiband_points.npz"
    pts_csv = out_dir / "s2_l2a_multiband_points.csv"
    grid_npz = out_dir / "s2_l2a_multiband_grid.npz"
    meta_json = out_dir / "gee_extraction_metadata.json"

    if not args.force and pts_npz.exists() and grid_npz.exists() and meta_json.exists():
        print(f"[SKIP] Cached GEE extracts already exist in {out_dir}")
        return 0

    if args.project == "YOUR_GEE_PROJECT_ID":
        raise RuntimeError("Pass --project <your-gee-project-id> or set GEE_PROJECT_ID.")

    ee.Initialize(project=args.project)
    config = load_config()
    domain = config["domain"]
    extent = tuple(float(v) for v in domain["extent"])
    aoi = ee.Geometry.Rectangle(list(extent))
    folds = np.load(require_file(resolve_input(config, "spatial_folds")))
    coords = np.asarray(folds["coordinates"], dtype=np.float64)
    depths = np.asarray(folds["depths"], dtype=np.float64)

    windows = {
        "2018_2023": ("2018-01-01", "2024-01-01"),
        "2023": ("2023-01-01", "2024-01-01"),
    }
    point_payload: dict[str, np.ndarray] = {"coordinates": coords, "depths": depths}
    grid_payload: dict[str, np.ndarray] = {}
    scene_counts: dict[str, int] = {}

    for label, (start_d, end_d) in windows.items():
        col = build_clean_s2_collection(aoi, start_d, end_d)
        scene_counts[label] = int(col.size().getInfo())
        stacked = build_stacked_composite(col)
        print(f"[GEE] Window {label}: {scene_counts[label]} cloud-filtered scenes", flush=True)
        sampled = sample_points_from_gee(stacked, coords, extent)
        for key, vals in sampled.items():
            point_payload[f"{label}_{key}"] = vals
            n_nan = int(np.sum(~np.isfinite(vals)))
            if n_nan > 0:
                print(f"[WARN] {label}_{key}: {n_nan} missing points", flush=True)

        if label == "2018_2023":
            grid_dict = download_grid_npy(stacked, aoi, scale_m=GRID_SCALE_M)
            for key, arr in grid_dict.items():
                grid_payload[f"{label}_{key}"] = arr
            ll_grid = download_grid_npy(ee.Image.pixelLonLat().select(["latitude", "longitude"]), aoi, scale_m=GRID_SCALE_M)
            grid_payload["latitude"] = ll_grid["latitude"]
            grid_payload["longitude"] = ll_grid["longitude"]

    np.savez_compressed(pts_npz, **point_payload)
    np.savez_compressed(grid_npz, **grid_payload)
    csv_cols = {k: v for k, v in point_payload.items() if k not in ("coordinates", "depths")}
    write_points_csv(pts_csv, depths, coords, csv_cols)
    meta = {
        "collection": "COPERNICUS/S2_SR_HARMONIZED",
        "cloud_mask": "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED (cs >= 0.65) + SCL not in {3,8,9,10}",
        "bands": list(BANDS),
        "point_scale_m": POINT_SCALE_M,
        "point_projection": CRS_UTM,
        "grid_scale_m": GRID_SCALE_M,
        "extent": list(extent),
        "n_soundings": int(depths.size),
        "scene_counts": scene_counts,
        "grid_shape": list(grid_payload["latitude"].shape),
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[OK] Saved {pts_npz.name}, {pts_csv.name}, {grid_npz.name} ({meta['grid_shape']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
