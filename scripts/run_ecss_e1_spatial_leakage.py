#!/usr/bin/env python3
"""ECSS Stage A E1: spatial leakage, BLOO, variograms, and AOA.

Validation fits use training rows only. Native laplacian NaNs use training-fold
median imputation. Random-CV std uses ddof=1 over 20 repeats. Delta columns
are protocol-minus-random. BLOO uses 200 trees for every RF family. The 2x2 grid has four nonempty folds.

# ─── How to run ───
# $env:BATHYSURROGATE_DATA_ROOT=(Resolve-Path .).Path
# python code/scripts/run_ecss_e1_spatial_leakage.py
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
import csv, sys, time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final, Literal, NamedTuple, TypedDict

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import calc_metrics, guarded_optical_features, load_config, repo_path, require_file, resolve_input
from bathysurrogate.classic_models import ClassicModels
from bathysurrogate.geostatistics import coords_norm_to_utm_km, effective_sample_size, fit_variogram_wls, regression_kriging_predict
from bathysurrogate.spatial_diagnostics import compute_aoa_dissimilarity, load_native_gebco_grid, sample_native_gebco_features
from build_oof_predictions import pixel_index
from compute_block_sensitivity import assign_blocks, assign_folds, idw_predict; from plot_figure7 import load_land_mask
N_ESTIMATORS: Final = 200; MAX_WORKERS: Final = min(24, os.cpu_count() or 1)
BUFFERS_KM: Final = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0); BLOCKS: Final = (2, 3, 4, 6, 8)
TERRAIN_KEYS: Final = ("depth_clipped", "depth_nearest", "slope_m_per_m", "laplacian", "local_std_3x3", "mixed_coast_flag")
ModelKey = Literal["rf_old", "idw", "gebco_lin", "rf_no_opt_native", "rf_enh_native", "rk"]
MODEL_KEYS: Final = ("rf_old", "idw", "gebco_lin", "rf_no_opt_native", "rf_enh_native", "rk"); AOA_MODELS: Final = ("rf_no_opt_native", "rf_enh_native")

class E1DataError(ValueError):
    """Invalid canonical input for E1."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)

class E1Data(NamedTuple):
    coords: np.ndarray; depths: np.ndarray; fold_ids: np.ndarray
    utm_km: np.ndarray; distances_km: np.ndarray; blue: np.ndarray
    green: np.ndarray; terrain: np.ndarray; width_km: float; height_km: float

class Split(NamedTuple):
    train: np.ndarray; query: np.ndarray

class E1Prediction(TypedDict):
    rf_old: np.ndarray; idw: np.ndarray; gebco_lin: np.ndarray
    rf_no_opt_native: np.ndarray; rf_enh_native: np.ndarray; rk: np.ndarray

class FitResult(TypedDict):
    predictions: E1Prediction; importances: dict[str, np.ndarray]
    native_train: np.ndarray; native_query: np.ndarray
    optical_train: np.ndarray; optical_query: np.ndarray

def load_data() -> E1Data:
    """Load canonical soundings, latest optics, and native terrain features."""
    config = load_config(); domain = config["domain"]
    width, height = float(domain["domain_width_km"]), float(domain["domain_height_km"])
    folds = np.load(require_file(resolve_input(config, "spatial_folds")))
    coords, depths = np.asarray(folds["coordinates"], float), np.asarray(folds["depths"], float)
    if coords.shape != (447, 2) or depths.shape != (447,):
        raise E1DataError("Canonical spatial_folds.npz must contain 447 deduplicated rows")
    sentinel = np.load(require_file(resolve_input(config, "sentinel_series")), allow_pickle=True).item()
    blue_map, green_map = np.asarray(sentinel["blue"][-1], float), np.asarray(sentinel["green"][-1], float)
    pixels = np.array([pixel_index(coord, *blue_map.shape) for coord in coords])
    blue, green = blue_map[pixels[:, 0], pixels[:, 1]], green_map[pixels[:, 0], pixels[:, 1]]
    if not (np.all(np.isfinite(blue)) and np.all(np.isfinite(green)) and np.all(blue > 0) and np.all(green > 0)):
        raise E1DataError("Canonical soundings lack valid latest Blue/Green optical samples")
    grid = load_native_gebco_grid(resolve_input(config, "gebco_nc"), width_km=width, height_km=height, extent=tuple(domain["extent"]))
    native = sample_native_gebco_features(grid, coords, extent=tuple(domain["extent"]))
    terrain = np.column_stack([native[key] for key in TERRAIN_KEYS]); utm = coords_norm_to_utm_km(coords, width_km=width, height_km=height)
    return E1Data(coords, depths, np.asarray(folds["fold_ids"], int), utm, cdist(utm, utm), blue, green, terrain, width, height)

def buffered_train_mask(distance_row: np.ndarray, buffer_km: float) -> np.ndarray:
    """Keep training rows strictly outside the buffer, including self at zero."""
    return np.asarray(distance_row, float) > float(buffer_km)

def nearest_features(distances: np.ndarray, train_depths: np.ndarray, exclude_self: bool = False) -> np.ndarray:
    """Return metric nearest-neighbor distance and training depth."""
    values = np.asarray(distances, float).copy()
    if exclude_self: np.fill_diagonal(values, np.inf)
    nearest = np.argmin(values, axis=1)
    return np.column_stack((values[np.arange(nearest.size), nearest], train_depths[nearest]))

def native_raw(data: E1Data, split: Split) -> tuple[np.ndarray, np.ndarray]:
    """Build 10 native terrain, coordinate, and nearest-sounding features."""
    train_nn = nearest_features(data.distances_km[np.ix_(split.train, split.train)], data.depths[split.train], True)
    query_nn = nearest_features(data.distances_km[np.ix_(split.query, split.train)], data.depths[split.train])
    return (np.column_stack((data.terrain[split.train], data.coords[split.train], train_nn)), np.column_stack((data.terrain[split.query], data.coords[split.query], query_nn)))

def fit_predict(data: E1Data, split: Split) -> FitResult:
    """Fit all six model families inside one training split."""
    train_y = data.depths[split.train]; ratio = np.log(data.blue[split.train] / data.green[split.train])
    stats = dict(blue_mean=float(data.blue[split.train].mean()), blue_std=max(float(data.blue[split.train].std()), 1e-12),
                 green_mean=float(data.green[split.train].mean()), green_std=max(float(data.green[split.train].std()), 1e-12),
                 band_ratio_mean=float(ratio.mean()), band_ratio_std=max(float(ratio.std()), 1e-12))
    optical_train, _ = guarded_optical_features(data.blue[split.train], data.green[split.train], stats)
    optical_query, _ = guarded_optical_features(data.blue[split.query], data.green[split.query], stats)
    raw_train, raw_query = native_raw(data, split); imputer = SimpleImputer(strategy="median").fit(raw_train)
    native_train, native_query = imputer.transform(raw_train), imputer.transform(raw_query)
    params = dict(n_estimators=N_ESTIMATORS, max_depth=25, max_features="sqrt", random_state=42, n_jobs=1)
    rf_old = RandomForestRegressor(**params).fit(optical_train, train_y)
    classic = ClassicModels(config_path=str(Path(__file__).resolve().parents[1] / "configs" / "classic_models.yaml"))
    classic.rf_params["stats"], classic.rf_params["enhanced"], classic.rf_model = stats, False, rf_old
    old_prediction = classic.predict_rf_points(data.blue[split.query], data.green[split.query])
    idw = idw_predict(data.coords[split.query], data.coords[split.train], train_y, width_km=data.width_km, height_km=data.height_km)
    linear = LinearRegression().fit(data.terrain[split.train, :1], train_y); linear_prediction = linear.predict(data.terrain[split.query, :1])
    rf_no = RandomForestRegressor(**params).fit(native_train, train_y)
    rf_enh = RandomForestRegressor(**params).fit(np.column_stack((optical_train, native_train)), train_y)
    no_prediction = rf_no.predict(native_query); enh_prediction = rf_enh.predict(np.column_stack((optical_query, native_query)))
    drift = LinearRegression().fit(data.terrain[split.train, :1], train_y)
    vario = fit_variogram_wls(data.utm_km[split.train], train_y - drift.predict(data.terrain[split.train, :1]))
    rk, _ = regression_kriging_predict(data.utm_km[split.train], data.terrain[split.train, :1], train_y, data.utm_km[split.query], data.terrain[split.query, :1], vario=vario)
    predictions: E1Prediction = {
        "rf_old": np.clip(old_prediction, 0.1, 75.0), "idw": np.clip(idw, 0.1, 75.0), "gebco_lin": np.clip(linear_prediction, 0.1, 75.0),
        "rf_no_opt_native": np.clip(no_prediction, 0.1, 75.0), "rf_enh_native": np.clip(enh_prediction, 0.1, 75.0), "rk": np.clip(rk, 0.1, 75.0),
    }
    return {"predictions": predictions, "importances": {"rf_no_opt_native": rf_no.feature_importances_, "rf_enh_native": rf_enh.feature_importances_}, "native_train": native_train, "native_query": native_query, "optical_train": optical_train, "optical_query": optical_query}

def cv_metrics(data: E1Data, fold_ids: np.ndarray) -> list[tuple[ModelKey, dict[str, float]]]:
    """Pool one out-of-fold prediction per model and compute metrics."""
    splits = [Split(np.flatnonzero(fold_ids != fold), np.flatnonzero(fold_ids == fold)) for fold in range(5) if np.any(fold_ids == fold)]
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        results = list(pool.map(lambda split: fit_predict(data, split), splits))
    pooled: dict[str, np.ndarray] = {key: np.full(data.depths.size, np.nan) for key in MODEL_KEYS}
    for split, result in zip(splits, results):
        for key in MODEL_KEYS:
            pooled[key][split.query] = result["predictions"][key]
    return [(key, calc_metrics(data.depths, pooled[key])) for key in MODEL_KEYS]

def part_a_rows(data: E1Data) -> list[dict[str, str | int | float]]:
    """Run 20 random repeats and five spatial block geometries."""
    records: dict[str, list[dict[str, float]]] = {key: [] for key in MODEL_KEYS}
    for seed in range(20):
        fold_ids = np.empty(data.depths.size, dtype=int)
        for fold, (_, test) in enumerate(KFold(n_splits=5, shuffle=True, random_state=seed).split(data.coords)):
            fold_ids[test] = fold
        for key, values in cv_metrics(data, fold_ids):
            records[key].append(values)
    rows: list[dict[str, str | int | float]] = []
    for key in MODEL_KEYS:
        row: dict[str, str | int | float] = dict(protocol="random_5fold", n_blocks=0, n_repeats=20, model=key, n_estimators=N_ESTIMATORS, n_folds=5)
        for metric in ("r2", "rmse", "mae"):
            samples = np.array([item[metric] for item in records[key]])
            row[f"{metric}_mean"], row[f"{metric}_std"] = float(samples.mean()), float(samples.std(ddof=1))
        row["delta_r2_vs_random"], row["delta_mae_vs_random"] = 0.0, 0.0
        rows.append(row)
    for blocks in BLOCKS:
        fold_ids = data.fold_ids if blocks == 4 else assign_folds(assign_blocks(data.coords, blocks), 5)
        for key, values in cv_metrics(data, fold_ids):
            rows.append(dict(protocol=f"{blocks}x{blocks}", n_blocks=blocks ** 2, n_repeats=1, model=key, n_estimators=N_ESTIMATORS, n_folds=len(np.unique(fold_ids)),
                r2_mean=values["r2"], r2_std=0.0, rmse_mean=values["rmse"], rmse_std=0.0, mae_mean=values["mae"], mae_std=0.0, delta_r2_vs_random=0.0, delta_mae_vs_random=0.0))
    random_rows = {str(row["model"]): row for row in rows if row["protocol"] == "random_5fold"}
    for row in rows:
        baseline = random_rows[str(row["model"])]
        row["delta_r2_vs_random"] = float(row["r2_mean"]) - float(baseline["r2_mean"])
        row["delta_mae_vs_random"] = float(row["mae_mean"]) - float(baseline["mae_mean"])
    return rows

def _mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else float("nan")

def part_b_rows(data: E1Data) -> list[dict[str, str | int | float]]:
    """Run exact buffered leave-one-out at seven metric radii."""
    rows: list[dict[str, str | int | float]] = []
    for buffer_km in BUFFERS_KM:
        started = time.perf_counter()
        def one(index: int) -> tuple[int, FitResult] | None:
            train = np.flatnonzero(buffered_train_mask(data.distances_km[index], buffer_km)); return None if train.size < 10 else (int(train.size), fit_predict(data, Split(train, np.array([index]))))
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            results = list(pool.map(one, range(data.depths.size)))
        evaluated = [(index, result) for index, result in enumerate(results) if result is not None]
        indices = np.array([index for index, _ in evaluated], dtype=int); counts = np.array([result[0] for _, result in evaluated], dtype=float)
        for key in MODEL_KEYS:
            prediction = np.concatenate([result[1]["predictions"][key] for _, result in evaluated]) if evaluated else np.array([])
            values = calc_metrics(data.depths[indices], prediction)
            rows.append(dict(buffer_km=buffer_km, model=key, n_eval=indices.size, mean_train_n=_mean(counts), r2=values["r2"], rmse=values["rmse"], mae=values["mae"], n_estimators=N_ESTIMATORS))
        print(f"[BLOO] h={buffer_km:.1f} km n_eval={indices.size} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    return rows

def part_c_rows(data: E1Data) -> list[dict[str, str | int | float]]:
    """Fit raw-depth and linear-GEBCO-residual variograms by training subset."""
    subsets = [("full", np.arange(data.depths.size))] + [(f"fold_{fold}", np.flatnonzero(data.fold_ids != fold)) for fold in range(5)]
    rows: list[dict[str, str | int | float]] = []
    for label, indices in subsets:
        y, g = data.depths[indices], data.terrain[indices, :1]; drift = LinearRegression().fit(g, y)
        for target, values in (("chart_depth", y), ("gebco_residual", y - drift.predict(g))):
            vario = fit_variogram_wls(data.utm_km[indices], values)
            rows.append(dict(subset=label, n=indices.size, target=target, model_type=vario.model_type, range_km=vario.range_km,
                nugget=vario.nugget, partial_sill=vario.partial_sill, nugget_ratio=vario.nugget_ratio, wls_sse=vario.wls_sse, n_eff=effective_sample_size(data.utm_km[indices], vario)))
    return rows

def part_d_rows(data: E1Data) -> list[dict[str, str | int | float]]:
    """Compute fold-specific and pooled AOA membership and errors."""
    rows: list[dict[str, str | int | float]] = []
    pooled: dict[str, list[tuple[bool, float]]] = {key: [] for key in AOA_MODELS}; thresholds: dict[str, list[float]] = {key: [] for key in AOA_MODELS}
    for fold in range(5):
        split = Split(np.flatnonzero(data.fold_ids != fold), np.flatnonzero(data.fold_ids == fold)); result = fit_predict(data, split)
        designs = (("rf_no_opt_native", result["native_train"], result["native_query"], result["importances"]["rf_no_opt_native"]),
                   ("rf_enh_native", np.column_stack((result["optical_train"], result["native_train"])), np.column_stack((result["optical_query"], result["native_query"])), result["importances"]["rf_enh_native"]))
        for model, train_x, query_x, importance in designs:
            aoa = compute_aoa_dissimilarity(train_x, query_x, importance / importance.sum())
            error, inside = np.abs(data.depths[split.query] - result["predictions"][model]), aoa["in_aoa"]
            rows.append(dict(fold=f"fold_{fold}", model=model, n_train=split.train.size, n_eval=split.query.size, n_in_aoa=int(inside.sum()),
                pct_in_aoa=float(100.0 * inside.mean()), mae_in_aoa=_mean(error[inside]), mae_out_aoa=_mean(error[~inside]),
                di_threshold=aoa["di_threshold"], di_threshold_mean=aoa["di_threshold"], n_estimators=N_ESTIMATORS))
            pooled[model].extend((bool(flag), float(value)) for flag, value in zip(inside, error)); thresholds[model].append(aoa["di_threshold"])
    for model in AOA_MODELS:
        flags = np.array([item[0] for item in pooled[model]], dtype=bool); errors = np.array([item[1] for item in pooled[model]], dtype=float)
        mean_train = float(np.mean([item["n_train"] for item in rows if item["model"] == model]))
        rows.append(dict(fold="pooled", model=model, n_train=round(mean_train, 1), n_eval=flags.size, n_in_aoa=int(flags.sum()), pct_in_aoa=float(100.0 * flags.mean()),
            mae_in_aoa=_mean(errors[flags]), mae_out_aoa=_mean(errors[~flags]), di_threshold=float("nan"), di_threshold_mean=_mean(np.array(thresholds[model])), n_estimators=N_ESTIMATORS))
    return rows

def full_grid_aoa(data: E1Data, output_path: Path) -> None:
    """Fit full-data RF weights and map AOA over valid 64x64 optical pixels."""
    config = load_config(); domain = config["domain"]; sentinel = np.load(require_file(resolve_input(config, "sentinel_series")), allow_pickle=True).item()
    blue_map, green_map = np.asarray(sentinel["blue"][-1]), np.asarray(sentinel["green"][-1]); height, width = blue_map.shape
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, height), np.linspace(0.0, 1.0, width), indexing="ij"); coords = np.column_stack((yy.ravel(), xx.ravel()))
    water = load_land_mask(config, blue_map.shape)
    water = np.ones(blue_map.size, dtype=bool) if water is None else water.ravel()
    water &= np.isfinite(blue_map.ravel()) & np.isfinite(green_map.ravel()) & (blue_map.ravel() > 0) & (green_map.ravel() > 0)
    grid = load_native_gebco_grid(resolve_input(config, "gebco_nc"), width_km=data.width_km, height_km=data.height_km, extent=tuple(domain["extent"]))
    native = sample_native_gebco_features(grid, coords, extent=tuple(domain["extent"])); terrain = np.column_stack([native[key] for key in TERRAIN_KEYS])
    utm = coords_norm_to_utm_km(coords, width_km=data.width_km, height_km=data.height_km)
    raw_grid = np.column_stack((terrain, coords, nearest_features(cdist(utm, data.utm_km), data.depths)))
    all_rows = np.arange(data.depths.size); raw_train, _ = native_raw(data, Split(all_rows, all_rows))
    imputer = SimpleImputer(strategy="median").fit(raw_train); train_x, grid_x = imputer.transform(raw_train), imputer.transform(raw_grid)
    ratio = np.log(data.blue / data.green)
    stats = dict(blue_mean=float(data.blue.mean()), blue_std=max(float(data.blue.std()), 1e-12), green_mean=float(data.green.mean()),
                 green_std=max(float(data.green.std()), 1e-12), band_ratio_mean=float(ratio.mean()), band_ratio_std=max(float(ratio.std()), 1e-12))
    optical_train, _ = guarded_optical_features(data.blue, data.green, stats); optical_grid, _ = guarded_optical_features(blue_map.ravel(), green_map.ravel(), stats)
    params = dict(n_estimators=N_ESTIMATORS, max_depth=25, max_features="sqrt", random_state=42, n_jobs=1)
    rf_no = RandomForestRegressor(**params).fit(train_x, data.depths); rf_enh = RandomForestRegressor(**params).fit(np.column_stack((optical_train, train_x)), data.depths)
    arrays: dict[str, np.ndarray] = {}
    for model, train, query, importance in (("rf_no_opt_native", train_x, grid_x, rf_no.feature_importances_),
        ("rf_enh_native", np.column_stack((optical_train, train_x)), np.column_stack((optical_grid, grid_x)), rf_enh.feature_importances_)):
        aoa = compute_aoa_dissimilarity(train, query[water], importance / importance.sum())
        di, inside = np.full(height * width, np.nan), np.zeros(height * width, dtype=bool); di[water], inside[water] = aoa["di_query"], aoa["in_aoa"]
        prefix = "" if model == "rf_enh_native" else f"{model}_"
        arrays[f"{prefix}di_grid"], arrays[f"{prefix}in_aoa_grid"] = di.reshape(height, width), inside.reshape(height, width); arrays[f"{prefix}di_threshold"] = np.asarray(aoa["di_threshold"])
        print(f"[AOA grid] {model}: {100.0 * inside[water].mean():.3f}% of water pixels in AOA", flush=True)
    np.savez_compressed(output_path, **arrays)
def write_csv(path: Path, rows: Sequence[Mapping[str, str | int | float]]) -> None:
    """Write one analysis table with stable column order."""
    if not rows: raise E1DataError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def print_rows(title: str, rows: Sequence[Mapping[str, str | int | float]]) -> None:
    """Print every quantitative result row."""
    print(title, *(" | ".join(f"{key}={value}" for key, value in row.items()) for row in rows), sep="\n")

def main() -> int:
    """Execute ECSS Stage A experiment E1."""
    started, data = time.perf_counter(), load_data(); output = Path(repo_path("results/ecss_stage_a"))
    output.mkdir(parents=True, exist_ok=True); print(f"[E1] n={data.depths.size} trees={N_ESTIMATORS} workers={MAX_WORKERS}", flush=True)
    part_a = part_a_rows(data); write_csv(output / "e1_cv_regime_comparison.csv", part_a); print_rows("PART A", part_a)
    part_b = part_b_rows(data); write_csv(output / "e1_bloo_decay.csv", part_b); print_rows("PART B", part_b)
    part_c = part_c_rows(data); write_csv(output / "e1_variogram_neff.csv", part_c); print_rows("PART C", part_c)
    part_d = part_d_rows(data); write_csv(output / "e1_aoa_domain_summary.csv", part_d); print_rows("PART D", part_d)
    full_grid_aoa(data, output / "e1_aoa_grid.npz")
    print(f"[OK] E1 complete in {time.perf_counter()-started:.1f}s; outputs={output}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
