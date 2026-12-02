#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy", "scipy", "scikit-learn", "netCDF4", "PyYAML", "joblib"]
# ///
# ─── How to run ───
# 1. Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run: uv run code/scripts/run_ecss_e2_e3_e5_geostats_uq.py
# 3. Or use the project environment: python code/scripts/run_ecss_e2_e3_e5_geostats_uq.py
# ──────────────────
"""Run ECSS Stage A experiments E2, E3, and E5 without leakage."""
from __future__ import annotations
import csv
import sys
from pathlib import Path
from typing import Callable, Final
import numpy as np
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (bootstrap_mean_ci, calc_metrics, data_root, guarded_optical_features,
                     load_config, require_file, resolve_input, sample_native_gebco_points)
from bathysurrogate.classic_models import ClassicModels
from bathysurrogate.geostatistics import (gam_spline_predict, isotonic_predict, log_depth_predict,
                                          ordinary_kriging_predict, regression_kriging_predict,
                                          universal_kriging_predict, coords_norm_to_utm_km)
from bathysurrogate.spatial_diagnostics import (ConformalResult, block_aware_conformal_uq,
                                               load_native_gebco_grid, naive_random_conformal_uq,
                                               sample_native_gebco_features)
from build_oof_predictions import block_id_of, pixel_index
MODEL_KEYS: Final = [
    "lyzenga", "stumpf", "idw", "rf_old", "gebco_raw", "gebco_nc", "gebco_lin",
    "rf_no_opt_64", "rf_enh_64", "ok", "rk", "uk", "gam", "isotonic", "log_depth",
    "rf_no_opt_native", "res_rf_no_opt_native", "rf_enh_native", "res_rf_opt_native",
]
NEW_MODELS: Final = MODEL_KEYS[9:]
ANCHORS: Final = {
    "lyzenga": "lyzenga", "stumpf": "stumpf", "idw": "idw", "rf_old": "rf_old",
    "gebco_lin": "gebco_lin", "rf_no_opt_64": "rf_no_opt", "rf_enh_64": "rf_enh",
}
CONTRASTS: Final = [
    ("rk", "gebco_lin"), ("rk", "gebco_nc"), ("rk", "ok"), ("rk", "idw"),
    ("rk", "uk"), ("rk", "rf_no_opt_native"), ("rk", "rf_enh_native"),
    ("rf_no_opt_native", "rf_enh_native"), ("res_rf_no_opt_native", "res_rf_opt_native"),
    ("rf_no_opt_64", "rf_enh_64"), ("rf_no_opt_native", "rf_no_opt_64"),
    ("gam", "gebco_lin"), ("gebco_lin", "idw"), ("gebco_nc", "rf_enh_native"),
]
UQ_MODELS: Final = ("gebco_nc", "gebco_lin", "ok", "rk", "rf_no_opt_native")
class ContractError(RuntimeError):
    pass

def write_csv(path: Path, fields: list[str], rows: list[dict[str, float | int | str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = np.maximum.accumulate((ranked.size - np.arange(ranked.size)) * ranked)
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return result

def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    rank = int(np.ceil((scores.size + 1) * (1.0 - alpha)))
    return float("inf") if rank > scores.size else float(np.sort(scores)[rank - 1])

def grad_norm_conformal(truth: np.ndarray, pred: np.ndarray, folds: np.ndarray,
                        blocks: np.ndarray, nested: dict[int, np.ndarray] | None,
                        slopes: np.ndarray, alpha: float,
                        nested_scale_preds: dict[tuple[int, int], np.ndarray] | None = None) -> ConformalResult:
    """Build nested intervals with three-way cross-fitted slope-scale models."""
    lower, upper = np.empty_like(truth), np.empty_like(truth)
    for fold in np.unique(folds):
        held_out = folds == fold
        calibration = (folds != fold) & ~np.isin(blocks, np.unique(blocks[held_out]))
        cal_pred = pred if nested is None else nested[int(fold)]
        outer_train = folds != fold
        outer_scale_fit = LinearRegression().fit(slopes[outer_train, None], np.abs(truth[outer_train] - cal_pred[outer_train]))
        held_scale = np.maximum(outer_scale_fit.intercept_ + outer_scale_fit.coef_[0] * slopes[held_out], 0.5)
        cal_scale = np.empty_like(truth)
        for inner in np.unique(folds[outer_train]):
            inner_cal = folds == inner
            inner_train = outer_train & (folds != inner) & ~np.isin(blocks, np.unique(blocks[inner_cal]))
            scale_pred = cal_pred if nested_scale_preds is None else nested_scale_preds[(int(fold), int(inner))]
            inner_fit = LinearRegression().fit(slopes[inner_train, None], np.abs(truth[inner_train] - scale_pred[inner_train]))
            cal_scale[inner_cal] = np.maximum(inner_fit.intercept_ + inner_fit.coef_[0] * slopes[inner_cal], 0.5)
        scores = np.abs(truth[calibration] - cal_pred[calibration]) / cal_scale[calibration]
        radius = conformal_quantile(scores, alpha) * held_scale
        lower[held_out], upper[held_out] = pred[held_out] - radius, pred[held_out] + radius
    width = upper - lower
    covered = (truth >= lower) & (truth <= upper)
    winkler = width + (2.0 / alpha) * (np.maximum(lower - truth, 0.0) + np.maximum(truth - upper, 0.0))
    return {"lower": lower, "upper": upper, "width": width, "covered": covered,
            "winkler_score": winkler, "mean_coverage": float(np.mean(covered)),
            "mean_width": float(np.mean(width)), "mean_winkler": float(np.mean(winkler))}

def main() -> int:
    """Execute all experiments and write the four required CSV files."""
    config = load_config()
    domain, rf_settings = config["domain"], dict(config["rf"])
    depth_min, depth_max = float(domain["depth_min"]), float(domain["depth_max"])
    width_km, height_km = float(domain["domain_width_km"]), float(domain["domain_height_km"])
    extent = tuple(float(value) for value in domain["extent"])
    folds_file = np.load(require_file(resolve_input(config, "spatial_folds")))
    coords, depths, fold_ids = folds_file["coordinates"], folds_file["depths"], folds_file["fold_ids"]
    n_points = depths.size
    blocks = np.array([block_id_of(coord, int(domain["n_blocks_per_axis"])) for coord in coords])
    sentinel = np.load(resolve_input(config, "sentinel_series"), allow_pickle=True).item()
    gebco_map = np.load(resolve_input(config, "gebco_series"))[-1]
    pixels = np.array([pixel_index(coord, *gebco_map.shape) for coord in coords])
    blue = sentinel["blue"][-1][pixels[:, 0], pixels[:, 1]]
    green = sentinel["green"][-1][pixels[:, 0], pixels[:, 1]]
    gebco_raw = np.clip(ClassicModels.sample_gebco_depth(gebco_map, coords), depth_min, depth_max)
    gebco_nc = np.clip(sample_native_gebco_points(config, coords), depth_min, depth_max)
    gebco_path = resolve_input(config, "gebco_nc")
    tid_path = gebco_path.replace("gebco_2024_", "gebco_2024_tid_")
    grid = load_native_gebco_grid(gebco_path, tid_path, width_km=width_km, height_km=height_km, extent=extent)
    native_samples = sample_native_gebco_features(grid, coords, extent=extent)
    native = np.column_stack([
        native_samples["depth_clipped"], native_samples["depth_nearest"],
        native_samples["slope_m_per_m"], native_samples["laplacian"],
        native_samples["local_std_3x3"], native_samples["mixed_coast_flag"], coords,
    ])
    utm = coords_norm_to_utm_km(coords, width_km=width_km, height_km=height_km)
    classic = ClassicModels()
    with Path(require_file(resolve_input(config, "oof_predictions"))).open(newline="", encoding="utf-8") as handle:
        ssot = list(csv.DictReader(handle))
    if len(ssot) != n_points or [int(row["point_id"]) for row in ssot] != list(range(n_points)):
        raise ContractError("SSOT row count or point_id order does not match spatial_folds.npz")
    ssot_coords = np.array([[float(row["coord_y"]), float(row["coord_x"])] for row in ssot])
    ssot_depths = np.array([float(row["true_depth"]) for row in ssot])
    if not np.allclose(ssot_coords, coords, rtol=0.0, atol=5e-7) or not np.allclose(ssot_depths, depths, rtol=0.0, atol=5e-4):
        raise ContractError("SSOT coordinates or depths do not match spatial_folds.npz")
    if not np.array_equal(np.array([int(row["fold_id"]) for row in ssot]), fold_ids):
        raise ContractError("SSOT fold assignment does not match spatial_folds.npz")
    if not np.array_equal(np.array([int(row["block_id"]) for row in ssot]), blocks):
        raise ContractError("SSOT block assignment does not match the canonical 4x4 grid")
    predictions = {name: np.full(n_points, np.nan) for name in MODEL_KEYS}
    predictions["gebco_raw"], predictions["gebco_nc"] = gebco_raw, gebco_nc
    for name, source in ANCHORS.items():
        predictions[name] = np.array([float(row[source]) for row in ssot])
    if not np.allclose(predictions["gebco_raw"], [float(row["gebco_raw"]) for row in ssot], atol=1e-3):
        raise ContractError("Recomputed 64x64 GEBCO prior differs from SSOT")
    if not np.allclose(predictions["gebco_nc"], [float(row["gebco_nc"]) for row in ssot], atol=1e-3):
        raise ContractError("Recomputed native GEBCO prior differs from SSOT")
    def native_design(query: np.ndarray, train: np.ndarray, self_query: bool) -> np.ndarray:
        nearest = classic._nearest_features(coords[query], coords[train], depths[train], exclude_self=self_query)
        design = np.column_stack((native[query], nearest))
        median = np.nanmedian(native[train], axis=0)
        median = np.concatenate((np.where(np.isfinite(median), median, 0.0), [0.0, 0.0]))
        return np.where(np.isfinite(design), design, median)
    def optical_design(train: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b, g = blue[train], green[train]
        valid = np.isfinite(b) & np.isfinite(g) & (b > 0) & (g > 0)
        ratio = np.log(b[valid] / g[valid])
        stats = {
            "blue_mean": float(np.mean(b[valid])), "blue_std": float(np.std(b[valid])) or 1.0,
            "green_mean": float(np.mean(g[valid])), "green_std": float(np.std(g[valid])) or 1.0,
            "band_ratio_mean": float(np.mean(ratio)), "band_ratio_std": float(np.std(ratio)) or 1.0,
        }
        opt_train, valid_train = guarded_optical_features(b, g, dict(stats))
        opt_query, valid_query = guarded_optical_features(blue[query], green[query], dict(stats))
        if not np.all(valid_train) or not np.all(valid_query):
            raise ContractError("Optical feature construction lost valid training or query rows")
        return opt_train, opt_query
    def fit_predict(name: str, train: np.ndarray, query: np.ndarray) -> np.ndarray:
        self_query = np.array_equal(train, query)
        def rf_native(target: np.ndarray) -> np.ndarray:
            x_train = native_design(train, train, True)
            x_query = native_design(query, train, self_query)
            return RandomForestRegressor(**rf_settings).fit(x_train, target[train]).predict(x_query)
        def rf_enhanced(target: np.ndarray) -> np.ndarray:
            opt_train, opt_query = optical_design(train, query)
            x_train = np.column_stack((opt_train, native_design(train, train, True)))
            x_query = np.column_stack((opt_query, native_design(query, train, self_query)))
            return RandomForestRegressor(**rf_settings).fit(x_train, target[train]).predict(x_query)
        predictors: dict[str, Callable[[], np.ndarray]] = {
            "gebco_nc": lambda: gebco_nc[query],
            "gebco_lin": lambda: LinearRegression().fit(gebco_nc[train, None], depths[train]).predict(gebco_nc[query, None]),
            "ok": lambda: ordinary_kriging_predict(utm[train], depths[train], utm[query])[0],
            "rk": lambda: regression_kriging_predict(utm[train], gebco_nc[train, None], depths[train], utm[query], gebco_nc[query, None])[0],
            "uk": lambda: universal_kriging_predict(utm[train], gebco_nc[train], depths[train], utm[query], gebco_nc[query])[0],
            "gam": lambda: gam_spline_predict(utm[train], gebco_nc[train], depths[train], utm[query], gebco_nc[query]),
            "isotonic": lambda: isotonic_predict(gebco_nc[train], depths[train], gebco_nc[query]),
            "log_depth": lambda: log_depth_predict(gebco_nc[train], depths[train], gebco_nc[query]),
            "rf_no_opt_native": lambda: rf_native(depths),
            "res_rf_no_opt_native": lambda: gebco_nc[query] + rf_native(depths - gebco_nc),
            "rf_enh_native": lambda: rf_enhanced(depths),
            "res_rf_opt_native": lambda: gebco_nc[query] + rf_enhanced(depths - gebco_nc),
        }
        raw_pred = predictors[name]()
        if not np.all(np.isfinite(raw_pred)):
            raise ContractError(f"Model {name} produced non-finite predictions before clipping")
        return np.clip(raw_pred, depth_min, depth_max)
    for fold in range(5):
        train, query = np.where(fold_ids != fold)[0], np.where(fold_ids == fold)[0]
        for name in NEW_MODELS:
            predictions[name][query] = fit_predict(name, train, query)
        print(f"[OK] Outer fold {fold}: {query.size} soundings", flush=True)
    for name in MODEL_KEYS:
        predictions[name] = np.clip(predictions[name], depth_min, depth_max)
        if not np.all(np.isfinite(predictions[name])):
            raise ContractError(f"Model {name} produced non-finite OOF predictions")
    output = data_root() / "results" / "ecss_stage_a"; output.mkdir(parents=True, exist_ok=True)
    oof_rows, metric_rows = [], []; depth_range = float(np.ptp(depths))
    for index in range(n_points):
        row: dict[str, float | int | str] = {
            "point_id": index, "coord_y": float(coords[index, 0]), "coord_x": float(coords[index, 1]),
            "fold_id": int(fold_ids[index]), "block_id": int(blocks[index]), "true_depth": float(depths[index]),
        }
        row.update({name: float(predictions[name][index]) for name in MODEL_KEYS})
        oof_rows.append(row)
    for name in MODEL_KEYS:
        stats = calc_metrics(depths, predictions[name])
        metric_rows.append({"model": name, "n": n_points, "R2": stats["r2"], "corr": stats["corr"],
                            "RMSE": stats["rmse"], "MAE": stats["mae"], "nRMSE": stats["rmse"] / depth_range,
                            "bias": float(np.mean(predictions[name] - depths))})
    write_csv(output / "e2_e3_oof_predictions.csv", ["point_id", "coord_y", "coord_x", "fold_id", "block_id", "true_depth", *MODEL_KEYS], oof_rows)
    write_csv(output / "e2_e3_metrics_summary.csv", ["model", "n", "R2", "corr", "RMSE", "MAE", "nRMSE", "bias"], metric_rows)
    absolute_errors = np.abs(np.column_stack([predictions[name] for name in MODEL_KEYS]) - depths[:, None])
    model_index = {name: index for index, name in enumerate(MODEL_KEYS)}
    wilcoxon_rows = []
    for model_a, model_b in CONTRASTS:
        differences = np.array([np.mean(absolute_errors[blocks == block, model_index[model_b]])
                                - np.mean(absolute_errors[blocks == block, model_index[model_a]])
                                for block in np.unique(blocks)])
        statistic, p_value = (0.0, 1.0) if np.all(differences == 0) else wilcoxon(differences, alternative="two-sided")
        low, high = bootstrap_mean_ci(differences, n_resamples=int(config["analysis"]["bootstrap_resamples"]),
                                      seed=int(config["analysis"]["bootstrap_seed"]))
        wilcoxon_rows.append({"contrast": f"{model_a} vs {model_b}", "n_blocks": int(differences.size),
                              "mean_dmae": float(np.mean(differences)), "wilcoxon_w": float(statistic),
                              "p_value": float(p_value), "ci_low": low, "ci_high": high})
    adjusted = holm_adjust(np.array([row["p_value"] for row in wilcoxon_rows], dtype=float))
    for row, p_holm in zip(wilcoxon_rows, adjusted):
        row["p_holm"] = float(p_holm)
    write_csv(output / "e2_wilcoxon_holm.csv", ["contrast", "n_blocks", "mean_dmae", "wilcoxon_w", "p_value", "p_holm", "ci_low", "ci_high"], wilcoxon_rows)
    nested_cache: dict[str, dict[int, np.ndarray] | None] = {}
    scale_pred_cache: dict[str, dict[tuple[int, int], np.ndarray] | None] = {}
    alpha, seed = 0.10, int(config["analysis"]["bootstrap_seed"]); uq_rows = []
    slopes = native_samples["slope_m_per_m"]
    for model in UQ_MODELS:
        if model not in nested_cache:
            nested = None
            scale_preds = None
            if model != "gebco_nc":
                nested = {}
                scale_preds = {}
                triple_cache: dict[tuple[int, int, int], np.ndarray] = {}
                for fold in range(5):
                    cal_pred = predictions[model].copy()
                    for inner in range(5):
                        if inner != fold:
                            train = np.where((fold_ids != fold) & (fold_ids != inner))[0]
                            query = np.where(fold_ids == inner)[0]
                            cal_pred[query] = fit_predict(model, train, query)
                            tri_pred = predictions[model].copy()
                            for sub in range(5):
                                if sub != fold and sub != inner:
                                    key = tuple(sorted((fold, inner, sub)))
                                    if key not in triple_cache:
                                        t3 = np.where((fold_ids != key[0]) & (fold_ids != key[1]) & (fold_ids != key[2]))[0]
                                        q3 = np.where(np.isin(fold_ids, key))[0]
                                        triple_cache[key] = fit_predict(model, t3, q3)
                                    q_sub = np.where(fold_ids == sub)[0]
                                    q_mask = np.isin(np.where(np.isin(fold_ids, key))[0], q_sub)
                                    tri_pred[q_sub] = triple_cache[key][q_mask]
                            scale_preds[(fold, inner)] = tri_pred
                    nested[fold] = cal_pred
            nested_cache[model] = nested
            scale_pred_cache[model] = scale_preds
        nested, scale_preds = nested_cache[model], scale_pred_cache[model]
        results = {
            "naive_random_conformal": naive_random_conformal_uq(depths, predictions[model], alpha=alpha, seed=seed),
            "nested_block_conformal": block_aware_conformal_uq(depths, predictions[model], fold_ids, blocks, alpha=alpha, nested_oof_calib_preds=nested),
            "nested_grad_norm_conformal": grad_norm_conformal(depths, predictions[model], fold_ids, blocks, nested, slopes, alpha, scale_preds),
        }
        for method, result in results.items():
            uq_rows.append({"model": model, "method": method, "mean_coverage": result["mean_coverage"],
                            "mean_width": result["mean_width"], "mean_winkler": result["mean_winkler"]})
        print(f"[OK] Conformal UQ: {model}", flush=True)
    write_csv(output / "e5_conformal_uq_summary.csv", ["model", "method", "mean_coverage", "mean_width", "mean_winkler"], uq_rows)
    print(f"\n[OK] n={n_points}; blocks={np.unique(blocks).size}; models={len(MODEL_KEYS)}; alpha={alpha:.2f}")
    for name in ("e2_e3_metrics_summary.csv", "e2_wilcoxon_holm.csv", "e5_conformal_uq_summary.csv"):
        artifact = output / name
        print(f"\n## {artifact.name}\n{artifact.read_text(encoding='utf-8')}")
    print(f"[OK] Artefacts: {output}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
