#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy", "scipy", "statsmodels", "netCDF4", "PyYAML"]
# ///
# ─── How to run ───
# 1. Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run from code/: uv run scripts/run_e0_e4_provenance_physics.py
# 3. Or set BATHYSURROGATE_DATA_ROOT and run with the project Python.
# ──────────────────
"""Run CAGEO Stage A provenance and GEBCO physics audits (E0 and E4)."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
from typing import Final, NamedTuple
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from scipy.stats import linregress, pearsonr, spearmanr
import statsmodels.api as sm
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from _common import calc_metrics, load_config, repo_path, require_file, resolve_input, resolve_stage_dir
from bathysurrogate.spatial_diagnostics import (METERS_PER_DEGREE, FeatureSamples, NativeGebcoGrid,
                                               load_native_gebco_grid, sample_native_gebco_features)
CHART_NAMES: Final = ("44001_depth_sample.xyz", "51001_depth_sample.xyz",
                      "51001_depth_line.xyz", "52171_depth_sample.xyz")
TIDS: Final = (0, 17, 40, 44, 70)
DISTANCE_TIDS: Final = (17, 70, 44, 40)
DIST_STATS: Final = ("min", "median", "mean", "p90")
THEORY_M: Final = 450.0 / (12.0 ** 0.5)

class ContractError(RuntimeError):
    """Raised when a Stage A source violates its canonical data contract."""

class StageData(NamedTuple):
    extent: tuple[float, float, float, float]
    coords: NDArray[np.float64]
    depths: NDArray[np.float64]
    grid: NativeGebcoGrid
    samples: FeatureSamples
    oof_residual: NDArray[np.float64]
    output: Path

def write_csv(path: Path, fields: list[str], rows: list[dict[str, float | int | str]]) -> None:
    """Write one deterministic CSV artefact."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def tid_counts(values: np.ndarray | None) -> dict[str, int]:
    """Return TID counts with JSON-safe string keys."""
    return {} if values is None else {str(int(key)): int(value) for key, value in zip(*np.unique(values, return_counts=True))}

def load_stage_data() -> StageData:
    """Load canonical folds, native GEBCO features, and aligned OOF residuals."""
    config = load_config()
    extent = tuple(float(value) for value in config["domain"]["extent"])
    with np.load(require_file(resolve_input(config, "spatial_folds"))) as folds:
        coords = np.asarray(folds["coordinates"], dtype=np.float64)
        depths = np.asarray(folds["depths"], dtype=np.float64)
    gebco_path = resolve_input(config, "gebco_nc")
    grid = load_native_gebco_grid(gebco_path, gebco_path.replace("gebco_2024_", "gebco_2024_tid_"), extent=extent)
    samples = sample_native_gebco_features(grid, coords, extent=extent)
    with Path(require_file(resolve_input(config, "oof_predictions"))).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != depths.size or [int(row["point_id"]) for row in rows] != list(range(depths.size)):
        raise ContractError("OOF row count or point_id order does not match spatial_folds.npz")
    oof_coords = np.array([[float(row["coord_y"]), float(row["coord_x"])] for row in rows])
    oof_depths = np.array([float(row["true_depth"]) for row in rows])
    if not np.allclose(oof_coords, coords, rtol=0.0, atol=5e-7) or not np.allclose(oof_depths, depths, rtol=0.0, atol=5e-4):
        raise ContractError("OOF coordinates or depths do not match spatial_folds.npz")
    residual = np.array([float(row["gebco_lin"]) for row in rows]) - depths
    output = resolve_stage_dir("stage_a", create=True)
    output.mkdir(parents=True, exist_ok=True)
    return StageData(extent, coords, depths, grid, samples, residual, output)

def nearest_distances(points: np.ndarray, grid: NativeGebcoGrid) -> dict[int, dict[str, float]]:
    """Return nearest TID cell-center distances in local metric coordinates."""
    if points.size == 0:
        return {}
    if grid.tid is None:
        raise ContractError("GEBCO_2024 TID grid is required for distance audits")
    x_scale = METERS_PER_DEGREE * float(np.cos(np.deg2rad(float((grid.lat[0] + grid.lat[-1]) / 2.0))))
    lon_grid, lat_grid = np.meshgrid(grid.lon, grid.lat)
    centers = np.column_stack((lon_grid.ravel() * x_scale, lat_grid.ravel() * METERS_PER_DEGREE))
    query = np.column_stack((points[:, 0] * x_scale, points[:, 1] * METERS_PER_DEGREE))
    result: dict[int, dict[str, float]] = {}
    for tid in DISTANCE_TIDS:
        distances = cKDTree(centers[grid.tid.ravel() == tid]).query(query, k=1)[0]
        result[tid] = {"min": float(distances.min()), "median": float(np.median(distances)),
                       "mean": float(distances.mean()), "p90": float(np.percentile(distances, 90.0))}
    return result

def provenance_row(source: str, points: np.ndarray, data: StageData) -> tuple[dict[str, float | int | str], dict[int, dict[str, float]]]:
    """Summarize chart rows, exact fold matches, and TID distances for one source."""
    west, south, east, north = data.extent
    fold_points = np.column_stack((west + data.coords[:, 1] * (east - west),
                                   north - data.coords[:, 0] * (north - south)))
    lookup = {(round(float(point[0]), 7), round(float(point[1]), 7)): index for index, point in enumerate(fold_points)}
    matched, mismatches, max_mismatch = 0, 0, 0.0
    for point in points:
        index = lookup.get((round(float(point[0]), 7), round(float(point[1]), 7)))
        if index is not None:
            matched += 1
            mismatch = abs(float(point[2]) - float(data.depths[index]))
            if mismatch != 0.0:
                mismatches += 1
                max_mismatch = max(max_mismatch, mismatch)
    distances = nearest_distances(points, data.grid)
    row: dict[str, float | int | str] = {
        "source": source, "n_total": len(points), "n_in_bbox": len(points),
        "n_unique_xyz": len(np.unique(points, axis=0)), "n_coordinate_matches": matched,
        "n_exact_depth_matches": matched - mismatches, "n_depth_mismatches": mismatches,
        "max_abs_depth_mismatch_m": max_mismatch,
    }
    for tid, stats in distances.items():
        row.update({f"tid{tid}_{name}_m": value for name, value in stats.items()})
    return row, distances

def run_e0(data: StageData) -> None:
    """Execute provenance, assimilation-signature, and vertical-datum audits."""
    west, south, east, north = data.extent
    charts = {name: np.loadtxt(require_file(repo_path(f"Official_nautical_chart/{name}"))) for name in CHART_NAMES}
    def in_bbox(points: np.ndarray) -> np.ndarray:
        return (points[:, 0] >= west) & (points[:, 0] <= east) & (points[:, 1] >= south) & (points[:, 1] <= north)
    rows: list[dict[str, float | int | str]] = []
    distance_map: dict[str, dict[int, dict[str, float]]] = {}
    for name, full in charts.items():
        row, distances = provenance_row(name, full[in_bbox(full)], data)
        row["n_total"] = len(full)
        rows.append(row)
        distance_map[name] = distances
    raw_soundings = np.vstack([charts[name] for name in CHART_NAMES if "line" not in name])
    soundings = raw_soundings[in_bbox(raw_soundings)]
    row, distances = provenance_row("all_chart_soundings", soundings, data)
    row["n_total"] = len(raw_soundings)
    rows.append(row)
    distance_map["all_chart_soundings"] = distances
    _, dedup_idx = np.unique(np.round(soundings[:, :2], 7), axis=0, return_index=True)
    dedup_soundings = soundings[np.sort(dedup_idx)]
    fold_row, fold_distances = provenance_row("spatial_folds_matched", dedup_soundings, data)
    rows.append(fold_row)
    distance_map["spatial_folds_matched"] = fold_distances
    base_fields = ["source", "n_total", "n_in_bbox", "n_unique_xyz", "n_coordinate_matches",
                   "n_exact_depth_matches", "n_depth_mismatches", "max_abs_depth_mismatch_m"]
    distance_fields = [f"tid{tid}_{stat}_m" for tid in DISTANCE_TIDS for stat in DIST_STATS]
    write_csv(data.output / "e0_provenance_summary.csv", base_fields + distance_fields, rows)
    error = data.samples["depth_clipped"] - data.depths
    assimilation: dict[str, dict[str, float | int]] = {}
    for tid in (17, 70):
        mask = (data.samples["tid"] == tid) & np.isfinite(error)
        if not np.any(mask):
            assimilation[str(tid)] = {"n": 0}
            continue
        assimilation[str(tid)] = {"n": int(mask.sum()), "bias_m": float(error[mask].mean()),
                                  "mae_m": float(np.abs(error[mask]).mean()),
                                  "rmse_m": float(np.sqrt(np.mean(error[mask] ** 2))),
                                  "n_abs_error_lt_0_1m": int(np.sum(np.abs(error[mask]) < 0.1))}
    flat = (data.depths <= 10.0) & (data.samples["slope_m_per_m"] < 0.01) & (data.samples["mixed_coast_flag"] == 0)
    if not np.any(flat):
        raise ContractError("No shallow flat-bed soundings are available for the datum proxy")
    offset = data.samples["depth_clipped"][flat] - data.depths[flat]
    report = {
        "extent": list(data.extent), "chart_files": {row["source"]: row for row in rows[:4]},
        "totals": {"n_rows": sum(len(values) for values in charts.values()),
                   "n_rows_in_bbox": sum(int(row["n_in_bbox"]) for row in rows[:4])},
        "deduplicated_spatial_fold_match": {key: fold_row[key] for key in base_fields[1:]},
        "grid_2024": {"shape": list(data.grid.elev.shape), "dx_m": float(data.grid.attrs["dx_m"]),
                      "dy_m": float(data.grid.attrs["dy_m"]), "tid_counts": tid_counts(data.grid.tid)},
        "tid_cell_center_distances_m": {key: distance_map[key] for key in ("all_chart_soundings", "51001_depth_line.xyz", "spatial_folds_matched")},
        "assimilation_signature": assimilation,
        "vertical_datum_proxy": {"definition": "GEBCO_2024_depth - chart_depth", "n": int(flat.sum()),
                                 "mean_m": float(offset.mean()), "median_m": float(np.median(offset))},
    }
    with (data.output / "e0_provenance_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(f"[OK] E0 rows={report['totals']['n_rows']}; in_bbox={report['totals']['n_rows_in_bbox']}; "
          f"unique_matches={fold_row['n_exact_depth_matches']}; depth_mismatches={fold_row['n_depth_mismatches']}")
    print(f"[OK] E0 datum proxy: n={flat.sum()}; mean={offset.mean():.6f} m; median={np.median(offset):.6f} m")

def run_e4(data: StageData) -> None:
    """Execute release-stability, TID, slope-smoothing, and depth-strata audits."""
    source = Path(str(data.grid.attrs["source"]))
    suffix = source.name.split("gebco_2024_", 1)[1]
    predictions: dict[int, NDArray[np.float64]] = {}
    release_rows: list[dict[str, float | int | str]] = []
    for year in range(2019, 2025):
        grid, samples = (data.grid, data.samples) if year == 2024 else (
            load_native_gebco_grid(source.parent / f"gebco_{year}_{suffix}", source.parent / f"gebco_{year}_tid_{suffix}", extent=data.extent),
            None)
        samples = sample_native_gebco_features(grid, data.coords, extent=data.extent) if samples is None else samples
        predicted = samples["depth_clipped"]
        if not np.all(np.isfinite(predicted)):
            raise ContractError(f"GEBCO_{year} produced non-finite sampled depths")
        predictions[year] = predicted
        metrics = calc_metrics(data.depths, predicted)
        grid_counts, sounding_counts = tid_counts(grid.tid), tid_counts(samples["tid"])
        row: dict[str, float | int | str] = {"release": year, "n": int(data.depths.size), "R2": metrics["r2"],
                                            "RMSE": metrics["rmse"], "MAE": metrics["mae"],
                                            "bias": float(np.mean(predicted - data.depths))}
        row.update({f"grid_tid_{tid}": grid_counts.get(str(tid), 0) for tid in TIDS})
        row.update({f"sounding_tid_{tid}": sounding_counts.get(str(tid), 0) for tid in TIDS})
        release_rows.append(row)
    for row in release_rows:
        year = int(row["release"])
        delta = predictions[year] - predictions[2024]
        row.update({"correlation_with_2024": 1.0 if year == 2024 else float(pearsonr(predictions[year], predictions[2024]).statistic),
                    "mean_abs_delta_vs_2024_m": float(np.abs(delta).mean()),
                    "max_abs_delta_vs_2024_m": float(np.abs(delta).max())})
    release_fields = ["release", "n", "R2", "RMSE", "MAE", "bias", *[f"grid_tid_{tid}" for tid in TIDS],
                      *[f"sounding_tid_{tid}" for tid in TIDS], "correlation_with_2024",
                      "mean_abs_delta_vs_2024_m", "max_abs_delta_vs_2024_m"]
    write_csv(data.output / "e4_release_stability.csv", release_fields, release_rows)
    error = predictions[2024] - data.depths
    tid_rows: list[dict[str, float | int | str]] = []
    for tid in TIDS:
        mask = (data.samples["tid"] == tid) & np.isfinite(error)
        if not np.any(mask):
            tid_rows.append({"tid": tid, "n": 0, "bias": "", "MAE": "", "RMSE": "",
                             "median_abs_error": "", "p90_abs_error": "", "n_abs_error_lt_0_1m": 0})
            continue
        absolute = np.abs(error[mask])
        tid_rows.append({"tid": tid, "n": int(mask.sum()), "bias": float(error[mask].mean()),
                         "MAE": float(absolute.mean()), "RMSE": float(np.sqrt(np.mean(error[mask] ** 2))),
                         "median_abs_error": float(np.median(absolute)), "p90_abs_error": float(np.percentile(absolute, 90)),
                         "n_abs_error_lt_0_1m": int(np.sum(absolute < 0.1))})
    write_csv(data.output / "e4_tid_stratified_error.csv",
              ["tid", "n", "bias", "MAE", "RMSE", "median_abs_error", "p90_abs_error", "n_abs_error_lt_0_1m"], tid_rows)
    slope = data.samples["slope_m_per_m"]
    responses = {"abs_gebco_error": np.abs(error), "abs_oof_residual": np.abs(data.oof_residual)}
    finite = np.isfinite(slope) & np.logical_and.reduce([np.isfinite(values) for values in responses.values()])
    design = sm.add_constant(slope[finite])
    regression_rows: list[dict[str, float | int | str]] = []
    for response, values in responses.items():
        x, y = slope[finite], values[finite]
        ols = linregress(x, y)
        rho = spearmanr(x, y)
        common = {"response": response, "n": int(x.size), "pearson_r": float(ols.rvalue),
                  "pearson_p": float(ols.pvalue), "spearman_rho": float(rho.statistic),
                  "spearman_p": float(rho.pvalue), "theoretical_scale_m": THEORY_M}
        regression_rows.append({**common, "method": "OLS", "tau": "", "beta_m_per_unit_slope": float(ols.slope),
                                "intercept_m": float(ols.intercept), "std_error_m": float(ols.stderr),
                                "p_value": float(ols.pvalue), "r_squared": float(ols.rvalue ** 2),
                                "beta_to_theory_ratio": float(ols.slope / THEORY_M)})
        for tau in (0.50, 0.90):
            fit = sm.QuantReg(y, design).fit(q=tau, max_iter=10000)
            regression_rows.append({**common, "method": "quantile", "tau": tau,
                                    "beta_m_per_unit_slope": float(fit.params[1]), "intercept_m": float(fit.params[0]),
                                    "std_error_m": float(fit.bse[1]), "p_value": float(fit.pvalues[1]),
                                    "r_squared": "", "beta_to_theory_ratio": float(fit.params[1] / THEORY_M)})
    write_csv(data.output / "e4_slope_smoothing_regression.csv",
              ["response", "method", "tau", "n", "beta_m_per_unit_slope", "intercept_m", "std_error_m",
               "p_value", "r_squared", "pearson_r", "pearson_p", "spearman_rho", "spearman_p",
               "theoretical_scale_m", "beta_to_theory_ratio"], regression_rows)
    masks = (data.depths <= 5.0, (data.depths > 5.0) & (data.depths <= 10.0),
             (data.depths > 10.0) & (data.depths <= 20.0), (data.depths > 20.0) & (data.depths <= 40.0),
             data.depths > 40.0)
    depth_rows: list[dict[str, float | int | str]] = []
    for label, mask in zip(("0-5", "5-10", "10-20", "20-40", ">40"), masks):
        valid_mask = mask & np.isfinite(error)
        if not np.any(valid_mask):
            depth_rows.append({"depth_stratum_m": label, "n": 0, "bias": "", "MAE": "", "RMSE": "",
                               "median_signed_error": "", "p90_abs_error": ""})
            continue
        selected = error[valid_mask]
        depth_rows.append({"depth_stratum_m": label, "n": int(valid_mask.sum()), "bias": float(selected.mean()),
                           "MAE": float(np.abs(selected).mean()), "RMSE": float(np.sqrt(np.mean(selected ** 2))),
                           "median_signed_error": float(np.median(selected)),
                           "p90_abs_error": float(np.percentile(np.abs(selected), 90))})
    write_csv(data.output / "e4_depth_strata_bias.csv",
              ["depth_stratum_m", "n", "bias", "MAE", "RMSE", "median_signed_error", "p90_abs_error"], depth_rows)
    for row in release_rows:
        print(f"[OK] E4 GEBCO_{row['release']}: R2={row['R2']:.6f}; RMSE={row['RMSE']:.6f}; MAE={row['MAE']:.6f}; bias={row['bias']:.6f}")

def main() -> int:
    """Execute E0 and E4, then write all six required artefacts."""
    data = load_stage_data()
    run_e0(data)
    run_e4(data)
    print(f"[OK] Artefacts: {data.output}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
