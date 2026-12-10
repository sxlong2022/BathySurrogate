#!/usr/bin/env -S uv run --script
# noqa: SIZE_OK - self-contained tutorial required by the release workflow
# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy", "scipy", "scikit-learn", "matplotlib", "netCDF4"]
# ///
# ─── How to run ───
# 1. Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run: uv run examples/run_synthetic_tutorial.py [ARGS]
# 3. Or use the project environment: python examples/run_synthetic_tutorial.py [ARGS]
# ──────────────────
"""Run the complete BathySurrogate diagnostic workflow on synthetic coastal data."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Final, Mapping, NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, laplace, uniform_filter, zoom
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

def _load_module(name: str, relative_path: str) -> ModuleType:
    """Load a diagnostic module without importing the torch-dependent package root."""
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load diagnostic module: {relative_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


geostatistics = _load_module("bathysurrogate_geostatistics", "bathysurrogate/geostatistics.py")
optical_diagnostics = _load_module("bathysurrogate_optical_diagnostics", "bathysurrogate/optical_diagnostics.py")
spatial_diagnostics = _load_module("bathysurrogate_spatial_diagnostics", "bathysurrogate/spatial_diagnostics.py")
coords_norm_to_utm_km = geostatistics.coords_norm_to_utm_km
effective_sample_size = geostatistics.effective_sample_size
fit_variogram_wls = geostatistics.fit_variogram_wls
ordinary_kriging_predict = geostatistics.ordinary_kriging_predict
regression_kriging_predict = geostatistics.regression_kriging_predict
cmi_permutation_test = optical_diagnostics.cmi_permutation_test
compute_spm_proxies = optical_diagnostics.compute_spm_proxies
summarize_spm_proxies = optical_diagnostics.summarize_spm_proxies
ConformalResult = spatial_diagnostics.ConformalResult
block_aware_conformal_uq = spatial_diagnostics.block_aware_conformal_uq
compute_aoa_dissimilarity = spatial_diagnostics.compute_aoa_dissimilarity
naive_random_conformal_uq = spatial_diagnostics.naive_random_conformal_uq

FloatArray = NDArray[np.float64]
WIDTH_KM: Final = 24.0
HEIGHT_KM: Final = 20.0
GRID_SIZE: Final = 56
DEPTH_MAX: Final = 75.0
DEFAULT_OUT_DIR: Final = REPO_ROOT / "examples" / "output"


class TutorialError(RuntimeError):
    """Raised when synthetic cross-fitting violates its numerical contract."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)  # noqa: SLOTS_OK - Python 3.9 support
class TutorialConfig:
    seed: int
    n_points: int
    n_permutations: int


@dataclass(frozen=True)  # noqa: SLOTS_OK - Python 3.9 support
class SyntheticData:
    depth: FloatArray
    prior: FloatArray
    water: NDArray[np.bool_]
    b5: FloatArray
    coords_norm: FloatArray
    coords_km: FloatArray
    depths: FloatArray
    prior_points: FloatArray
    terrain: FloatArray
    slopes: FloatArray
    band_points: Mapping[str, FloatArray]


@dataclass(frozen=True)  # noqa: SLOTS_OK - Python 3.9 support
class PredictionBundle:
    ok: FloatArray
    rk: FloatArray
    rf: FloatArray
    residual_rf: FloatArray
    nested_rk: Mapping[int, FloatArray]
    folds: NDArray[np.int64]
    blocks: NDArray[np.int64]


class PreviewData(NamedTuple):
    data: SyntheticData
    predictions: PredictionBundle
    conformal: Mapping[str, ConformalResult]


@dataclass(frozen=True)  # noqa: SLOTS_OK - Python 3.9 support
class TutorialResult:
    summary_csv: Path | None
    preview_png: Path | None
    metrics: Mapping[str, float]


def _sample_grid(grid: FloatArray, coords: FloatArray) -> FloatArray:
    axis = np.linspace(0.0, 1.0, grid.shape[0])
    interpolator = RegularGridInterpolator((axis, axis), grid, bounds_error=False, fill_value=None)
    return np.asarray(interpolator(coords), dtype=np.float64)


def _cluster_soundings(rng: np.random.Generator, water: NDArray[np.bool_], count: int) -> FloatArray:
    centers = np.array([[0.14, 0.32], [0.20, 0.68], [0.43, 0.38],
                          [0.56, 0.78], [0.78, 0.52], [0.88, 0.86]])
    per_center = int(np.ceil(count / len(centers)))
    accepted: list[FloatArray] = []
    for center in centers:
        cluster: list[FloatArray] = []
        while sum(part.shape[0] for part in cluster) < per_center:
            points = np.clip(rng.normal(center, 0.047, size=(2 * per_center, 2)), 0.001, 0.999)
            rows = np.rint(points[:, 0] * (GRID_SIZE - 1)).astype(int)
            cols = np.rint(points[:, 1] * (GRID_SIZE - 1)).astype(int)
            cluster.append(points[water[rows, cols]])
        accepted.append(np.vstack(cluster)[:per_center])
    return np.vstack(accepted)[:count]


def _make_synthetic_data(config: TutorialConfig) -> SyntheticData:
    rng = np.random.default_rng(config.seed)
    yy, xx = np.mgrid[0:1:complex(GRID_SIZE), 0:1:complex(GRID_SIZE)]
    coast = 0.16 + 0.045 * np.sin(2.0 * np.pi * yy)
    offshore = np.maximum(xx - coast, 0.0)
    water = xx > coast
    depth = 1.2 + 49.0 * (1.0 - np.exp(-offshore / 0.27))
    depth += 3.0 * np.sin(2.0 * np.pi * yy) * offshore + 1.1 * np.cos(3.0 * np.pi * xx) * offshore
    depth[~water] = 0.0

    coarse = depth.reshape(GRID_SIZE // 4, 4, GRID_SIZE // 4, 4).mean(axis=(1, 3))
    prior = gaussian_filter(zoom(coarse, 4.0, order=1), sigma=1.1) + 1.2 - 0.008 * depth
    prior[~water] = 0.0
    grad_y, grad_x = np.gradient(prior, HEIGHT_KM / GRID_SIZE, WIDTH_KM / GRID_SIZE)
    slope = np.hypot(grad_y, grad_x)
    curvature = laplace(prior)
    local_std = np.sqrt(np.maximum(uniform_filter(prior**2, size=3) - uniform_filter(prior, size=3) ** 2, 0.0))

    turbidity = np.exp(-((xx - 0.36) ** 2 + (yy - 0.58) ** 2) / 0.07)
    turbidity += 0.55 * np.exp(-offshore / 0.08) + rng.normal(0.0, 0.08, depth.shape)
    turbidity = gaussian_filter(np.maximum(turbidity, 0.0), sigma=1.0)
    bands = {
        "B2": 0.075 + 0.035 * turbidity,
        "B3": 0.095 + 0.045 * turbidity,
        "B4": 0.012 + 0.055 * turbidity,
        "B5": 0.008 + 0.070 * turbidity,
        "B8A": 0.004 + 0.022 * turbidity,
        "B11": 0.002 + 0.009 * turbidity,
    }
    bands = {name: np.maximum(values + rng.normal(0.0, 0.0015, depth.shape), 1e-6) for name, values in bands.items()}

    coords_norm = _cluster_soundings(rng, water, config.n_points)
    coords_km = coords_norm_to_utm_km(coords_norm, width_km=WIDTH_KM, height_km=HEIGHT_KM)
    prior_points = _sample_grid(prior, coords_norm)
    depths = _sample_grid(depth, coords_norm)
    slopes = _sample_grid(slope, coords_norm)
    terrain = np.column_stack((prior_points, slopes, _sample_grid(curvature, coords_norm),
                               _sample_grid(local_std, coords_norm), coords_norm))
    band_points = {name: _sample_grid(values, coords_norm) for name, values in bands.items()}
    return SyntheticData(depth, prior, water, bands["B5"], coords_norm, coords_km, depths,
                         prior_points, terrain, slopes, band_points)


def _block_ids(coords: FloatArray, blocks_per_axis: int) -> NDArray[np.int64]:
    rows = np.minimum((coords[:, 0] * blocks_per_axis).astype(int), blocks_per_axis - 1)
    cols = np.minimum((coords[:, 1] * blocks_per_axis).astype(int), blocks_per_axis - 1)
    return rows * blocks_per_axis + cols


def _fit_rk(data: SyntheticData, train: NDArray[np.int64], query: NDArray[np.int64]) -> FloatArray:
    prediction, _ = regression_kriging_predict(
        data.coords_km[train], data.prior_points[train, None], data.depths[train],
        data.coords_km[query], data.prior_points[query, None],
    )
    return np.clip(prediction, 0.0, DEPTH_MAX)


def _crossfit(data: SyntheticData, config: TutorialConfig) -> PredictionBundle:
    blocks = _block_ids(data.coords_norm, 4)
    unique_blocks = np.unique(blocks)
    folds = np.searchsorted(unique_blocks, blocks) % 4
    count = data.depths.size
    predictions = {name: np.full(count, np.nan) for name in ("ok", "rk", "rf", "residual_rf")}
    for fold in np.unique(folds):
        train = np.flatnonzero(folds != fold)
        query = np.flatnonzero(folds == fold)
        predictions["ok"][query] = ordinary_kriging_predict(data.coords_km[train], data.depths[train], data.coords_km[query])[0]
        predictions["rk"][query] = _fit_rk(data, train, query)
        params = dict(n_estimators=60, max_depth=8, min_samples_leaf=2, max_features="sqrt", random_state=config.seed, n_jobs=1)
        rf = RandomForestRegressor(**params).fit(data.terrain[train], data.depths[train])
        residual_rf = RandomForestRegressor(**params).fit(data.terrain[train], data.depths[train] - data.prior_points[train])
        predictions["rf"][query] = rf.predict(data.terrain[query])
        predictions["residual_rf"][query] = data.prior_points[query] + residual_rf.predict(data.terrain[query])

    nested: dict[int, FloatArray] = {}
    for outer in np.unique(folds):
        outer_train = folds != outer
        nested_pred = data.depths.copy()
        for inner in np.unique(folds[outer_train]):
            train = np.flatnonzero(outer_train & (folds != inner))
            query = np.flatnonzero(folds == inner)
            nested_pred[query] = _fit_rk(data, train, query)
        nested[int(outer)] = nested_pred
    if not all(np.all(np.isfinite(values)) for values in predictions.values()):
        raise TutorialError("Cross-fitting produced non-finite predictions")
    return PredictionBundle(predictions["ok"], predictions["rk"], predictions["rf"], predictions["residual_rf"],
                            nested, folds, blocks)


def _quantile(scores: FloatArray, alpha: float) -> float:
    rank = int(np.ceil((scores.size + 1) * (1.0 - alpha)))
    return float("inf") if rank > scores.size else float(np.sort(scores)[rank - 1])


def _slope_conformal(data: SyntheticData, bundle: PredictionBundle, alpha: float = 0.10) -> ConformalResult:
    truth, pred, folds, blocks = data.depths, bundle.rk, bundle.folds, bundle.blocks
    lower, upper = np.empty_like(truth), np.empty_like(truth)
    for outer in np.unique(folds):
        held_out = folds == outer
        calibration = (folds != outer) & ~np.isin(blocks, np.unique(blocks[held_out]))
        outer_train = folds != outer
        nested = bundle.nested_rk[int(outer)]
        held_fit = LinearRegression().fit(data.slopes[outer_train, None], np.abs(truth[outer_train] - nested[outer_train]))
        held_scale = np.maximum(held_fit.intercept_ + held_fit.coef_[0] * data.slopes[held_out], 0.5)
        cal_scale = np.empty_like(truth)
        for inner in np.unique(folds[outer_train]):
            inner_cal = folds == inner
            inner_train = outer_train & (folds != inner) & ~np.isin(blocks, np.unique(blocks[inner_cal]))
            fit = LinearRegression().fit(data.slopes[inner_train, None], np.abs(truth[inner_train] - nested[inner_train]))
            cal_scale[inner_cal] = np.maximum(fit.intercept_ + fit.coef_[0] * data.slopes[inner_cal], 0.5)
        scores = np.abs(truth[calibration] - nested[calibration]) / cal_scale[calibration]
        radius = _quantile(scores, alpha) * held_scale
        lower[held_out], upper[held_out] = pred[held_out] - radius, pred[held_out] + radius
    width = upper - lower
    covered = (truth >= lower) & (truth <= upper)
    winkler = width + (2.0 / alpha) * (np.maximum(lower - truth, 0.0) + np.maximum(truth - upper, 0.0))
    return {"lower": lower, "upper": upper, "width": width, "covered": covered,
            "winkler_score": winkler, "mean_coverage": float(np.mean(covered)),
            "mean_width": float(np.mean(width)), "mean_winkler": float(np.mean(winkler))}


def _model_metrics(truth: FloatArray, prediction: FloatArray) -> tuple[float, float, float]:
    return float(r2_score(truth, prediction)), float(np.sqrt(mean_squared_error(truth, prediction))), float(mean_absolute_error(truth, prediction))


def _metric_rows(data: SyntheticData, bundle: PredictionBundle, conformal: Mapping[str, ConformalResult], config: TutorialConfig) -> list[dict[str, str | float | int]]:
    rows: list[dict[str, str | float | int]] = []
    add = lambda section, metric, value, kind="numeric", unit="": rows.append(
        {"section": section, "metric": metric, "kind": kind, "value": value, "unit": unit})
    add("config", "seed", config.seed)
    add("config", "n_points", config.n_points)
    add("config", "n_permutations", config.n_permutations)
    distances = cdist(data.coords_km, data.coords_km)
    np.fill_diagonal(distances, np.inf)
    for size in (3, 4, 6):
        add("spatial", f"block_count_{size}x{size}", int(np.unique(_block_ids(data.coords_norm, size)).size), unit="blocks")
    for buffer_km in (0.5, 1.0, 2.0, 3.0):
        # Buffered leave-one-out (BLOO): mean fraction of neighbors within exclusion radius
        fraction = float(np.mean(np.sum(distances <= buffer_km, axis=1) / (data.depths.size - 1)))
        add("spatial", f"bloo_exclusion_fraction_{buffer_km:g}km", fraction, unit="fraction")
    drift = LinearRegression().fit(data.prior_points[:, None], data.depths)
    residual = data.depths - drift.predict(data.prior_points[:, None])
    for name, values in (("raw_depth", data.depths), ("linear_residual", residual)):
        vario = fit_variogram_wls(data.coords_km, values)
        add("variogram", f"{name}.model_type", vario.model_type, kind="text")
        add("variogram", f"{name}.range_km", vario.range_km, unit="km")
        add("variogram", f"{name}.nugget", vario.nugget, unit="m2")
        add("variogram", f"{name}.partial_sill", vario.partial_sill, unit="m2")
        add("variogram", f"{name}.nugget_ratio", vario.nugget_ratio, unit="fraction")
        add("variogram", f"{name}.n_eff", effective_sample_size(data.coords_km, vario), unit="samples")
    aoa = compute_aoa_dissimilarity(data.terrain, data.terrain)
    add("aoa", "di_threshold", aoa["di_threshold"])
    add("aoa", "in_aoa_fraction", float(np.mean(aoa["in_aoa"])), unit="fraction")
    proxies = compute_spm_proxies(data.band_points)
    spm = summarize_spm_proxies(data.band_points)
    add("optical", "odw_fraction_b5", spm.odw_fraction_b5, unit="fraction")
    add("optical", "odw_fraction_b4", spm.odw_fraction_b4, unit="fraction")
    add("optical", "median_b5", spm.median_b5, unit="sr-1")
    cmi = cmi_permutation_test(np.column_stack((proxies["B2"], proxies["B3"])),
                               np.column_stack((proxies["B4"], proxies["B5"], proxies["B8A"])),
                               data.prior_points, k=3, n_permutations=config.n_permutations,
                               g_strata=8, seed=config.seed)
    for metric, key in (("cmi_nats", "cmi_nats"), ("null_mean", "null_mean"),
                        ("null_p95", "null_p95"), ("cmi_p_value", "p_value")):
        add("optical", metric, cmi[key])
    predictions = {"prior": data.prior_points, "ok": bundle.ok, "rk": bundle.rk,
                   "rf_no_opt_native": bundle.rf, "res_rf_no_opt_native": bundle.residual_rf}
    for name, prediction in predictions.items():
        r2, rmse, mae = _model_metrics(data.depths, np.clip(prediction, 0.0, DEPTH_MAX))
        add("model", f"{name}.r2", r2)
        add("model", f"{name}.rmse", rmse, unit="m")
        add("model", f"{name}.mae", mae, unit="m")
    for name, result in conformal.items():
        for key in ("mean_coverage", "mean_width", "mean_winkler"):
            add("conformal", f"{name}.{key}", result[key], unit="fraction" if key == "mean_coverage" else "m")
    return rows


def _write_preview(path: Path, preview: PreviewData) -> None:
    data, bundle = preview.data, preview.predictions
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.0))
    panels = (
        (axes[0, 0], np.where(data.water, data.depth, np.nan), "YlGnBu", "Synthetic depth (m)"),
        (axes[0, 1], np.where(data.water, data.prior - data.depth, np.nan), "RdBu_r", "Prior bias (m)"),
        (axes[1, 0], np.where(data.water, data.b5 > 0.03, np.nan), "Blues", "ODW screen: B5 > 0.03"),
    )
    for ax, values, cmap, title in panels:
        image = ax.imshow(values, origin="upper", cmap=cmap, extent=(0.0, WIDTH_KM, HEIGHT_KM, 0.0), aspect="auto")
        ax.scatter(data.coords_km[:, 0], data.coords_km[:, 1], s=7, c="black", alpha=0.45, edgecolors="none")
        ax.set_title(title)
        ax.set_xlabel("Eastings (km)")
        ax.set_ylabel("Northings (km)")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    widths = preview.conformal["nested_slope"]["width"]
    scatter = axes[1, 1].scatter(data.slopes, widths, c=bundle.blocks, cmap="tab20", s=18, alpha=0.8)
    axes[1, 1].set_title("Slope-normalized 90% width")
    axes[1, 1].set_xlabel("Terrain slope (m/m)")
    axes[1, 1].set_ylabel("Interval width (m)")
    fig.colorbar(scatter, ax=axes[1, 1], fraction=0.046, pad=0.04, label="Spatial block")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _execute(config: TutorialConfig, out_dir: Path) -> TutorialResult:
    data = _make_synthetic_data(config)
    bundle = _crossfit(data, config)
    conformal = {
        "naive_random": naive_random_conformal_uq(data.depths, bundle.rk, alpha=0.10, seed=config.seed),
        "nested_block": block_aware_conformal_uq(data.depths, bundle.rk, bundle.folds, bundle.blocks,
                                                  alpha=0.10, nested_oof_calib_preds=bundle.nested_rk),
        "nested_slope": _slope_conformal(data, bundle),
    }
    rows = _metric_rows(data, bundle, conformal, config)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "synthetic_summary.csv"
    preview_path = out_dir / "synthetic_diagnostics.png"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["section", "metric", "kind", "value", "unit"])
        writer.writeheader()
        writer.writerows(rows)
    _write_preview(preview_path, PreviewData(data, bundle, conformal))
    metrics = {f"{row['section']}.{row['metric']}": float(row["value"]) for row in rows if row["kind"] == "numeric"}
    return TutorialResult(summary_path, preview_path, metrics)


def run_tutorial(config: TutorialConfig, out_dir: Path | None) -> TutorialResult:
    """Run the tutorial and optionally retain its CSV and PNG artifacts."""
    if out_dir is not None:
        return _execute(config, out_dir)
    with tempfile.TemporaryDirectory(prefix="bathysurrogate_tutorial_") as temp_dir:
        result = _execute(config, Path(temp_dir))
    return TutorialResult(None, None, result.metrics)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Artifact directory; default: examples/output/")
    parser.add_argument("--no-write", action="store_true", help="Use a temporary directory and remove it after the run")
    parser.add_argument("--seed", type=int, default=42, help="Random seed; default: 42")
    parser.add_argument("--n-points", type=int, default=180, help="Synthetic sounding count; default: 180")
    parser.add_argument("--permutations", type=int, default=39, help="KSG permutation count; default: 39")
    args = parser.parse_args(argv)
    if args.n_points < 80 or args.permutations < 9:
        parser.error("--n-points must be >= 80 and --permutations must be >= 9")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = TutorialConfig(args.seed, args.n_points, args.permutations)
    result = run_tutorial(config, None if args.no_write else args.out_dir)
    print(f"[OK] Synthetic seed={config.seed}; soundings={config.n_points}; permutations={config.n_permutations}")
    print(f"[OK] RK OOF: R2={result.metrics['model.rk.r2']:.3f}; MAE={result.metrics['model.rk.mae']:.2f} m")
    print(f"[OK] n_eff: raw={result.metrics['variogram.raw_depth.n_eff']:.1f}; residual={result.metrics['variogram.linear_residual.n_eff']:.1f}")
    print(f"[OK] ODW B5>0.03={result.metrics['optical.odw_fraction_b5']:.1%}; KSG CMI={result.metrics['optical.cmi_nats']:.3f} nats; p={result.metrics['optical.cmi_p_value']:.3f}")
    print("[OK] Conformal coverage: " + "; ".join(
        f"{name}={result.metrics[f'conformal.{name}.mean_coverage']:.1%}" for name in ("naive_random", "nested_block", "nested_slope")))
    if result.summary_csv is not None and result.preview_png is not None:
        print(f"[OK] Wrote {result.summary_csv}")
        print(f"[OK] Wrote {result.preview_png}")
    else:
        print("[OK] Temporary artifacts removed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
