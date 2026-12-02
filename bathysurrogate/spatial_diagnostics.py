"""Native GEBCO terrain features, AOA, and conformal uncertainty diagnostics."""
from __future__ import annotations
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Mapping, TypedDict
import netCDF4
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.spatial.distance import cdist, pdist, squareform
FloatArray = NDArray[np.float64]
DEFAULT_EXTENT: Final = (122.35, 30.62, 122.60, 30.80)
METERS_PER_DEGREE: Final = 111_320.0
class FeatureSamples(TypedDict):
    depth_clipped: FloatArray; slope_m_per_m: FloatArray; slope_m_per_km: FloatArray
    laplacian: FloatArray; local_std_3x3: FloatArray; depth_nearest: FloatArray
    tid: FloatArray; mixed_coast_flag: NDArray[np.uint8]
class AoaResult(TypedDict):
    di_train: FloatArray; di_query: FloatArray; di_threshold: float; in_aoa: NDArray[np.bool_]
class ConformalResult(TypedDict):
    lower: FloatArray; upper: FloatArray; width: FloatArray; covered: NDArray[np.bool_]
    winkler_score: FloatArray; mean_coverage: float; mean_width: float; mean_winkler: float
@dataclass(frozen=True)  # noqa: SLOTS_OK - Python 3.9 compatibility
class NativeGebcoGrid:
    """Ascending native GEBCO grid with terrain and coast diagnostics."""
    lat: FloatArray; lon: FloatArray; elev: FloatArray; depth_clipped: FloatArray
    tid: FloatArray | None; slope_m_per_m: FloatArray; slope_m_per_km: FloatArray
    laplacian: FloatArray; local_std_3x3: FloatArray; mixed_coast_flag: NDArray[np.uint8]
    attrs: Mapping[str, str | float | tuple[float, float, float, float] | None]
@dataclass(frozen=True)  # noqa: SLOTS_OK - Python 3.9 compatibility
class SpatialDiagnosticsError(ValueError):
    """Raised when diagnostic inputs violate their numerical contract."""
    reason: str
    def __str__(self) -> str:
        return f"Spatial diagnostics input error: {self.reason}"
def _check(condition: bool, reason: str) -> None:
    if not condition:
        raise SpatialDiagnosticsError(reason)
def _read_netcdf(source_path: str | Path, names: tuple[str, ...]) -> dict[str, FloatArray]:
    """Copy a NetCDF file to an ASCII temp path before reading masked arrays."""
    source = Path(source_path)
    _check(source.is_file(), f"NetCDF file not found: {source}")
    with tempfile.TemporaryDirectory(prefix="bathysurrogate_nc_") as temp_dir:
        temp_path = Path(temp_dir) / "grid.nc"
        shutil.copyfile(source, temp_path)
        with netCDF4.Dataset(temp_path) as dataset:
            arrays: dict[str, FloatArray] = {}
            for name in names:
                masked = np.ma.asarray(dataset.variables[name][:], dtype=np.float64)
                arrays[name] = np.asarray(masked.filled(np.nan), dtype=np.float64)
    return arrays
def _extent_bounds(extent: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Return a finite west/south/east/north bounding box."""
    west, south, east, north = (float(value) for value in extent)
    _check(np.all(np.isfinite([west, south, east, north])) and east > west and north > south,
           "extent must be finite with east > west and north > south")
    return west, south, east, north
def load_native_gebco_grid(
    nc_path: str | Path,
    tid_nc_path: str | Path | None = None,
    width_km: float = 23.948,
    height_km: float = 19.956,
    extent: tuple[float, float, float, float] = DEFAULT_EXTENT,
) -> NativeGebcoGrid:
    """Load native GEBCO elevation and derive metric terrain diagnostics."""
    arrays = _read_netcdf(nc_path, ("lat", "lon", "elevation"))
    lat, lon, elev = arrays["lat"], arrays["lon"], arrays["elevation"]
    _check(lat.ndim == 1 and lon.ndim == 1 and elev.shape == (lat.size, lon.size),
           "elevation must have shape (lat, lon)")
    _check(lat.size >= 2 and lon.size >= 2 and np.all(np.isfinite(lat)) and np.all(np.isfinite(lon)),
           "lat and lon need at least two finite coordinates")
    lat_order, lon_order = np.argsort(lat), np.argsort(lon)
    lat, lon = lat[lat_order], lon[lon_order]
    _check(np.all(np.diff(lat) > 0.0) and np.all(np.diff(lon) > 0.0),
           "lat and lon coordinates must be unique")
    elev = elev[np.ix_(lat_order, lon_order)]
    tid = None
    if tid_nc_path is not None:
        tid_arrays = _read_netcdf(tid_nc_path, ("lat", "lon", "tid"))
        t_lat, t_lon, t_raw = tid_arrays["lat"], tid_arrays["lon"], tid_arrays["tid"]
        _check(t_raw.shape == elev.shape and t_lat.size == lat.size and t_lon.size == lon.size,
               "tid grid must match the elevation grid shape")
        t_lat_order, t_lon_order = np.argsort(t_lat), np.argsort(t_lon)
        t_lat, t_lon = t_lat[t_lat_order], t_lon[t_lon_order]
        _check(np.allclose(t_lat, lat, rtol=0.0, atol=1e-7) and np.allclose(t_lon, lon, rtol=0.0, atol=1e-7),
               "tid coordinates must align with the elevation grid")
        tid = t_raw[np.ix_(t_lat_order, t_lon_order)]
    west, south, east, north = _extent_bounds(extent)
    _check(np.isfinite(width_km) and np.isfinite(height_km) and width_km > 0.0 and height_km > 0.0,
           "width_km and height_km must be finite and positive")
    mid_lat = np.deg2rad(float((lat[0] + lat[-1]) / 2.0))
    y_m, x_m = lat * METERS_PER_DEGREE, lon * METERS_PER_DEGREE * np.cos(mid_lat)
    dy_m, dx_m = float(np.median(np.diff(y_m))), float(np.median(np.diff(x_m)))
    grad_y, grad_x = np.gradient(elev, y_m, x_m)
    slope = np.hypot(grad_y, grad_x)
    center = elev[1:-1, 1:-1]
    laplacian = np.full_like(elev, np.nan)
    laplacian[1:-1, 1:-1] = (
        (elev[2:, 1:-1] - 2.0 * center + elev[:-2, 1:-1]) / dy_m**2
        + (elev[1:-1, 2:] - 2.0 * center + elev[1:-1, :-2]) / dx_m**2
    )
    valid = np.isfinite(elev)
    filled = np.where(valid, elev, 0.0)
    count = uniform_filter(valid.astype(np.float64), size=3, mode="nearest")
    mean = uniform_filter(filled, size=3, mode="nearest") / count
    second = uniform_filter(filled**2, size=3, mode="nearest") / count
    local_std = np.where(count > 0.0, np.sqrt(np.maximum(second - mean**2, 0.0)), np.nan)
    coast_seed = np.isfinite(elev) & (elev >= 0.0)
    mixed_coast = maximum_filter(coast_seed.astype(np.uint8), size=3, mode="constant", cval=0)
    attrs = {"source": str(nc_path), "tid_source": None if tid_nc_path is None else str(tid_nc_path),
             "extent": (west, south, east, north), "width_km": float(width_km),
             "height_km": float(height_km), "dy_m": dy_m, "dx_m": dx_m}
    return NativeGebcoGrid(lat=lat, lon=lon, elev=elev, depth_clipped=np.maximum(-elev, 0.0),
                           tid=tid, slope_m_per_m=slope, slope_m_per_km=slope * 1000.0,
                           laplacian=laplacian, local_std_3x3=local_std,
                           mixed_coast_flag=mixed_coast, attrs=attrs)
def sample_native_gebco_features(
    grid: NativeGebcoGrid,
    coords_norm: ArrayLike,
    extent: tuple[float, float, float, float] = DEFAULT_EXTENT,
) -> FeatureSamples:
    """Sample terrain features at normalized north-up (y, x) coordinates."""
    coords = np.asarray(coords_norm, dtype=np.float64)
    _check(coords.ndim == 2 and coords.shape[1] == 2 and np.all(np.isfinite(coords)),
           "coords_norm must be a finite array with shape (n, 2)")
    _check(np.all((coords >= 0.0) & (coords <= 1.0)),
           "coords_norm values must lie within [0.0, 1.0]")
    west, south, east, north = _extent_bounds(extent)
    points = np.column_stack([north - coords[:, 0] * (north - south),
                              west + coords[:, 1] * (east - west)])
    def interpolate(values: FloatArray, method: Literal["linear", "nearest"]) -> FloatArray:
        interpolator = RegularGridInterpolator((grid.lat, grid.lon), values, method=method,
                                               bounds_error=False, fill_value=None)
        return np.asarray(interpolator(points), dtype=np.float64)
    tid = (np.full(coords.shape[0], np.nan, dtype=np.float64) if grid.tid is None
           else interpolate(grid.tid, "nearest"))
    mixed_coast = np.rint(interpolate(grid.mixed_coast_flag.astype(np.float64), "nearest")).astype(np.uint8)
    return {"depth_clipped": interpolate(grid.depth_clipped, "linear"),
            "slope_m_per_m": interpolate(grid.slope_m_per_m, "linear"),
            "slope_m_per_km": interpolate(grid.slope_m_per_km, "linear"),
            "laplacian": interpolate(grid.laplacian, "linear"),
            "local_std_3x3": interpolate(grid.local_std_3x3, "linear"),
            "depth_nearest": interpolate(grid.depth_clipped, "nearest"),
            "tid": tid, "mixed_coast_flag": mixed_coast}
def compute_aoa_dissimilarity(
    train_X: ArrayLike,
    query_X: ArrayLike,
    weights: ArrayLike | None = None,
) -> AoaResult:
    """Compute the Meyer and Pebesma (2021) dissimilarity index and AOA flag."""
    train, query = np.asarray(train_X, dtype=np.float64), np.asarray(query_X, dtype=np.float64)
    _check(train.ndim == 2 and train.shape[0] >= 2 and train.shape[1] > 0 and np.all(np.isfinite(train)),
           "train_X must be finite with at least two rows and one feature")
    _check(query.ndim == 2 and query.shape[1] == train.shape[1] and np.all(np.isfinite(query)),
           "query_X must be finite and match train_X features")
    if weights is None:
        weight_array = np.ones(train.shape[1], dtype=np.float64)
    else:
        weight_array = np.asarray(weights, dtype=np.float64)
        _check(weight_array.shape == (train.shape[1],) and np.all(np.isfinite(weight_array))
               and np.all(weight_array >= 0.0) and np.any(weight_array > 0.0),
               "weights must be finite, nonnegative, match features, and include a positive value")
    mean, std = np.mean(train, axis=0), np.std(train, axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    train_z, query_z = (train - mean) / std * weight_array, (query - mean) / std * weight_array
    train_distances = pdist(train_z)
    mean_distance = float(np.mean(train_distances))
    normalizer = mean_distance if mean_distance > 1e-12 else 1.0
    distance_matrix = squareform(train_distances) / normalizer
    np.fill_diagonal(distance_matrix, np.inf)
    di_train, di_query = np.min(distance_matrix, axis=1), np.min(cdist(query_z, train_z) / normalizer, axis=1)
    q1, q3 = np.percentile(di_train, [25.0, 75.0])
    whisker = float(q3 + 1.5 * (q3 - q1))
    mean_plus_two_sd = float(np.mean(di_train) + 2.0 * np.std(di_train, ddof=1))
    threshold = float(min(mean_plus_two_sd, whisker))
    return {"di_train": di_train, "di_query": di_query, "di_threshold": threshold,
            "in_aoa": di_query <= threshold}
def _finite_vector(values: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    _check(array.ndim == 1 and np.all(np.isfinite(array)), f"{name} must be a finite one-dimensional array")
    return array
def _conformal_quantile(scores: FloatArray, alpha: float) -> float:
    _check(0.0 < alpha < 1.0, "alpha must be between zero and one")
    _check(scores.size > 0, "conformal calibration requires at least one score")
    rank = int(np.ceil(round((scores.size + 1) * (1.0 - alpha), 12)))
    if rank > scores.size:
        return float("inf")
    return float(np.sort(scores)[rank - 1])
def block_aware_conformal_uq(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    fold_ids: ArrayLike,
    block_ids: ArrayLike,
    alpha: float = 0.10,
    scale_factors: ArrayLike | None = None,
    nested_oof_calib_preds: Mapping[int, ArrayLike] | None = None,
) -> ConformalResult:
    """Build block-excluded conformal intervals.

    When ``nested_oof_calib_preds`` is provided, each entry ``k`` must map held-out
    fold ``k`` to a full-length vector where every calibration row ``j`` (with
    ``folds[j] != k``) was predicted by an inner model excluding BOTH fold ``k`` and
    row ``j``'s own fold/block (true nested cross-fitting). Otherwise this operates as
    a heuristic cross-conformal approximation (exact only for fixed priors).
    """
    truth, pred = _finite_vector(y_true, "y_true"), _finite_vector(y_pred, "y_pred")
    folds_f, blocks_f = np.asarray(fold_ids, dtype=np.float64), np.asarray(block_ids, dtype=np.float64)
    _check(truth.size == pred.size and folds_f.ndim == 1 and blocks_f.ndim == 1
           and folds_f.size == truth.size and blocks_f.size == truth.size
           and np.all(np.isfinite(folds_f)) and np.all(np.isfinite(blocks_f))
           and np.all(folds_f == np.floor(folds_f)) and np.all(blocks_f == np.floor(blocks_f)),
           "conformal validation requires aligned finite integer fold and block ids")
    folds, blocks = folds_f.astype(np.int64), blocks_f.astype(np.int64)
    _check(np.unique(folds).size >= 2, "conformal validation requires at least two folds")
    scales = np.ones_like(truth) if scale_factors is None else _finite_vector(scale_factors, "scale_factors")
    _check(scales.size == truth.size and np.all(scales > 0.0),
           "scale_factors must be positive and aligned with observations")
    base_scores = np.abs(truth - pred) / scales
    lower, upper = np.empty_like(truth), np.empty_like(truth)
    for fold in np.unique(folds):
        held_out = folds == fold
        calibration = (folds != fold) & ~np.isin(blocks, np.unique(blocks[held_out]))
        _check(np.any(calibration), "each held-out fold requires independent calibration data")
        if nested_oof_calib_preds is not None:
            fold_key = int(fold)
            _check(fold_key in nested_oof_calib_preds, f"missing nested_oof_calib_preds for fold {fold_key}")
            cal_pred = _finite_vector(nested_oof_calib_preds[fold_key], "nested_oof_calib_preds")
            _check(cal_pred.size == truth.size, "nested_oof_calib_preds length mismatch")
            cal_scores = np.abs(truth[calibration] - cal_pred[calibration]) / scales[calibration]
        else:
            cal_scores = base_scores[calibration]
        radius = _conformal_quantile(cal_scores, alpha) * scales[held_out]
        lower[held_out], upper[held_out] = pred[held_out] - radius, pred[held_out] + radius
    width = upper - lower
    covered = (truth >= lower) & (truth <= upper)
    winkler = width + (2.0 / alpha) * (np.maximum(lower - truth, 0.0) + np.maximum(truth - upper, 0.0))
    return {"lower": lower, "upper": upper, "width": width, "covered": covered,
            "winkler_score": winkler, "mean_coverage": float(np.mean(covered)),
            "mean_width": float(np.mean(width)), "mean_winkler": float(np.mean(winkler))}
def naive_random_conformal_uq(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    alpha: float = 0.10,
    seed: int = 42,
) -> ConformalResult:
    """Build random five-fold conformal intervals for direct comparison."""
    truth, pred = _finite_vector(y_true, "y_true"), _finite_vector(y_pred, "y_pred")
    _check(truth.size == pred.size and truth.size >= 5,
           "random conformal validation requires at least five aligned observations")
    rng = np.random.default_rng(seed)
    fold_ids = np.empty(truth.size, dtype=np.int64)
    for fold, indices in enumerate(np.array_split(rng.permutation(truth.size), 5)):
        fold_ids[indices] = fold
    return block_aware_conformal_uq(truth, pred, fold_ids, fold_ids, alpha=alpha)
