"""Leakage-free geostatistical and calibration models for Stage A experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Final, Literal

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist, pdist
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.preprocessing import SplineTransformer

_EPS: Final = 1e-12
VariogramFunction = Callable[[np.ndarray, float, float, float], np.ndarray]


class GeostatisticsError(ValueError):
    """Invalid geostatistical input or failed numerical fit."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)  # noqa: SLOTS_OK - Python 3.9 support
class VariogramModel:
    """Fitted exponential or spherical semivariogram parameters."""

    model_type: Literal["exponential", "spherical"]
    nugget: float
    partial_sill: float
    range_km: float
    nugget_ratio: float
    wls_sse: float


def _coords(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1] != 2 or not np.all(np.isfinite(array)):
        raise GeostatisticsError(f"{name} must be a finite (n, 2) array")
    return array


def _vector(value: np.ndarray, name: str, length: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=float).ravel()
    if length is not None and array.size != length:
        raise GeostatisticsError(f"{name} must contain {length} values")
    if not np.all(np.isfinite(array)):
        raise GeostatisticsError(f"{name} must contain only finite values")
    return array


def _matrix(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2 or not np.all(np.isfinite(array)):
        raise GeostatisticsError(f"{name} must be a finite feature matrix")
    return array


def coords_norm_to_utm_km(
    coords_norm: np.ndarray, width_km: float = 23.948, height_km: float = 19.956
) -> np.ndarray:
    """Convert normalized [row, column] coordinates to [x_km, y_km]."""
    coords = _coords(coords_norm, "coords_norm")
    if not np.isfinite(width_km) or not np.isfinite(height_km) or width_km <= 0.0 or height_km <= 0.0:
        raise GeostatisticsError("width_km and height_km must be finite and positive")
    return np.column_stack((coords[:, 1] * width_km, coords[:, 0] * height_km))


def empirical_semivariogram(
    coords_km: np.ndarray, values: np.ndarray, max_lag_km: float = 12.0, n_lags: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return lag centers, mean semivariances, and pair counts per bin."""
    coords = _coords(coords_km, "coords_km")
    samples = _vector(values, "values", coords.shape[0])
    if not np.isfinite(max_lag_km) or max_lag_km <= 0.0 or n_lags < 1:
        raise GeostatisticsError("max_lag_km must be finite and positive and n_lags must be >= 1")
    edges = np.linspace(0.0, max_lag_km, n_lags + 1)
    lags = 0.5 * (edges[:-1] + edges[1:])
    if coords.shape[0] < 2:
        return lags, np.full(n_lags, np.nan), np.zeros(n_lags, dtype=int)
    distances = pdist(coords)
    semivariance = 0.5 * pdist(samples[:, None], metric="sqeuclidean")
    valid = (distances > _EPS) & (distances <= max_lag_km)
    counts = np.histogram(distances[valid], bins=edges)[0]
    sums = np.histogram(distances[valid], bins=edges, weights=semivariance[valid])[0]
    gamma = np.divide(sums, counts, out=np.full(n_lags, np.nan), where=counts > 0)
    return lags, gamma, counts


def _exponential(
lags: np.ndarray, nugget: float, partial_sill: float, range_km: float
) -> np.ndarray:
    return nugget + partial_sill * (-np.expm1(-3.0 * lags / range_km))


def _spherical(
lags: np.ndarray, nugget: float, partial_sill: float, range_km: float
) -> np.ndarray:
    ratio = np.minimum(lags / range_km, 1.0)
    return nugget + partial_sill * (1.5 * ratio - 0.5 * ratio**3)


_VARIOGRAM_FUNCTIONS: Final[dict[str, VariogramFunction]] = {
    "exponential": _exponential,
    "spherical": _spherical,
}


def _semivariogram(lags: np.ndarray, vario: VariogramModel) -> np.ndarray:
    if vario.range_km <= 0.0 or vario.nugget < 0.0 or vario.partial_sill < 0.0:
        raise GeostatisticsError("variogram parameters must be non-negative with positive range")
    try:
        function = _VARIOGRAM_FUNCTIONS[vario.model_type]
    except KeyError as exc:
        raise GeostatisticsError(f"unsupported variogram model: {vario.model_type}") from exc
    lag_array = np.asarray(lags, dtype=float)
    values = function(lag_array, vario.nugget, vario.partial_sill, vario.range_km)
    return np.where(lag_array <= _EPS, 0.0, values)


def fit_variogram_wls(
    coords_km: np.ndarray, values: np.ndarray, max_lag_km: float = 12.0, n_lags: int = 12,
) -> VariogramModel:
    """Fit both variogram families by count-weighted least squares."""
    coords = _coords(coords_km, "coords_km")
    samples = _vector(values, "values", coords.shape[0])
    lags, gamma, counts = empirical_semivariogram(coords, samples, max_lag_km, n_lags)
    valid = np.isfinite(gamma) & (counts > 0)
    variance = float(np.var(samples, ddof=1)) if samples.size > 1 else 0.0
    if not np.any(valid):
        return VariogramModel("spherical", 0.0, max(variance, 0.0), max_lag_km, 0.0, 0.0)
    lags, gamma, counts = lags[valid], gamma[valid], counts[valid]
    if variance <= _EPS:
        sill = max(variance, 0.0)
        predicted = _spherical(lags, 0.0, sill, max_lag_km)
        sse = float(np.sum(counts * (predicted - gamma) ** 2))
        return VariogramModel("spherical", 0.0, sill, max_lag_km, 0.0, sse)
    if lags.size < 3:
        sill = max(variance, float(np.max(gamma)))
        predicted = _spherical(lags, 0.0, sill, max_lag_km)
        sse = float(np.sum(counts * (predicted - gamma) ** 2))
        return VariogramModel("spherical", 0.0, sill, max_lag_km, 0.0, sse)
    upper = max(2.0 * variance, 2.0 * float(np.max(gamma)), _EPS)
    initial = np.array([0.05 * upper, 0.95 * upper, 0.5 * max_lag_km])
    lower = np.array([0.0, 0.0, 1e-6])
    bounds = (lower, np.array([upper, upper, 10.0 * max_lag_km]))
    weights = np.sqrt(counts)
    candidates: list[VariogramModel] = []
    for model_type in ("exponential", "spherical"):
        function = _VARIOGRAM_FUNCTIONS[model_type]

        def residual(params: np.ndarray) -> np.ndarray:
            return weights * (function(lags, *params) - gamma)

        result = least_squares(residual, initial, bounds=bounds, max_nfev=3000)
        if not result.success or not np.all(np.isfinite(result.x)):
            raise GeostatisticsError(f"{model_type} variogram fit failed: {result.message}")
        nugget, sill, range_km = (float(value) for value in result.x)
        total_sill = nugget + sill
        ratio = nugget / total_sill if total_sill > _EPS else 0.0
        candidates.append(
            VariogramModel(model_type, nugget, sill, range_km, ratio, float(np.sum(result.fun**2)))
        )
    return min(candidates, key=lambda model: model.wls_sse)


def effective_sample_size(coords_km: np.ndarray, vario: VariogramModel) -> float:
    """Return the correlation-adjusted effective sample size."""
    coords = _coords(coords_km, "coords_km")
    if coords.shape[0] == 0:
        raise GeostatisticsError("at least one coordinate is required")
    count = coords.shape[0]
    total_sill = vario.nugget + vario.partial_sill
    if total_sill <= _EPS:
        return float(count)
    correlation = np.maximum(1.0 - _semivariogram(cdist(coords, coords), vario) / total_sill, 0.0)
    np.fill_diagonal(correlation, 1.0)
    return float(np.clip(count**2 / np.sum(correlation), 1.0, float(count)))


def ordinary_kriging_predict(
    train_km: np.ndarray, train_y: np.ndarray, query_km: np.ndarray,
    vario: VariogramModel | None = None, nugget_jitter: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict with ordinary kriging and return kriging variances."""
    train = _coords(train_km, "train_km")
    query = _coords(query_km, "query_km")
    samples = _vector(train_y, "train_y", train.shape[0])
    if train.shape[0] == 0 or not np.isfinite(nugget_jitter) or nugget_jitter < 0.0:
        raise GeostatisticsError("training data must be non-empty and jitter finite and non-negative")
    if vario is None:
        vario = fit_variogram_wls(train, samples)
    if query.shape[0] == 0:
        return np.empty(0), np.empty(0)
    count = train.shape[0]
    total_sill = vario.nugget + vario.partial_sill
    train_gamma = _semivariogram(cdist(train, train), vario)
    np.fill_diagonal(train_gamma, 0.0)
    train_cov = total_sill - train_gamma
    train_cov.flat[:: count + 1] += nugget_jitter
    query_cov = total_sill - _semivariogram(cdist(query, train), vario)
    c_scale = max(total_sill, float(np.median(np.abs(train_cov))), 1.0)
    system = np.zeros((count + 1, count + 1))
    system[:count, :count] = train_cov
    system[:count, count] = c_scale
    system[count, :count] = c_scale
    rhs = np.vstack((query_cov.T, np.full((1, query.shape[0]), c_scale)))
    try:
        if np.linalg.cond(system) > 1e12:
            raise np.linalg.LinAlgError("ill-conditioned kriging system")
        solution = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        solution = np.linalg.lstsq(system, rhs, rcond=None)[0]
    weights = solution[:count]
    mean = weights.T @ samples
    variance = total_sill - np.sum(weights * query_cov.T, axis=0) - solution[count] * c_scale
    return mean, np.maximum(variance, 0.0)


def regression_kriging_predict(
    train_km: np.ndarray,
    train_x: np.ndarray,
    train_y: np.ndarray,
    query_km: np.ndarray,
    query_x: np.ndarray,
    vario: VariogramModel | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit linear drift and residual variogram on training data only."""
    train = _coords(train_km, "train_km")
    query = _coords(query_km, "query_km")
    features = _matrix(train_x, "train_x")
    query_features = _matrix(query_x, "query_x")
    samples = _vector(train_y, "train_y", train.shape[0])
    if features.shape[0] != train.shape[0] or query_features.shape[0] != query.shape[0]:
        raise GeostatisticsError("feature and coordinate row counts must match")
    drift = LinearRegression().fit(features, samples)
    residual = samples - drift.predict(features)
    if vario is None:
        vario = fit_variogram_wls(train, residual)
    residual_mean, variance = ordinary_kriging_predict(train, residual, query, vario)
    return drift.predict(query_features) + residual_mean, variance


def universal_kriging_predict(
    train_km: np.ndarray,
    train_g: np.ndarray,
    train_y: np.ndarray,
    query_km: np.ndarray,
    query_g: np.ndarray,
    nugget_jitter: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the joint Universal Kriging system with drift [1, g, y_km, x_km]."""
    train = _coords(train_km, "train_km")
    query = _coords(query_km, "query_km")
    train_values = _vector(train_g, "train_g", train.shape[0])
    query_values = _vector(query_g, "query_g", query.shape[0])
    samples = _vector(train_y, "train_y", train.shape[0])
    if train.shape[0] < 4 or not np.isfinite(nugget_jitter) or nugget_jitter < 0.0:
        raise GeostatisticsError("universal kriging requires >= 4 points and finite non-negative jitter")
    if query.shape[0] == 0:
        return np.empty(0), np.empty(0)
    raw_tr = np.column_stack((train_values, train[:, 1], train[:, 0]))
    raw_q = np.column_stack((query_values, query[:, 1], query[:, 0]))
    mean_tr = np.mean(raw_tr, axis=0)
    std_tr = np.where(np.std(raw_tr, axis=0) > _EPS, np.std(raw_tr, axis=0), 1.0)
    f_tr = np.column_stack((np.ones(train.shape[0]), (raw_tr - mean_tr) / std_tr))
    f_q = np.column_stack((np.ones(query.shape[0]), (raw_q - mean_tr) / std_tr))
    if np.linalg.matrix_rank(f_tr) < f_tr.shape[1]:
        raise GeostatisticsError("universal kriging drift design matrix is rank-deficient")
    drift = LinearRegression().fit(f_tr[:, 1:], samples)
    vario = fit_variogram_wls(train, samples - drift.predict(f_tr[:, 1:]))
    count = train.shape[0]
    total_sill = vario.nugget + vario.partial_sill
    train_gamma = _semivariogram(cdist(train, train), vario)
    np.fill_diagonal(train_gamma, 0.0)
    train_cov = total_sill - train_gamma
    train_cov.flat[:: count + 1] += nugget_jitter
    query_cov = total_sill - _semivariogram(cdist(query, train), vario)
    f_scale = max(total_sill, float(np.median(np.abs(train_cov))), 1.0)
    n_drift = f_tr.shape[1]
    system = np.zeros((count + n_drift, count + n_drift))
    system[:count, :count] = train_cov
    system[:count, count:] = f_tr * f_scale
    system[count:, :count] = (f_tr * f_scale).T
    rhs = np.vstack((query_cov.T, (f_q * f_scale).T))
    try:
        if np.linalg.cond(system) > 1e12:
            raise np.linalg.LinAlgError("ill-conditioned universal kriging system")
        solution = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        solution = np.linalg.lstsq(system, rhs, rcond=None)[0]
    weights = solution[:count]
    lam = solution[count:] * f_scale
    mean = weights.T @ samples
    variance = total_sill - np.sum(weights * query_cov.T, axis=0) - np.sum(lam * f_q.T, axis=0)
    return mean, np.maximum(variance, 0.0)

def gam_spline_predict(
    train_km: np.ndarray,
    train_g: np.ndarray,
    train_y: np.ndarray,
    query_km: np.ndarray,
    query_g: np.ndarray,
) -> np.ndarray:
    """Fit additive spline features with training-only RidgeCV."""
    train = _coords(train_km, "train_km")
    query = _coords(query_km, "query_km")
    train_values = _vector(train_g, "train_g", train.shape[0])
    query_values = _vector(query_g, "query_g", query.shape[0])
    samples = _vector(train_y, "train_y", train.shape[0])
    spline = SplineTransformer(n_knots=5, degree=3, include_bias=False, extrapolation="linear")
    train_basis = spline.fit_transform(np.column_stack((train_values, train)))
    query_basis = spline.transform(np.column_stack((query_values, query)))
    model = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(train_basis, samples)
    return model.predict(query_basis)


def isotonic_predict(
    train_g: np.ndarray, train_y: np.ndarray, query_g: np.ndarray
) -> np.ndarray:
    train_values = _vector(train_g, "train_g")
    samples = _vector(train_y, "train_y", train_values.size)
    query_values = _vector(query_g, "query_g")
    return IsotonicRegression(out_of_bounds="clip").fit(train_values, samples).predict(query_values)


def log_depth_predict(
    train_g: np.ndarray, train_y: np.ndarray, query_g: np.ndarray
) -> np.ndarray:
    train_values = _vector(train_g, "train_g")
    samples = _vector(train_y, "train_y", train_values.size)
    query_values = _vector(query_g, "query_g")
    if np.any(train_values < 0.0) or np.any(samples < 0.0) or np.any(query_values < 0.0):
        raise GeostatisticsError("log-depth calibration requires non-negative values")
    model = LinearRegression().fit(np.log1p(train_values).reshape(-1, 1), np.log1p(samples))
    pred = np.expm1(model.predict(np.log1p(query_values).reshape(-1, 1)))
    return np.maximum(pred, 0.0)
