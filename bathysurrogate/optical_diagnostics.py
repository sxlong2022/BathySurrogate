"""Full-spectrum Sentinel-2 SPM proxies, KSG CMI, and optical diagnostics for Stage B (E6)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, Mapping, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree
from scipy.special import digamma
from sklearn.linear_model import LinearRegression

FloatArray = NDArray[np.float64]
REQUIRED_BANDS: Final = ("B2", "B3", "B4", "B5", "B8A", "B11")


class OpticalDiagnosticsError(ValueError):
    """Raised when spectral inputs violate shape or positivity contracts."""


class CmiTestResult(TypedDict):
    """Result of a Frenzel-Pompe KSG conditional mutual information test."""

    cmi_nats: float
    null_mean: float
    null_p95: float
    p_value: float
    n_samples: int
    n_permutations: int


@dataclass(frozen=True)
class SpmProxySummary:
    """Domain-level turbidity and optically-deep-water summary."""

    odw_fraction_b5: float
    odw_fraction_b4: float
    median_b4_b3: float
    median_b8a_b3: float
    median_b5: float


def _as_positive_array(values: ArrayLike, name: str, floor: float = 1e-6) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise OpticalDiagnosticsError(f"Band {name} contains non-finite values")
    return np.maximum(arr, floor)


def compute_spm_proxies(bands: Mapping[str, ArrayLike]) -> dict[str, FloatArray]:
    """Compute standardized turbidity, SPM, and water-screening proxies."""
    missing = [b for b in REQUIRED_BANDS if b not in bands]
    if missing:
        raise OpticalDiagnosticsError(f"Missing required bands: {missing}")
    b2 = _as_positive_array(bands["B2"], "B2")
    b3 = _as_positive_array(bands["B3"], "B3")
    b4 = _as_positive_array(bands["B4"], "B4")
    b5 = _as_positive_array(bands["B5"], "B5")
    b8a = _as_positive_array(bands["B8A"], "B8A")
    b11 = _as_positive_array(bands["B11"], "B11")

    return {
        "B2": b2,
        "B3": b3,
        "B4": b4,
        "B5": b5,
        "B8A": b8a,
        "B11": b11,
        "B4_B3": b4 / b3,
        "B8A_B3": b8a / b3,
        "B4_B2": b4 / b2,
        "NDTI": (b4 - b3) / (b4 + b3),
        "NDWI": (b3 - b8a) / (b3 + b8a),
        "MNDWI": (b3 - b11) / (b3 + b11),
        "log_B2_B3": np.log(b2 / b3),
        "log_B3_B4": np.log(b3 / b4),
        "odw_b5_gt_003": (b5 > 0.03).astype(np.float64),
        "odw_b4_gt_003": (b4 > 0.03).astype(np.float64),
    }


def summarize_spm_proxies(bands: Mapping[str, ArrayLike]) -> SpmProxySummary:
    """Summarize ODW saturation and median SPM proxy values over valid pixels."""
    proxies = compute_spm_proxies(bands)
    return SpmProxySummary(
        odw_fraction_b5=float(np.mean(proxies["odw_b5_gt_003"])),
        odw_fraction_b4=float(np.mean(proxies["odw_b4_gt_003"])),
        median_b4_b3=float(np.median(proxies["B4_B3"])),
        median_b8a_b3=float(np.median(proxies["B8A_B3"])),
        median_b5=float(np.median(proxies["B5"])),
    )


def build_optical_feature_matrix(
    bands: Mapping[str, ArrayLike],
    feature_set: Literal["bg_2band", "red_nir_spm", "full_spectrum"],
) -> tuple[FloatArray, tuple[str, ...]]:
    """Build deterministic spectral feature matrix and matching column names."""
    proxies = compute_spm_proxies(bands)
    if feature_set == "bg_2band":
        names = ("B2", "B3", "log_B2_B3", "log_B2", "log_B3")
        cols = [proxies["B2"], proxies["B3"], proxies["log_B2_B3"], np.log(proxies["B2"]), np.log(proxies["B3"])]
        return np.column_stack(cols), names
    if feature_set == "red_nir_spm":
        names = ("B4", "B5", "B8A", "B11", "B4_B3", "B8A_B3", "NDTI", "NDWI", "MNDWI")
        cols = [proxies[n] for n in names]
        return np.column_stack(cols), names
    if feature_set == "full_spectrum":
        names = (
            "B2", "B3", "B4", "B5", "B8A", "B11",
            "log_B2_B3", "log_B3_B4", "B4_B3", "B8A_B3", "NDTI", "NDWI", "MNDWI",
        )
        cols = [proxies[n] for n in names]
        return np.column_stack(cols), names
    raise OpticalDiagnosticsError(f"Unsupported feature_set: {feature_set}")


def lyzenga_fit_predict(
    train_bands: Mapping[str, ArrayLike],
    train_y: ArrayLike,
    query_bands: Mapping[str, ArrayLike],
    band_keys: tuple[str, ...] = ("B2", "B3"),
) -> FloatArray:
    """In-fold Lyzenga log-linear bathymetric regression without leakage."""
    y = np.asarray(train_y, dtype=np.float64).ravel()
    x_tr = np.column_stack([np.log(_as_positive_array(train_bands[k], k)) for k in band_keys])
    x_qu = np.column_stack([np.log(_as_positive_array(query_bands[k], k)) for k in band_keys])
    model = LinearRegression().fit(x_tr, y)
    return np.asarray(model.predict(x_qu), dtype=np.float64)


def stumpf_fit_predict(
    train_bands: Mapping[str, ArrayLike],
    train_y: ArrayLike,
    query_bands: Mapping[str, ArrayLike],
    num_band: str = "B2",
    den_band: str = "B3",
    scale: float = 1000.0,
) -> FloatArray:
    """In-fold Stumpf log-ratio bathymetric regression without leakage."""
    y = np.asarray(train_y, dtype=np.float64).ravel()

    def _ratio(src: Mapping[str, ArrayLike]) -> FloatArray:
        num = np.log(np.maximum(scale * _as_positive_array(src[num_band], num_band), 1.0001))
        den = np.log(np.maximum(scale * _as_positive_array(src[den_band], den_band), 1.0001))
        return (num / den)[:, None]

    model = LinearRegression().fit(_ratio(train_bands), y)
    return np.asarray(model.predict(_ratio(query_bands)), dtype=np.float64)


def _zscore_2d(arr: ArrayLike, jitter_seed: int | None = None) -> FloatArray:
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    if mat.ndim != 2 or mat.shape[0] < 10 or not np.all(np.isfinite(mat)):
        raise OpticalDiagnosticsError("KSG estimator requires finite 2D arrays with >= 10 samples")
    mean = np.mean(mat, axis=0, keepdims=True)
    std = np.std(mat, axis=0, keepdims=True)
    scaled = np.divide(mat - mean, std, out=np.zeros_like(mat), where=std > 1e-12)
    if jitter_seed is not None:
        rng = np.random.default_rng(jitter_seed)
        scaled = scaled + rng.normal(0.0, 1e-10, size=scaled.shape)
    return scaled


def ksg_conditional_mi(
    z: ArrayLike,
    x: ArrayLike,
    g: ArrayLike,
    k: int = 5,
    jitter_seed: int = 42,
) -> float:
    """Estimate conditional mutual information I(Z; X | G) in nats via Frenzel-Pompe (2007)."""
    z_s = _zscore_2d(z, jitter_seed=jitter_seed)
    x_s = _zscore_2d(x, jitter_seed=jitter_seed + 1)
    g_s = _zscore_2d(g, jitter_seed=jitter_seed + 2)
    n = z_s.shape[0]
    if not (z_s.shape[0] == x_s.shape[0] == g_s.shape[0]):
        raise OpticalDiagnosticsError("z, x, and g must have identical sample counts")
    if k < 1 or k >= n:
        raise OpticalDiagnosticsError(f"k must satisfy 1 <= k < n ({n})")

    zxg = np.hstack((z_s, x_s, g_s))
    zg = np.hstack((z_s, g_s))
    xg = np.hstack((x_s, g_s))

    tree_joint = cKDTree(zxg)
    dists, _ = tree_joint.query(zxg, k=k + 1, p=np.inf)
    radii = np.maximum(dists[:, -1] - 1e-12, 1e-12)

    tree_zg = cKDTree(zg)
    tree_xg = cKDTree(xg)
    tree_g = cKDTree(g_s)

    n_zg = np.asarray(tree_zg.query_ball_point(zg, r=radii, p=np.inf, return_length=True), dtype=np.float64) - 1.0
    n_xg = np.asarray(tree_xg.query_ball_point(xg, r=radii, p=np.inf, return_length=True), dtype=np.float64) - 1.0
    n_g = np.asarray(tree_g.query_ball_point(g_s, r=radii, p=np.inf, return_length=True), dtype=np.float64) - 1.0

    cmi = float(digamma(k) - np.mean(digamma(np.maximum(n_zg, 0.0) + 1.0) + digamma(np.maximum(n_xg, 0.0) + 1.0) - digamma(np.maximum(n_g, 0.0) + 1.0)))
    return cmi


def cmi_permutation_test(
    z: ArrayLike,
    x: ArrayLike,
    g: ArrayLike,
    k: int = 5,
    n_permutations: int = 300,
    g_strata: int = 10,
    seed: int = 42,
) -> CmiTestResult:
    """Test I(Z; X | G) against a within-G-stratum conditional permutation null."""
    z_arr = np.asarray(z, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    g_raw = np.asarray(g, dtype=np.float64)
    g_2d = g_raw[:, None] if g_raw.ndim == 1 else g_raw
    observed = ksg_conditional_mi(z_arr, x_arr, g_2d, k=k, jitter_seed=seed)

    g_strat = g_2d[:, 0]
    quantiles = np.linspace(0.0, 1.0, max(2, g_strata) + 1)
    edges = np.unique(np.quantile(g_strat, quantiles))
    strata_ids = np.digitize(g_strat, edges[1:-1], right=True)
    strata_indices = [np.flatnonzero(strata_ids == sid) for sid in np.unique(strata_ids)]

    rng = np.random.default_rng(seed)
    null_vals = np.empty(n_permutations, dtype=np.float64)
    x_perm = np.array(x_arr, copy=True)
    for idx in range(n_permutations):
        for group in strata_indices:
            if group.size > 1:
                x_perm[group] = x_arr[rng.permutation(group)]
        null_vals[idx] = ksg_conditional_mi(z_arr, x_perm, g_2d, k=k, jitter_seed=seed + 100 + idx)

    p_val = float((1.0 + np.sum(null_vals >= observed)) / (n_permutations + 1.0))
    return {
        "cmi_nats": observed,
        "null_mean": float(np.mean(null_vals)),
        "null_p95": float(np.percentile(null_vals, 95.0)),
        "p_value": p_val,
        "n_samples": int(g_2d.shape[0]),
        "n_permutations": int(n_permutations),
    }
