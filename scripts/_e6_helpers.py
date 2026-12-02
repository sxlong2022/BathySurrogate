"""Shared model-fitting, permutation-importance, and inference helpers for Stage B (E6)."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

from _common import calc_metrics


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    """Write dictionary rows to a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Apply Holm-Bonferroni step-down multiplicity correction."""
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = np.maximum.accumulate((ranked.size - np.arange(ranked.size)) * ranked)
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def nearest_features(
    utm_km: np.ndarray,
    train_idx: np.ndarray,
    query_idx: np.ndarray,
    train_depths: np.ndarray,
    exclude_self: bool,
) -> np.ndarray:
    """Compute metric nearest-neighbor distance (km) and depth without self-leakage."""
    dmat = np.linalg.norm(utm_km[query_idx, None, :] - utm_km[None, train_idx, :], axis=2)
    if exclude_self:
        np.fill_diagonal(dmat, np.inf)
    nn = np.argmin(dmat, axis=1)
    return np.column_stack((dmat[np.arange(nn.size), nn], train_depths[nn]))


def run_oof_rf(
    x_all: np.ndarray | None,
    depths: np.ndarray,
    fold_ids: np.ndarray,
    utm_km: np.ndarray,
    coords: np.ndarray,
    terrain: np.ndarray | None = None,
    residual_mode: bool = False,
    gebco_clipped: np.ndarray | None = None,
    rf_params: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[tuple[np.ndarray, RandomForestRegressor, SimpleImputer, np.ndarray, np.ndarray]]]:
    """Run strict 5-fold spatially blocked OOF RF, returning predictions and fold artifacts."""
    params: dict[str, Any] = dict(n_estimators=500, max_depth=25, max_features="sqrt", random_state=42, n_jobs=4)
    if rf_params:
        for key in ("n_estimators", "max_depth", "max_features", "random_state"):
            if key in rf_params:
                params[key] = rf_params[key]
        params["n_jobs"] = 4

    oof = np.empty_like(depths)
    fold_models = []
    for fold in np.unique(fold_ids):
        tr = np.flatnonzero(fold_ids != fold)
        qu = np.flatnonzero(fold_ids == fold)
        parts_tr, parts_qu = [], []
        if terrain is not None:
            nn_tr = nearest_features(utm_km, tr, tr, depths[tr], exclude_self=True)
            nn_qu = nearest_features(utm_km, tr, qu, depths[tr], exclude_self=False)
            parts_tr.extend([terrain[tr], coords[tr], nn_tr])
            parts_qu.extend([terrain[qu], coords[qu], nn_qu])
        if x_all is not None:
            parts_tr.append(x_all[tr])
            parts_qu.append(x_all[qu])
        raw_tr = np.column_stack(parts_tr)
        raw_qu = np.column_stack(parts_qu)
        imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(raw_tr)
        x_tr, x_qu = imp.transform(raw_tr), imp.transform(raw_qu)

        if residual_mode:
            if gebco_clipped is None:
                raise ValueError("gebco_clipped is required when residual_mode=True")
            lin = LinearRegression().fit(gebco_clipped[tr, None], depths[tr])
            y_tr = depths[tr] - lin.predict(gebco_clipped[tr, None])
            base_qu = lin.predict(gebco_clipped[qu, None])
        else:
            y_tr = depths[tr]
            base_qu = np.zeros(qu.size, dtype=np.float64)

        rf = RandomForestRegressor(**params).fit(x_tr, y_tr)
        oof[qu] = base_qu + rf.predict(x_qu)
        fold_models.append((qu, rf, imp, x_qu, base_qu))
    return oof, fold_models


def compute_blocked_pi(
    fold_models: list[tuple[np.ndarray, RandomForestRegressor, SimpleImputer, np.ndarray, np.ndarray]],
    depths: np.ndarray,
    feature_names: list[str],
    groups: dict[str, list[int]],
    n_repeats: int = 30,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute within-held-out-fold blocked permutation importance."""
    if fold_models and len(feature_names) != fold_models[0][3].shape[1]:
        raise ValueError(f"feature_names ({len(feature_names)}) != feature matrix width ({fold_models[0][3].shape[1]})")
    rng = np.random.default_rng(seed)
    base_pred = np.empty_like(depths)
    for qu, rf, _, x_qu, base_qu in fold_models:
        base_pred[qu] = base_qu + rf.predict(x_qu)
    base_m = calc_metrics(depths, base_pred)

    def _eval(cols: list[int], scope: str, label: str) -> dict[str, Any]:
        perm_preds = np.empty((n_repeats, depths.size), dtype=np.float64)
        for qu, rf, _, x_qu, base_qu in fold_models:
            batch = np.empty((n_repeats, qu.size, x_qu.shape[1]), dtype=np.float64)
            for rep in range(n_repeats):
                xp = x_qu.copy()
                perm = rng.permutation(qu.size)
                xp[:, cols] = xp[perm][:, cols]
                batch[rep] = xp
            preds_flat = rf.predict(batch.reshape(-1, x_qu.shape[1])).reshape(n_repeats, qu.size)
            perm_preds[:, qu] = base_qu[None, :] + preds_flat
        d_mae, d_r2 = [], []
        for rep in range(n_repeats):
            m = calc_metrics(depths, perm_preds[rep])
            d_mae.append(m["mae"] - base_m["mae"])
            d_r2.append(base_m["r2"] - m["r2"])
        return {
            "scope": scope, "name": label,
            "delta_mae_mean": f"{np.mean(d_mae):.6f}", "delta_mae_std": f"{np.std(d_mae, ddof=1):.6f}",
            "delta_r2_mean": f"{np.mean(d_r2):.6f}", "delta_r2_std": f"{np.std(d_r2, ddof=1):.6f}",
        }

    feat_rows = [_eval([idx], "feature", fname) for idx, fname in enumerate(feature_names)]
    grp_rows = [_eval(cols, "group", gname) for gname, cols in groups.items()]
    return feat_rows, grp_rows
