#!/usr/bin/env python3
"""Compute conditional conformal coverage (AOA & slope strata) and 150 m UQ map."""
from __future__ import annotations

import csv
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import data_root, load_config, require_file, resolve_input, sample_native_gebco_points
from bathysurrogate.classic_models import ClassicModels
from bathysurrogate.geostatistics import coords_norm_to_utm_km, ordinary_kriging_predict, regression_kriging_predict
from bathysurrogate.spatial_diagnostics import (
    block_aware_conformal_uq,
    compute_aoa_dissimilarity,
    load_native_gebco_grid,
    sample_native_gebco_features,
)
from build_oof_predictions import block_id_of
from run_ecss_e2_e3_e5_geostats_uq import conformal_quantile, grad_norm_conformal


def main() -> int:
    cfg = load_config()
    domain, rf_cfg = cfg["domain"], dict(cfg["rf"])
    dmin, dmax = float(domain["depth_min"]), float(domain["depth_max"])
    w_km, h_km = float(domain["domain_width_km"]), float(domain["domain_height_km"])
    extent = tuple(float(v) for v in domain["extent"])
    west, south, east, north = extent

    folds_file = np.load(require_file(resolve_input(cfg, "spatial_folds")))
    coords, depths, fold_ids = folds_file["coordinates"], folds_file["depths"], folds_file["fold_ids"]
    blocks = np.array([block_id_of(c, int(domain["n_blocks_per_axis"])) for c in coords])
    utm = coords_norm_to_utm_km(coords, width_km=w_km, height_km=h_km)
    g_clip = np.clip(sample_native_gebco_points(cfg, coords), dmin, dmax)
    g_path = resolve_input(cfg, "gebco_nc")
    grid = load_native_gebco_grid(g_path, g_path.replace("gebco_2024_", "gebco_2024_tid_"), width_km=w_km, height_km=h_km, extent=extent)
    ns = sample_native_gebco_features(grid, coords, extent=extent)
    native = np.column_stack([
        ns["depth_clipped"], ns["depth_nearest"], ns["slope_m_per_m"],
        ns["laplacian"], ns["local_std_3x3"], ns["mixed_coast_flag"], coords,
    ])
    slopes = ns["slope_m_per_m"]
    classic = ClassicModels()

    def build_rf_x(query: np.ndarray, train: np.ndarray, self_query: bool) -> np.ndarray:
        nn = classic._nearest_features(coords[query], coords[train], depths[train], exclude_self=self_query)
        x = np.column_stack((native[query], nn))
        med = np.nanmedian(native[train], axis=0)
        med = np.concatenate((np.where(np.isfinite(med), med, 0.0), [0.0, 0.0]))
        return np.where(np.isfinite(x), x, med)

    # Exact E1 AOA mask (283/447 = 63.3% in-AOA)
    from run_ecss_e1_spatial_leakage import Split as E1Split, fit_predict as e1_fit_predict, load_data as e1_load_data
    e1_data = e1_load_data()
    in_aoa = np.zeros(depths.size, dtype=bool)
    for f in range(5):
        sp = E1Split(np.flatnonzero(e1_data.fold_ids != f), np.flatnonzero(e1_data.fold_ids == f))
        res_e1 = e1_fit_predict(e1_data, sp)
        w_e1 = res_e1["importances"]["rf_no_opt_native"] / res_e1["importances"]["rf_no_opt_native"].sum()
        in_aoa[sp.query] = compute_aoa_dissimilarity(res_e1["native_train"], res_e1["native_query"], w_e1)["in_aoa"]

    def fit_pred(model: str, tr: np.ndarray, qu: np.ndarray) -> np.ndarray:
        if model == "gebco_nc":
            return g_clip[qu]
        if model == "gebco_lin":
            return np.clip(LinearRegression().fit(g_clip[tr, None], depths[tr]).predict(g_clip[qu, None]), dmin, dmax)
        if model == "ok":
            return np.clip(ordinary_kriging_predict(utm[tr], depths[tr], utm[qu])[0], dmin, dmax)
        if model == "rk":
            return np.clip(regression_kriging_predict(utm[tr], g_clip[tr, None], depths[tr], utm[qu], g_clip[qu, None])[0], dmin, dmax)
        if model == "rf_no_opt_native":
            xtr, xqu = build_rf_x(tr, tr, True), build_rf_x(qu, tr, np.array_equal(tr, qu))
            return np.clip(RandomForestRegressor(**rf_cfg).fit(xtr, depths[tr]).predict(xqu), dmin, dmax)
        raise ValueError(model)

    q_edges = np.quantile(slopes, [0.0, 0.25, 0.50, 0.75, 1.0])
    strata = [("all", np.ones(depths.size, dtype=bool)), ("in_aoa", in_aoa), ("out_aoa", ~in_aoa)]
    for k in range(4):
        m_q = (slopes >= q_edges[k]) & (slopes <= q_edges[k + 1] if k == 3 else slopes < q_edges[k + 1])
        strata.append((f"slope_Q{k + 1}", m_q))

    cond_rows: list[dict[str, str | int | float]] = []
    alpha = 0.10
    rf_norm_radii = []
    for model in ("gebco_nc", "gebco_lin", "ok", "rk", "rf_no_opt_native"):
        oof = np.empty_like(depths)
        nested: dict[int, np.ndarray] | None = None if model == "gebco_nc" else {}
        spreds: dict[tuple[int, int], np.ndarray] | None = None if model == "gebco_nc" else {}
        tcache: dict[tuple[int, int, int], np.ndarray] = {}
        for f in range(5):
            tr, qu = np.flatnonzero(fold_ids != f), np.flatnonzero(fold_ids == f)
            oof[qu] = fit_pred(model, tr, qu)
            if nested is not None and spreds is not None:
                cal_p = oof.copy()
                for inn in range(5):
                    if inn != f:
                        itr, iqu = np.flatnonzero((fold_ids != f) & (fold_ids != inn)), np.flatnonzero(fold_ids == inn)
                        cal_p[iqu] = fit_pred(model, itr, iqu)
                        tp = oof.copy()
                        for sub in range(5):
                            if sub != f and sub != inn:
                                key = tuple(sorted((f, inn, sub)))
                                if key not in tcache:
                                    t3 = np.flatnonzero(~np.isin(fold_ids, key))
                                    q3 = np.flatnonzero(np.isin(fold_ids, key))
                                    tcache[key] = fit_pred(model, t3, q3)
                                q_sub = np.flatnonzero(fold_ids == sub)
                                q_mask = np.isin(np.flatnonzero(np.isin(fold_ids, key)), q_sub)
                                tp[q_sub] = tcache[key][q_mask]
                        spreds[(f, inn)] = tp
                nested[f] = cal_p

        r_blk = block_aware_conformal_uq(depths, oof, fold_ids, blocks, alpha=alpha, nested_oof_calib_preds=nested)
        r_grd = grad_norm_conformal(depths, oof, fold_ids, blocks, nested, slopes, alpha, spreds)
        if model == "rf_no_opt_native":
            # Collect per-fold calibrated normalized conformal quantile and scale for full-map UQ
            for f in range(5):
                held = fold_ids == f
                cal = (fold_ids != f) & ~np.isin(blocks, np.unique(blocks[held]))
                cal_p = nested[f]  # type: ignore[index]
                outer_tr = fold_ids != f
                cs = np.empty_like(depths)
                for inn in np.unique(fold_ids[outer_tr]):
                    ic = fold_ids == inn
                    itr = outer_tr & (fold_ids != inn) & ~np.isin(blocks, np.unique(blocks[ic]))
                    sp = spreds[(f, int(inn))]  # type: ignore[index]
                    inf = LinearRegression().fit(slopes[itr, None], np.abs(depths[itr] - sp[itr]))
                    cs[ic] = np.maximum(inf.intercept_ + inf.coef_[0] * slopes[ic], 0.5)
                rf_norm_radii.append(conformal_quantile(np.abs(depths[cal] - cal_p[cal]) / cs[cal], alpha))
            rf_oof = oof.copy()

        for mname, res in (("nested_block_conformal", r_blk), ("nested_grad_norm_conformal", r_grd)):
            for sname, mask in strata:
                cond_rows.append({
                    "model": model, "method": mname, "stratum": sname, "n": int(np.sum(mask)),
                    "coverage": f"{float(np.mean(res['covered'][mask])):.6f}",
                    "mean_width_m": f"{float(np.mean(res['width'][mask])):.6f}",
                    "mean_winkler": f"{float(np.mean(res['winkler_score'][mask])):.6f}",
                })

    out_dir = data_root() / "results" / "ecss_stage_a"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "e5_conformal_conditional_coverage.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["model", "method", "stratum", "n", "coverage", "mean_width_m", "mean_winkler"])
        w.writeheader()
        w.writerows(cond_rows)

    # Full-domain 150 m grid reconstruction + uncertainty width + AOA contour
    s2_grid = np.load(require_file(str(data_root() / "intermediate_results" / "ecss_stage_b" / "s2_l2a_multiband_grid.npz")))
    glat, glon = np.asarray(s2_grid["latitude"], float), np.asarray(s2_grid["longitude"], float)
    elev_grid = RegularGridInterpolator((grid.lat, grid.lon), grid.elev, method="linear", bounds_error=False, fill_value=np.nan)(
        np.column_stack([glat.ravel(), glon.ravel()])
    ).reshape(glat.shape)
    water = np.isfinite(elev_grid) & (elev_grid < 0.0)
    ny, nx = glat.shape
    g_coords = np.clip(np.column_stack(((north - glat.ravel()) / (north - south), (glon.ravel() - west) / (east - west))), 0.0, 1.0)
    g_ns = sample_native_gebco_features(grid, g_coords, extent=extent)
    g_native = np.column_stack([
        g_ns["depth_clipped"], g_ns["depth_nearest"], g_ns["slope_m_per_m"],
        g_ns["laplacian"], g_ns["local_std_3x3"], g_ns["mixed_coast_flag"], g_coords,
    ])
    g_nn = classic._nearest_features(g_coords, coords, depths, exclude_self=False)
    all_idx = np.arange(depths.size)
    x_all = build_rf_x(all_idx, all_idx, True)
    med_all = np.nanmedian(native, axis=0)
    med_all = np.concatenate((np.where(np.isfinite(med_all), med_all, 0.0), [0.0, 0.0]))
    x_grid = np.where(np.isfinite(np.column_stack((g_native, g_nn))), np.column_stack((g_native, g_nn)), med_all)

    # Full-data direct native-terrain RF reconstruction (matching conformal calibration model rf_no_opt_native)
    direct_rf = RandomForestRegressor(**rf_cfg).fit(x_all, depths)
    z_hat = np.clip(direct_rf.predict(x_grid), dmin, dmax).reshape(ny, nx)
    g_prior = g_ns["depth_clipped"].reshape(ny, nx)
    diff_map = np.where(water, z_hat - g_prior, np.nan)
    z_map = np.where(water, z_hat, np.nan)

    # Canonical E1 UTM-km AOA definition on the 150 m water grid
    from scipy.spatial.distance import cdist
    from run_ecss_e1_spatial_leakage import Split as E1MapSplit, fit_predict as e1_map_fit, nearest_features as e1_nn
    e1_full = e1_map_fit(e1_data, E1MapSplit(all_idx, all_idx))
    g_utm = coords_norm_to_utm_km(g_coords, width_km=w_km, height_km=h_km)
    g_nn_utm = e1_nn(cdist(g_utm, e1_data.utm_km), e1_data.depths)
    e1_grid_raw = np.column_stack((g_native[:, :6], g_coords, g_nn_utm))
    e1_imp = SimpleImputer(strategy="median").fit(np.column_stack((e1_data.terrain, e1_data.coords, e1_nn(e1_data.distances_km, e1_data.depths, True))))
    e1_grid_x = e1_imp.transform(e1_grid_raw)
    w_e1_full = e1_full["importances"]["rf_no_opt_native"] / e1_full["importances"]["rf_no_opt_native"].sum()
    aoa_grid = compute_aoa_dissimilarity(e1_full["native_train"], e1_grid_x[water.ravel()], w_e1_full)
    in_aoa_grid = np.zeros(ny * nx, dtype=bool)
    in_aoa_grid[water.ravel()] = aoa_grid["in_aoa"]
    in_aoa_grid = in_aoa_grid.reshape(ny, nx)

    # Full-domain 90% slope-normalized interval width (mean calibrated quantile * full-OOF scale fit)
    full_scale_fit = LinearRegression().fit(slopes[:, None], np.abs(depths - rf_oof))
    q_mean = float(np.mean(rf_norm_radii))
    grid_scale = np.maximum(full_scale_fit.intercept_ + full_scale_fit.coef_[0] * g_ns["slope_m_per_m"], 0.5)
    width_map = np.where(water, (2.0 * q_mean * grid_scale).reshape(ny, nx), np.nan)

    npz_path = out_dir / "e5_bathymetry_uncertainty_map.npz"
    np.savez_compressed(
        npz_path, lat=glat, lon=glon, water=water, depth_hat=z_map, gebco_prior=np.where(water, g_prior, np.nan),
        residual_beyond_gebco=diff_map, width_90_m=width_map, in_aoa=in_aoa_grid,
        q_norm_mean=np.array(q_mean), scale_intercept=np.array(full_scale_fit.intercept_), scale_slope=np.array(full_scale_fit.coef_[0]),
    )
    print(f"[OK] Saved {csv_path} ({len(cond_rows)} rows) and {npz_path} (in-AOA grid={100*in_aoa_grid[water].mean():.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
