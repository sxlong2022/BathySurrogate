#!/usr/bin/env python3
"""Run ECSS Stage B (E6): full-spectrum Sentinel-2 SPM proxies & negative-transfer diagnostics."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import importlib.util
import sys
import time
from pathlib import Path
from typing import Any, Final

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import spearmanr, wilcoxon

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parent
sys.path[:0] = [str(SCRIPT_DIR), str(CODE_ROOT)]

from _common import bootstrap_mean_ci, calc_metrics, data_root, load_config, require_file, resolve_input  # noqa: E402
from _e6_helpers import compute_blocked_pi, holm_adjust, run_oof_rf, write_csv  # noqa: E402
from build_oof_predictions import block_id_of  # noqa: E402


def _load_local(name: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"local_{name}", CODE_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_OPT = _load_local("optical_diagnostics", "bathysurrogate/optical_diagnostics.py")
_GEO = _load_local("geostatistics", "bathysurrogate/geostatistics.py")
_SPA = _load_local("spatial_diagnostics", "bathysurrogate/spatial_diagnostics.py")

TERRAIN_KEYS: Final = ("depth_clipped", "depth_nearest", "slope_m_per_m", "laplacian", "local_std_3x3", "mixed_coast_flag")
COMPOSITES: Final = ("2018_2023_med", "2018_2023_p10", "2018_2023_clear", "2023_med", "2023_p10")
DEPTH_BINS: Final = (("0-2", 0.0, 2.0), ("2-5", 2.0, 5.0), ("5-10", 5.0, 10.0), ("10-20", 10.0, 20.0), ("20-40", 20.0, 40.0), (">40", 40.0, 999.0))
BANDS: Final = ("B2", "B3", "B4", "B5", "B8A", "B11")


def extract_composite_bands(pts: Any, prefix: str) -> dict[str, np.ndarray]:
    return {b: np.asarray(pts[f"{prefix}_{b}"], dtype=np.float64) for b in BANDS}


def main() -> int:
    t0 = time.time()
    config = load_config()
    domain = config["domain"]
    width_km, height_km = float(domain["domain_width_km"]), float(domain["domain_height_km"])
    extent = tuple(float(v) for v in domain["extent"])
    rf_cfg = dict(config["rf"])

    folds = np.load(require_file(resolve_input(config, "spatial_folds")))
    coords = np.asarray(folds["coordinates"], dtype=np.float64)
    depths = np.asarray(folds["depths"], dtype=np.float64)
    fold_ids = np.asarray(folds["fold_ids"], dtype=int)
    blocks = np.array([block_id_of(c, int(domain["n_blocks_per_axis"])) for c in coords])
    utm_km = _GEO.coords_norm_to_utm_km(coords, width_km=width_km, height_km=height_km)

    gebco_path = resolve_input(config, "gebco_nc")
    grid = _SPA.load_native_gebco_grid(gebco_path, gebco_path.replace("gebco_2024_", "gebco_2024_tid_"),
                                       width_km=width_km, height_km=height_km, extent=extent)
    native = _SPA.sample_native_gebco_features(grid, coords, extent=extent)
    terrain = np.column_stack([native[k] for k in TERRAIN_KEYS])
    g_clip = np.asarray(native["depth_clipped"], dtype=np.float64)

    pts = np.load(require_file(str(data_root() / "intermediate_results" / "ecss_stage_b" / "s2_l2a_multiband_points.npz")))
    if not (np.allclose(pts["coordinates"], coords, rtol=0.0, atol=1e-6) and np.allclose(pts["depths"], depths, rtol=0.0, atol=1e-4)):
        raise RuntimeError("Cached GEE point extract does not match canonical spatial_folds.npz; rerun with --force")
    s2_grid = np.load(require_file(str(data_root() / "intermediate_results" / "ecss_stage_b" / "s2_l2a_multiband_grid.npz")))
    out_dir = data_root() / "results" / "ecss_stage_b"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _valid_mask(bands_dict: dict[str, np.ndarray]) -> np.ndarray:
        mask = np.ones(depths.size, dtype=bool)
        for vals in bands_dict.values():
            mask &= np.isfinite(vals) & (vals > 0.0)
        return mask

    # 1. Domain & sounding SPM / ODW summary
    glat, glon = np.asarray(s2_grid["latitude"], float), np.asarray(s2_grid["longitude"], float)
    elev_grid = RegularGridInterpolator((grid.lat, grid.lon), grid.elev, method="linear", bounds_error=False, fill_value=np.nan)(
        np.column_stack([glat.ravel(), glon.ravel()])
    ).reshape(glat.shape)
    water_mask = np.isfinite(elev_grid) & (elev_grid < 0.0)
    spm_rows: list[dict[str, Any]] = []
    for comp in COMPOSITES:
        b_pt = extract_composite_bands(pts, comp)
        v_pt = _valid_mask(b_pt)
        s_pt = _OPT.summarize_spm_proxies({b: v[v_pt] for b, v in b_pt.items()})
        spm_rows.append({"composite": comp, "domain_scope": "soundings_n447", "n_valid": int(np.sum(v_pt)),
                         "odw_frac_b5_gt_003": f"{s_pt.odw_fraction_b5:.6f}", "odw_frac_b4_gt_003": f"{s_pt.odw_fraction_b4:.6f}",
                         "median_b4_b3": f"{s_pt.median_b4_b3:.6f}", "median_b8a_b3": f"{s_pt.median_b8a_b3:.6f}", "median_b5": f"{s_pt.median_b5:.6f}"})
        if comp.startswith("2018_2023_"):
            valid_g = water_mask.copy()
            for b in BANDS:
                valid_g &= np.isfinite(s2_grid[f"{comp}_{b}"]) & (s2_grid[f"{comp}_{b}"] > 0.0)
            s_gr = _OPT.summarize_spm_proxies({b: np.asarray(s2_grid[f"{comp}_{b}"][valid_g], float) for b in BANDS})
            spm_rows.append({"composite": comp, "domain_scope": "water_grid_150m", "n_valid": int(np.sum(valid_g)),
                             "odw_frac_b5_gt_003": f"{s_gr.odw_fraction_b5:.6f}", "odw_frac_b4_gt_003": f"{s_gr.odw_fraction_b4:.6f}",
                             "median_b4_b3": f"{s_gr.median_b4_b3:.6f}", "median_b8a_b3": f"{s_gr.median_b8a_b3:.6f}", "median_b5": f"{s_gr.median_b5:.6f}"})
    write_csv(out_dir / "e6_domain_spm_summary.csv",
              ["composite", "domain_scope", "n_valid", "odw_frac_b5_gt_003", "odw_frac_b4_gt_003", "median_b4_b3", "median_b8a_b3", "median_b5"],
              spm_rows)
    print(f"[E6 1/6] SPM domain summary written ({time.time() - t0:.1f}s)", flush=True)

    # 2. OOF Benchmarks & Blocked Permutation Importance
    preds: dict[str, np.ndarray] = {}
    bench_meta: dict[str, tuple[str, str, int]] = {}
    preds["rf_no_opt_native"], _ = run_oof_rf(None, depths, fold_ids, utm_km, coords, terrain=terrain, rf_params=rf_cfg)
    bench_meta["rf_no_opt_native"] = ("none", "prior_terrain_nn", 10)
    preds["res_rf_no_opt_native"], _ = run_oof_rf(None, depths, fold_ids, utm_km, coords, terrain=terrain, residual_mode=True, gebco_clipped=g_clip, rf_params=rf_cfg)
    bench_meta["res_rf_no_opt_native"] = ("none", "residual_prior_terrain_nn", 10)

    pi_rows: list[dict[str, Any]] = []
    for comp in COMPOSITES:
        b_all = extract_composite_bands(pts, comp)
        v_all = _valid_mask(b_all)
        for mname, fn in (
            (f"lyzenga_bg_{comp}", lambda tr, qu, b=b_all: _OPT.lyzenga_fit_predict({k: b[k][tr] for k in ("B2", "B3")}, depths[tr], {k: b[k][qu] for k in ("B2", "B3")})),
            (f"stumpf_bg_{comp}", lambda tr, qu, b=b_all: _OPT.stumpf_fit_predict({k: b[k][tr] for k in ("B2", "B3")}, depths[tr], {k: b[k][qu] for k in ("B2", "B3")}, "B2", "B3")),
            (f"stumpf_gr_{comp}", lambda tr, qu, b=b_all: _OPT.stumpf_fit_predict({k: b[k][tr] for k in ("B3", "B4")}, depths[tr], {k: b[k][qu] for k in ("B3", "B4")}, "B3", "B4")),
        ):
            p_arr = np.empty_like(depths)
            for fold in np.unique(fold_ids):
                tr_raw, qu_raw = np.flatnonzero(fold_ids != fold), np.flatnonzero(fold_ids == fold)
                tr, qu_v, qu_bad = tr_raw[v_all[tr_raw]], qu_raw[v_all[qu_raw]], qu_raw[~v_all[qu_raw]]
                fill_val = float(np.median(depths[tr if tr.size > 0 else tr_raw]))
                if tr.size == 0:
                    p_arr[qu_raw] = fill_val
                else:
                    if qu_v.size > 0:
                        p_arr[qu_v] = fn(tr, qu_v)
                    if qu_bad.size > 0:
                        p_arr[qu_bad] = fill_val
            n_feat = 1 if mname.startswith("stumpf_") else 2
            preds[mname], bench_meta[mname] = p_arr, (comp, "optical_only_classical", n_feat)

        for fset in ("bg_2band", "red_nir_spm", "full_spectrum"):
            x_valid, opt_names = _OPT.build_optical_feature_matrix({b: v[v_all] for b, v in b_all.items()}, fset)
            x_opt = np.full((depths.size, len(opt_names)), np.nan, dtype=np.float64)
            x_opt[v_all] = x_valid
            if fset in ("bg_2band", "full_spectrum"):
                p_opt, _ = run_oof_rf(x_opt, depths, fold_ids, utm_km, coords, terrain=None, rf_params=rf_cfg)
                preds[f"rf_opt_{fset}_{comp}"], bench_meta[f"rf_opt_{fset}_{comp}"] = p_opt, (comp, f"optical_only_{fset}", len(opt_names))
            p_comb, fold_models = run_oof_rf(x_opt, depths, fold_ids, utm_km, coords, terrain=terrain, rf_params=rf_cfg)
            preds[f"rf_{fset}_{comp}_native"], bench_meta[f"rf_{fset}_{comp}_native"] = p_comb, (comp, f"prior_plus_{fset}", 10 + len(opt_names))
            if fset == "full_spectrum":
                p_res, _ = run_oof_rf(x_opt, depths, fold_ids, utm_km, coords, terrain=terrain, residual_mode=True, gebco_clipped=g_clip, rf_params=rf_cfg)
                preds[f"res_rf_{fset}_{comp}_native"], bench_meta[f"res_rf_{fset}_{comp}_native"] = p_res, (comp, f"residual_prior_plus_{fset}", 10 + len(opt_names))
                if comp in ("2018_2023_med", "2018_2023_p10", "2018_2023_clear"):
                    all_names = list(TERRAIN_KEYS) + ["coord_y", "coord_x", "nn_dist_km", "nn_depth"] + list(opt_names)
                    groups = {"GEBCO_terrain": list(range(6)), "Spatial_Coords_NN": list(range(6, 10)),
                              "Blue_Green": [10, 11, 16], "Red_RedEdge_NIR_SWIR": [12, 13, 14, 15, 17, 18, 19, 20, 21, 22]}
                    f_rows, g_rows = compute_blocked_pi(fold_models, depths, all_names, groups, n_repeats=30, seed=42)
                    for row in f_rows + g_rows:
                        row["composite"] = comp
                        pi_rows.append(row)

    depth_range = float(depths.max() - depths.min())
    bench_rows = []
    for mkey, p_arr in preds.items():
        m = calc_metrics(depths, p_arr)
        comp, fam, nf = bench_meta[mkey]
        bench_rows.append({"model": mkey, "composite": comp, "family": fam, "n_features": nf,
                           "R2": f"{m['r2']:.6f}", "RMSE": f"{m['rmse']:.6f}", "MAE": f"{m['mae']:.6f}",
                           "nRMSE": f"{m['rmse'] / depth_range:.6f}", "Pearson_r": f"{m['corr']:.6f}"})
    write_csv(out_dir / "e6_spectral_oof_benchmarks.csv",
              ["model", "composite", "family", "n_features", "R2", "RMSE", "MAE", "nRMSE", "Pearson_r"], bench_rows)
    write_csv(out_dir / "e6_blocked_permutation_importance.csv",
              ["composite", "scope", "name", "delta_mae_mean", "delta_mae_std", "delta_r2_mean", "delta_r2_std"], pi_rows)
    print(f"[E6 2/6] OOF benchmarks & blocked PI complete ({time.time() - t0:.1f}s)", flush=True)

    # 3. Block-level Wilcoxon + Holm-Bonferroni
    block_ids = np.unique(blocks)
    block_maes = {mkey: np.array([float(np.mean(np.abs(p_arr[blocks == b] - depths[blocks == b]))) for b in block_ids]) for mkey, p_arr in preds.items()}
    contrasts = [("rf_no_opt_native", f"rf_{fset}_{comp}_native") for comp in COMPOSITES for fset in ("bg_2band", "red_nir_spm", "full_spectrum")] + [
        ("res_rf_no_opt_native", f"res_rf_full_spectrum_{comp}_native") for comp in COMPOSITES
    ] + [
        ("rf_full_spectrum_2018_2023_p10_native", "rf_full_spectrum_2018_2023_med_native"),
        ("rf_full_spectrum_2018_2023_clear_native", "rf_full_spectrum_2018_2023_med_native"),
        ("rf_full_spectrum_2023_p10_native", "rf_full_spectrum_2018_2023_p10_native"),
    ]
    w_rows, raw_p = [], []
    for ref_m, cand_m in contrasts:
        diff = block_maes[cand_m] - block_maes[ref_m]
        stat, p_val = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        lo, hi = bootstrap_mean_ci(diff, n_resamples=10000, seed=42)
        raw_p.append(float(p_val))
        w_rows.append({"reference": ref_m, "candidate": cand_m, "delta_mae_cand_minus_ref": f"{float(np.mean(diff)):.6f}",
                       "ci95_low": f"{lo:.6f}", "ci95_high": f"{hi:.6f}", "wilcoxon_W": f"{float(stat):.2f}", "p_raw": f"{float(p_val):.6e}"})
    for row, ph in zip(w_rows, holm_adjust(np.array(raw_p))):
        row["p_holm"] = f"{float(ph):.6e}"
    write_csv(out_dir / "e6_wilcoxon_holm_optical.csv",
              ["reference", "candidate", "delta_mae_cand_minus_ref", "ci95_low", "ci95_high", "wilcoxon_W", "p_raw", "p_holm"], w_rows)

    # 4. Depth-binned optical information decay
    bin_models = ["lyzenga_bg_2018_2023_p10", "stumpf_bg_2018_2023_p10", "rf_opt_full_spectrum_2018_2023_med",
                  "rf_opt_full_spectrum_2018_2023_p10", "rf_opt_full_spectrum_2018_2023_clear",
                  "rf_no_opt_native", "rf_full_spectrum_2018_2023_med_native", "rf_full_spectrum_2018_2023_p10_native"]
    bin_rows = []
    for label, dmin, dmax in DEPTH_BINS:
        mask = (depths >= dmin) & (depths < dmax)
        for mkey in bin_models:
            m = calc_metrics(depths[mask], preds[mkey][mask])
            bin_rows.append({"depth_bin_m": label, "n": int(np.sum(mask)), "model": mkey,
                             "R2": f"{m['r2']:.6f}", "Pearson_r": f"{m['corr']:.6f}", "MAE": f"{m['mae']:.6f}",
                             "RMSE": f"{m['rmse']:.6f}", "bias": f"{float(np.mean(preds[mkey][mask] - depths[mask])):.6f}"})
    write_csv(out_dir / "e6_depth_binned_optical_decay.csv",
              ["depth_bin_m", "n", "model", "R2", "Pearson_r", "MAE", "RMSE", "bias"], bin_rows)
    print(f"[E6 4/6] Wilcoxon & depth-binned decay complete ({time.time() - t0:.1f}s)", flush=True)

    # 5. KSG Conditional Mutual Information I(z; Optical | g)
    cmi_rows = []
    for comp in ("2018_2023_med", "2018_2023_p10", "2018_2023_clear"):
        b_c = extract_composite_bands(pts, comp)
        v_c = _valid_mask(b_c)
        prox = _OPT.compute_spm_proxies({b: v[v_c] for b, v in b_c.items()})
        z_v, g_v = depths[v_c], g_clip[v_c]
        shallow_v = z_v <= 10.0
        targets: list[tuple[str, np.ndarray]] = [(k, prox[k]) for k in ("B2", "B3", "B4", "B5", "B8A", "B11", "B4_B3", "B8A_B3", "NDTI", "log_B2_B3")]
        targets.extend([("group_BG", np.column_stack([prox["B2"], prox["B3"]])),
                        ("group_RedEdgeNIR", np.column_stack([prox["B4"], prox["B5"], prox["B8A"]]))])
        for feat_name, feat_arr in targets:
            res_f = _OPT.cmi_permutation_test(z_v, feat_arr, g_v, k=5, n_permutations=300, seed=42)
            cmi_rows.append({"composite": comp, "subset": "all_n447", "feature": feat_name,
                             "cmi_nats": f"{res_f['cmi_nats']:.6f}", "null_mean": f"{res_f['null_mean']:.6f}",
                             "null_p95": f"{res_f['null_p95']:.6f}", "p_value": f"{res_f['p_value']:.6e}"})
            if feat_name in ("B2", "B3", "B4", "B5", "log_B2_B3", "group_BG", "group_RedEdgeNIR"):
                res_s = _OPT.cmi_permutation_test(z_v[shallow_v], feat_arr[shallow_v], g_v[shallow_v], k=5, n_permutations=300, seed=99)
                cmi_rows.append({"composite": comp, "subset": "shallow_le_10m", "feature": feat_name,
                                 "cmi_nats": f"{res_s['cmi_nats']:.6f}", "null_mean": f"{res_s['null_mean']:.6f}",
                                 "null_p95": f"{res_s['null_p95']:.6f}", "p_value": f"{res_s['p_value']:.6e}"})
    write_csv(out_dir / "e6_ksg_cmi_results.csv",
              ["composite", "subset", "feature", "cmi_nats", "null_mean", "null_p95", "p_value"], cmi_rows)

    # 6. Paired optical penalty vs SPM / depth / slope correlations
    corr_rows, err_base = [], np.abs(preds["rf_no_opt_native"] - depths)
    for comp in ("2018_2023_med", "2018_2023_p10", "2018_2023_clear"):
        b_c = extract_composite_bands(pts, comp)
        v_c = _valid_mask(b_c)
        prox = _OPT.compute_spm_proxies({b: v[v_c] for b, v in b_c.items()})
        delta_err = (np.abs(preds[f"rf_full_spectrum_{comp}_native"] - depths) - err_base)[v_c]
        drivers = {"B4": prox["B4"], "B5": prox["B5"], "B8A": prox["B8A"], "B4_B3": prox["B4_B3"],
                   "B8A_B3": prox["B8A_B3"], "NDTI": prox["NDTI"], "true_depth": depths[v_c], "slope_m_per_m": native["slope_m_per_m"][v_c]}
        for dname, dvals in drivers.items():
            rho, p_sp = spearmanr(dvals, delta_err)
            corr_rows.append({"composite": comp, "driver": dname, "spearman_rho": f"{float(rho):.6f}",
                              "p_value": f"{float(p_sp):.6e}", "mean_penalty_m": f"{float(np.mean(delta_err)):.6f}"})
    write_csv(out_dir / "e6_spm_penalty_correlations.csv",
              ["composite", "driver", "spearman_rho", "p_value", "mean_penalty_m"], corr_rows)
    print(f"[OK] E6 Stage B complete in {time.time() - t0:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
