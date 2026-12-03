#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy", "matplotlib", "PyYAML", "netCDF4", "scipy"]
# ///
"""Render ECSS Stage A diagnostic figures (A1-A4) from verified CSV/NPZ outputs."""
from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from _common import apply_style, load_config, panel_tag, repo_path, resolve_input  # noqa: E402
_DIAG_SPEC = importlib.util.spec_from_file_location(
    "bathysurrogate_spatial_diagnostics",
    Path(__file__).resolve().parents[1] / "bathysurrogate" / "spatial_diagnostics.py",
)
assert _DIAG_SPEC is not None and _DIAG_SPEC.loader is not None
_DIAG_MOD = importlib.util.module_from_spec(_DIAG_SPEC)
sys.modules[_DIAG_SPEC.name] = _DIAG_MOD
_DIAG_SPEC.loader.exec_module(_DIAG_MOD)
load_native_gebco_grid = _DIAG_MOD.load_native_gebco_grid
sample_native_gebco_features = _DIAG_MOD.sample_native_gebco_features


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save_pair(fig: plt.Figure, out_dir: Path, name: str, dpi: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{name}_300dpi.png"
    pdf_path = out_dir / f"{name}.pdf"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Wrote {png_path.name} and {pdf_path.name}", flush=True)


def plot_fig_a1(stage_dir: Path, fig_dir: Path, config: dict[str, Any]) -> None:
    """Figure A1: GEBCO release stability, TID error, slope smoothing, depth bias."""
    rel = read_csv_rows(stage_dir / "e4_release_stability.csv")
    tid = read_csv_rows(stage_dir / "e4_tid_stratified_error.csv")
    reg = read_csv_rows(stage_dir / "e4_slope_smoothing_regression.csv")
    dep = read_csv_rows(stage_dir / "e4_depth_strata_bias.csv")

    gebco_path = resolve_input(config, "gebco_nc")
    folds = np.load(resolve_input(config, "spatial_folds"))
    grid = load_native_gebco_grid(gebco_path, gebco_path.replace("gebco_2024_", "gebco_2024_tid_"),
                                  extent=tuple(float(v) for v in config["domain"]["extent"]))
    samp = sample_native_gebco_features(grid, folds["coordinates"],
                                        extent=tuple(float(v) for v in config["domain"]["extent"]))
    slope = samp["slope_m_per_m"]
    abs_err = np.abs(samp["depth_clipped"] - folds["depths"])

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.8))

    ax = axes[0, 0]
    yrs = [int(r["release"]) for r in rel]
    r2s = [float(r["R2"]) for r in rel]
    maes = [float(r["MAE"]) for r in rel]
    ax2 = ax.twinx()
    l1 = ax.plot(yrs, r2s, "o-", color="#1b6ca8", lw=2.0, label=r"$R^2$ (left)")
    l2 = ax2.plot(yrs, maes, "s--", color="#c0392b", lw=1.8, label=r"$\mathrm{MAE}$ (right)")
    ax.axvline(2021.5, color="0.45", ls=":", lw=1.2)
    ax.text(2021.62, min(r2s) + 0.008, "TID 70 grid\ningested (2022)", fontsize=10.0, color="0.2")
    ax.set_ylabel(r"$R^2$")
    ax2.set_ylabel(r"$\mathrm{MAE}$ (m)")
    ax.set_title("GEBCO release stability (2019–2024)")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="lower left", frameon=True, fontsize=10.0)
    panel_tag(ax, "(a)", config)

    ax = axes[0, 1]
    tid_valid = [r for r in tid if int(r["n"]) > 0]
    tids = [f"TID {r['tid']}\n($n = {r['n']}$)" for r in tid_valid]
    t_mae = [float(r["MAE"]) for r in tid_valid]
    t_bias = [float(r["bias"]) for r in tid_valid]
    x = np.arange(len(tids))
    ax.bar(x - 0.18, t_mae, 0.35, color="#2b5c8f", edgecolor="black", lw=0.6, label="MAE")
    ax.bar(x + 0.18, t_bias, 0.35, color="#e67e22", edgecolor="black", lw=0.6, label="Signed bias")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_ylim(-5.2, 8.2)
    ax.set_xticks(x)
    ax.set_xticklabels(tids, fontsize=10.0)
    ax.set_ylabel("Error (m)")
    ax.set_title(r"$\mathrm{GEBCO\_2024}$ error by TID class")
    ax.legend(frameon=True, fontsize=10.0, loc="upper right")
    panel_tag(ax, "(b)", config)

    ax = axes[1, 0]
    ok = np.isfinite(slope) & np.isfinite(abs_err)
    ax.scatter(slope[ok], abs_err[ok], s=14, alpha=0.45, color="#34495e", edgecolors="none")
    xg = np.linspace(0.0, float(np.percentile(slope[ok], 99.0)), 100)
    ols_r = next(r for r in reg if r["response"] == "abs_gebco_error" and r["method"] == "OLS")
    q90_r = next(r for r in reg if r["response"] == "abs_gebco_error" and r["method"] == "quantile" and float(r["tau"]) == 0.9)
    ax.plot(xg, float(ols_r["intercept_m"]) + float(ols_r["beta_m_per_unit_slope"]) * xg,
            color="#2980b9", lw=2.0, label=f"OLS ($\\hat{{\\beta}} = {float(ols_r['beta_m_per_unit_slope']):.1f}$ m)")
    ax.plot(xg, float(q90_r["intercept_m"]) + float(q90_r["beta_m_per_unit_slope"]) * xg,
            color="#c0392b", lw=2.0, ls="--", label=f"Q90 ($\\hat{{\\beta}}_{{0.9}} = {float(q90_r['beta_m_per_unit_slope']):.1f}$ m)")
    ax.plot(xg, float(ols_r["intercept_m"]) + 129.9 * xg, color="#27ae60", lw=1.6, ls=":",
            label=r"Theory $\Delta/\sqrt{12} = 129.9$ m")
    ax.set_xlabel(r"Local GEBCO slope $|\nabla g|$ (m m$^{-1}$)")
    ax.set_ylabel(r"$|\mathrm{GEBCO\_2024} - \mathrm{Chart}|$ (m)")
    ax.set_title(r"Slope-smoothing error scaling ($\rho_s = +0.438$)")
    ax.legend(frameon=True, fontsize=9.8, loc="upper right")
    panel_tag(ax, "(c)", config)

    ax = axes[1, 1]
    dep_valid = [r for r in dep if int(r["n"]) > 0]
    labels = [f"{r['depth_stratum_m']} m\n($n = {r['n']}$)" for r in dep_valid]
    biases = [float(r["bias"]) for r in dep_valid]
    d_maes = [float(r["MAE"]) for r in dep_valid]
    xd = np.arange(len(labels))
    ax.bar(xd - 0.18, d_maes, 0.35, color="#3b7a57", edgecolor="black", lw=0.6, label="MAE")
    ax.bar(xd + 0.18, biases, 0.35, color="#8e44ad", edgecolor="black", lw=0.6, label="Signed bias")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(xd)
    ax.set_xticklabels(labels, fontsize=10.0)
    ax.set_ylabel("Error / bias (m)")
    ax.set_title("Depth-strata bias (MSL–LAT and trench smoothing)")
    ax.legend(frameon=True, fontsize=10.0)
    panel_tag(ax, "(d)", config)

    fig.tight_layout()
    save_pair(fig, fig_dir, "Figure_A1_Release_TID_Slope_Physics", config["style"]["savefig_dpi"])


def plot_fig_a2(stage_dir: Path, fig_dir: Path, config: dict[str, Any]) -> None:
    """Figure A2: Spatial leakage across CV regimes, BLOO decay, and AOA map."""
    cv = read_csv_rows(stage_dir / "e1_cv_regime_comparison.csv")
    bloo = read_csv_rows(stage_dir / "e1_bloo_decay.csv")
    aoa_sum = read_csv_rows(stage_dir / "e1_aoa_domain_summary.csv")
    aoa_grid = np.load(stage_dir / "e1_aoa_grid.npz")

    models = [("idw", "IDW (power = 4)", "#d95f02", "^-"),
              ("rf_no_opt_native", "RF (no opt, native)", "#1b9e77", "D-"),
              ("rf_enh_native", "RF (enh, native)", "#7570b3", "o--"),
              ("gebco_lin", "Linear (GEBCO)", "#e7298a", "P-"),
              ("rf_old", "Optical-only RF", "#666666", "s:")]
    regimes = [("random_5fold", "Random"), ("2x2", "2×2"), ("3x3", "3×3"), ("4x4", "4×4"), ("6x6", "6×6"), ("8x8", "8×8")]

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.4))

    ax = axes[0]
    xr = np.arange(len(regimes))
    for key, label, color, fmt in models:
        vals = [float(next(r["r2_mean"] for r in cv if r["protocol"] == p and r["model"] == key)) for p, _ in regimes]
        ax.plot(xr, vals, fmt, color=color, lw=1.8, markersize=5, label=label)
    ax.axhline(0.0, color="0.5", lw=0.8, ls="--")
    ax.set_xticks(xr)
    ax.set_xticklabels([lbl for _, lbl in regimes], fontsize=10.2)
    ax.set_ylim(-0.45, 0.85)
    ax.set_ylabel(r"Out-of-fold $R^2$")
    ax.set_title("(a) Random vs. multi-scale CV")

    ax = axes[1]
    bufs = sorted({float(r["buffer_km"]) for r in bloo})
    for key, label, color, fmt in models:
        vals = [float(next(r["r2"] for r in bloo if float(r["buffer_km"]) == b and r["model"] == key)) for b in bufs]
        ax.plot(bufs, vals, fmt, color=color, lw=1.8, markersize=5, label=label)
    ax.axvline(3.626, color="#2c3e50", ls=":", lw=1.4)
    ax.text(3.86, 0.14, "Depth range\n$a = 3.63$ km\n$n_{\\mathrm{eff}} = 60.3$", fontsize=9.8, color="#2c3e50")
    ax.axhline(0.0, color="0.5", lw=0.8, ls="--")
    ax.set_ylim(-0.45, 0.85)
    ax.set_xlabel("Exclusion buffer radius $h$ (km)")
    ax.set_ylabel(r"BLOO $R^2$")
    ax.set_title("(b) Buffered leave-one-out decay")

    ax = axes[2]
    di_grid = aoa_grid["rf_no_opt_native_di_grid"]
    in_aoa = aoa_grid["rf_no_opt_native_in_aoa_grid"]
    im = ax.imshow(di_grid, origin="upper", cmap="viridis", vmin=0.0, vmax=float(np.nanpercentile(di_grid, 95)))
    ax.contour(in_aoa.astype(float), levels=[0.5], colors=["#ff4d4d"], linewidths=1.2)
    pooled_no = next(r for r in aoa_sum if r["fold"] == "pooled" and r["model"] == "rf_no_opt_native")
    ax.set_title(f"(c) Meyer–Pebesma AOA ({float(pooled_no['pct_in_aoa']):.1f}% in)\n"
                 f"$\\mathrm{{MAE}}_{{\\mathrm{{in}}}} = {float(pooled_no['mae_in_aoa']):.2f}$ m vs. $\\mathrm{{MAE}}_{{\\mathrm{{out}}}} = {float(pooled_no['mae_out_aoa']):.2f}$ m")
    ax.set_xticks([]); ax.set_yticks([])
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"Dissimilarity index ($\mathrm{DI}$)", fontsize=10.8)
    cbar.ax.tick_params(labelsize=9.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=True, fontsize=10.2, bbox_to_anchor=(0.48, -0.02))
    fig.tight_layout(rect=[0.0, 0.09, 1.0, 1.0])
    save_pair(fig, fig_dir, "Figure_A2_Spatial_Leakage_BLOO_AOA", config["style"]["savefig_dpi"])


def plot_fig_a3(stage_dir: Path, fig_dir: Path, config: dict[str, Any]) -> None:
    """Figure A3: 19-model OOF ranking and deconfounded Holm-Wilcoxon contrasts."""
    met = sorted(read_csv_rows(stage_dir / "e2_e3_metrics_summary.csv"), key=lambda r: float(r["R2"]))
    wil = read_csv_rows(stage_dir / "e2_wilcoxon_holm.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 5.9), gridspec_kw={"width_ratios": [1.22, 1.0]})
    names = [r["model"] for r in met]
    r2s = [float(r["R2"]) for r in met]
    maes = [float(r["MAE"]) for r in met]
    colors = []
    for n in names:
        if "native" in n:
            colors.append("#1b9e77" if "no_opt" in n else "#7570b3")
        elif n in ("rk", "uk", "ok", "gam", "isotonic", "log_depth"):
            colors.append("#2980b9")
        elif n in ("gebco_nc", "gebco_lin", "gebco_raw"):
            colors.append("#e7298a")
        else:
            colors.append("#95a5a6")
    from matplotlib.patches import Patch
    y = np.arange(len(names))
    ax1.barh(y, r2s, color=colors, edgecolor="black", lw=0.5)
    for yi, r2, mae in zip(y, r2s, maes):
        ax1.text(max(r2, 0.0) + 0.015, yi, f"{r2:.3f} ({mae:.2f} m)", va="center", fontsize=9.4)
    ax1.axvline(0.0, color="black", lw=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=10.0)
    ax1.set_xlim(-0.42, 1.15)
    ax1.set_ylim(-0.7, 19.6)
    ax1.set_xlabel(r"Canonical $4\times4$ blocked OOF $R^2$ (with $\mathrm{MAE}$)")
    ax1.set_title("19-model benchmark ranking")
    fam_handles = [
        Patch(facecolor="#1b9e77", edgecolor="black", lw=0.5, label="Native terrain RF (no optics)"),
        Patch(facecolor="#7570b3", edgecolor="black", lw=0.5, label="Native terrain RF (+ optics)"),
        Patch(facecolor="#2980b9", edgecolor="black", lw=0.5, label="GEBCO calibration / Kriging"),
        Patch(facecolor="#e7298a", edgecolor="black", lw=0.5, label="GEBCO prior baseline"),
        Patch(facecolor="#95a5a6", edgecolor="black", lw=0.5, label="Optical / spatial baseline"),
    ]
    panel_tag(ax1, "(a)", config)

    key_contrasts = wil[:10][::-1]
    yw = np.arange(len(key_contrasts))
    diffs = [float(r["mean_dmae"]) for r in key_contrasts]
    lo = [float(r["mean_dmae"]) - float(r["ci_low"]) for r in key_contrasts]
    hi = [float(r["ci_high"]) - float(r["mean_dmae"]) for r in key_contrasts]
    ax2.errorbar(diffs, yw, xerr=[lo, hi], fmt="o", color="#2c3e50", ecolor="#34495e", capsize=3)
    for yi, r in zip(yw, key_contrasts):
        ph = float(r["p_holm"])
        if ph >= 0.995:
            tag = r"$p_{\mathrm{Holm}} = 1.00$"
        elif ph < 0.001:
            coeff, exponent = f"{ph:.2e}".split("e")
            tag = rf"$p_{{\mathrm{{Holm}}}} = {coeff}\times 10^{{{int(exponent)}}}$"
        else:
            tag = f"$p_{{\\mathrm{{Holm}}}} = {ph:.3f}$"
        ax2.text(float(r["ci_high"]) + 0.06, yi, tag, va="center", fontsize=9.2)
    ax2.axvline(0.0, color="#c0392b", ls="--", lw=1.0)
    ax2.set_yticks(yw)
    ax2.set_yticklabels([r["contrast"] for r in key_contrasts], fontsize=9.8)
    ax2.set_xlim(-0.7, 5.60)
    ax2.set_ylim(-0.6, 10.2)
    ax2.set_xlabel(r"Block-level $\Delta\mathrm{MAE}$ (m) (positive favors first model)")
    ax2.set_title(r"Paired block inference ($n = 16$, Holm-adjusted)")
    panel_tag(ax2, "(b)", config)

    fig.legend(handles=fam_handles, loc="lower center", ncol=3, frameon=True, fontsize=9.0, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0.0, 0.11, 1.0, 1.0])
    save_pair(fig, fig_dir, "Figure_A3_19Model_Benchmark_Deconfounded", config["style"]["savefig_dpi"])


def plot_fig_a4(stage_dir: Path, fig_dir: Path, config: dict[str, Any]) -> None:
    """Figure A4: Conformal UQ coverage, width, and Winkler comparison."""
    rows = read_csv_rows(stage_dir / "e5_conformal_uq_summary.csv")
    models = ["gebco_nc", "gebco_lin", "ok", "rk", "rf_no_opt_native"]
    methods = [("naive_random_conformal", "Naive random split", "#95a5a6"),
               ("nested_block_conformal", "Nested block-aware", "#2980b9"),
               ("nested_grad_norm_conformal", "Nested slope-normalized", "#1b9e77")]
    x = np.arange(len(models))
    w = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.7))
    for i, (m_key, m_lbl, color) in enumerate(methods):
        cov = [100.0 * float(next(r["mean_coverage"] for r in rows if r["model"] == m and r["method"] == m_key)) for m in models]
        wid = [float(next(r["mean_width"] for r in rows if r["model"] == m and r["method"] == m_key)) for m in models]
        ax1.bar(x + (i - 1) * w, cov, w, color=color, edgecolor="black", lw=0.6, label=m_lbl)
        bars = ax2.bar(x + (i - 1) * w, wid, w, color=color, edgecolor="black", lw=0.6, label=m_lbl)
        for b, val in zip(bars, wid):
            ax2.text(b.get_x() + b.get_width() / 2, val + 0.6, f"{val:.1f}", ha="center", va="bottom", fontsize=8.8, rotation=90)

    ax1.axhline(90.0, color="#c0392b", ls="--", lw=1.2, label="Nominal 90%")
    ax1.set_ylim(82.0, 96.0)
    ax1.set_xticks(x); ax1.set_xticklabels(models, fontsize=10.2, rotation=16)
    ax1.set_ylabel("Empirical coverage (%)")
    ax1.set_title("(a) Conformal coverage stability")

    ax2.set_ylim(0.0, 42.5)
    ax2.set_xticks(x); ax2.set_xticklabels(models, fontsize=10.2, rotation=16)
    ax2.set_ylabel("Mean interval width (m)")
    ax2.set_title(r"(b) Sharpness gain via $|\nabla g|$ normalization")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, fontsize=10.0, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0.0, 0.09, 1.0, 1.0])
    save_pair(fig, fig_dir, "Figure_A4_Nested_Conformal_UQ", config["style"]["savefig_dpi"])


def main() -> int:
    config = load_config()
    config["style"]["font_size"] = 10.8
    config["style"]["axes_labelsize"] = 11.5
    config["style"]["xtick_labelsize"] = 10.5
    config["style"]["ytick_labelsize"] = 10.5
    config["style"]["legend_fontsize"] = 10.2
    config["style"]["panel_tag_size"] = 13.0
    apply_style(config)
    plt.rcParams.update({"axes.titlesize": 12.2})
    stage_dir = Path(repo_path("results/ecss_stage_a"))
    fig_dir = stage_dir / "figures"
    plot_fig_a1(stage_dir, fig_dir, config)
    plot_fig_a2(stage_dir, fig_dir, config)
    plot_fig_a3(stage_dir, fig_dir, config)
    plot_fig_a4(stage_dir, fig_dir, config)
    return 0

if __name__ == "__main__":
    sys.exit(main())
