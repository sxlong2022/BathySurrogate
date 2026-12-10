#!/usr/bin/env python3
"""Render ECSS Stage B (E6) publication diagnostic figure (Figure B1)."""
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
from scipy.interpolate import RegularGridInterpolator

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parent
sys.path[:0] = [str(SCRIPT_DIR), str(CODE_ROOT)]

from _common import apply_style, data_root, load_config, panel_tag, require_file, resolve_input  # noqa: E402


def _load_spatial() -> Any:
    spec = importlib.util.spec_from_file_location("local_spa", CODE_ROOT / "bathysurrogate" / "spatial_diagnostics.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_SPA = _load_spatial()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_fig_b1(stage_dir: Path, fig_dir: Path, config: dict[str, Any]) -> None:
    """Render 4-panel Figure B1: full-spectrum OOF, depth decay, KSG CMI, and B5 map."""
    bench = {r["model"]: r for r in read_csv_rows(stage_dir / "e6_spectral_oof_benchmarks.csv")}
    decay = read_csv_rows(stage_dir / "e6_depth_binned_optical_decay.csv")
    cmi = read_csv_rows(stage_dir / "e6_ksg_cmi_results.csv")

    s2_grid = np.load(require_file(str(data_root() / "intermediate_results" / "ecss_stage_b" / "s2_l2a_multiband_grid.npz")))
    folds = np.load(require_file(resolve_input(config, "spatial_folds")))
    coords = np.asarray(folds["coordinates"], dtype=np.float64)
    extent = tuple(float(v) for v in config["domain"]["extent"])
    west, south, east, north = extent

    gebco_path = resolve_input(config, "gebco_nc")
    grid = _SPA.load_native_gebco_grid(gebco_path, gebco_path.replace("gebco_2024_", "gebco_2024_tid_"), extent=extent)
    glat, glon = np.asarray(s2_grid["latitude"], float), np.asarray(s2_grid["longitude"], float)
    elev_grid = RegularGridInterpolator((grid.lat, grid.lon), grid.elev, method="linear", bounds_error=False, fill_value=np.nan)(
        np.column_stack([glat.ravel(), glon.ravel()])
    ).reshape(glat.shape)
    b5_p10 = np.asarray(s2_grid["2018_2023_p10_B5"], dtype=np.float64)
    b5_water = np.where(elev_grid < 0.0, b5_p10, np.nan)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.2))

    # Panel (a): OOF R2 & MAE comparison
    ax = axes[0, 0]
    items = [
        ("rf_opt_bg_2band_2018_2023_med", "Opt-RF BG (Med)", "#c0392b"),
        ("stumpf_bg_2018_2023_med", r"Stumpf $B_2/B_3$ (Med)", "#95a5a6"),
        ("lyzenga_bg_2018_2023_p10", r"Lyzenga $B_2/B_3$ (p10)", "#7f8c8d"),
        ("stumpf_gr_2018_2023_p10", r"Stumpf $B_3/B_4$ (p10)", "#8e44ad"),
        ("rf_opt_full_spectrum_2018_2023_med", "Opt-RF full (Med)", "#d35400"),
        ("rf_opt_full_spectrum_2018_2023_p10", "Opt-RF full (p10)", "#e67e22"),
        ("rf_full_spectrum_2018_2023_clear_native", "Prior + Opt-full (Clear)", "#5dade2"),
        ("rf_bg_2band_2018_2023_p10_native", "Prior + Opt-BG (p10)", "#3498db"),
        ("rf_full_spectrum_2018_2023_p10_native", "Prior + Opt-full (p10)", "#2980b9"),
        ("rf_no_opt_native", "Prior terrain (no opt)", "#2c3e50"),
        ("rf_red_nir_spm_2018_2023_p10_native", "Prior + Red/NIR (p10)", "#1b6ca8"),
        ("res_rf_full_spectrum_2018_2023_p10_native", "Residual RF + full (p10)", "#16a085"),
    ]
    y_pos = np.arange(len(items))
    r2_vals = [float(bench[k]["R2"]) for k, _, _ in items]
    mae_vals = [float(bench[k]["MAE"]) for k, _, _ in items]
    cols = [c for _, _, c in items]
    ax.barh(y_pos, r2_vals, color=cols, edgecolor="black", linewidth=0.5, height=0.72)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.axhline(5.5, color="0.45", ls="--", lw=1.0)
    for idx, (r2v, maev) in enumerate(zip(r2_vals, mae_vals)):
        xpos = max(r2v, 0.0) + 0.015
        ax.text(xpos, idx, f"{r2v:.3f} ({maev:.2f} m)", va="center", ha="left", fontsize=9.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in items], fontsize=9.8)
    ax.set_xlim(-0.14, 1.18)
    ax.set_xlabel(r"OOF $R^2$ (with $\mathrm{MAE}$)")
    ax.set_title("Full-spectrum and low-turbidity OOF benchmarks")
    panel_tag(ax, "(a)", config)

    # Panel (b): Depth-binned optical MAE decay
    ax = axes[0, 1]
    bins = ["0-2", "2-5", "5-10", "10-20", "20-40", ">40"]
    xb = np.arange(len(bins))
    series = [
        ("lyzenga_bg_2018_2023_p10", r"Lyzenga $B_2/B_3$ (p10)", "#7f8c8d", "s--"),
        ("rf_opt_full_spectrum_2018_2023_med", "Opt-RF full (Med)", "#c0392b", "^--"),
        ("rf_opt_full_spectrum_2018_2023_p10", "Opt-RF full (p10)", "#e67e22", "o-"),
        ("rf_no_opt_native", "Prior terrain (no opt)", "#2c3e50", "D-"),
        ("rf_full_spectrum_2018_2023_p10_native", "Prior + full (p10)", "#1b6ca8", "v:"),
    ]
    for mkey, lbl, col, fmt in series:
        sub = {r["depth_bin_m"]: float(r["MAE"]) for r in decay if r["model"] == mkey}
        ax.plot(xb, [sub[b] for b in bins], fmt, color=col, lw=1.9, ms=5.5, label=lbl)
    ax.set_xticks(xb)
    ax.set_xticklabels([f"{b} m" for b in bins], fontsize=10.2)
    ax.set_ylabel(r"Stratum $\mathrm{MAE}$ (m)")
    ax.set_title("Depth-stratified optical saturation and decay")
    ax.set_ylim(0.0, 45.0)
    ax.legend(frameon=True, fontsize=9.6, loc="upper left", bbox_to_anchor=(0.01, 0.87))
    panel_tag(ax, "(b)", config)

    # Panel (c): KSG Conditional Mutual Information I(z; Band | GEBCO)
    ax = axes[1, 0]
    feats = [("B2", "$B_2$\n490"), ("B3", "$B_3$\n560"), ("log_B2_B3", r"$\ln(B_2/B_3)$"), ("B4", "$B_4$\n665"),
             ("B5", "$B_5$\n705"), ("B8A", "$B_{8\\mathrm{A}}$\n865"), ("B11", "$B_{11}$\n1610"), ("B4_B3", "$B_4/B_3$")]
    xc = np.arange(len(feats))
    width = 0.26
    for offset, (comp, lbl, col) in zip(
        (-width, 0.0, width),
        (("2018_2023_med", "2018–2023 Med", "#c0392b"),
         ("2018_2023_p10", "2018–2023 p10", "#1b6ca8"),
         ("2018_2023_clear", "Clear mosaic", "#7f8c8d")),
    ):
        vals = [
            float(next(r["cmi_nats"] for r in cmi if r["composite"] == comp and r["subset"] == "all_n447" and r["feature"] == fk))
            for fk, _ in feats
        ]
        ax.bar(xc + offset, vals, width=width, color=col, edgecolor="black", lw=0.5, label=lbl)
    p95_ref = float(np.mean([
        float(r["null_p95"]) for r in cmi if r["composite"] == "2018_2023_p10" and r["subset"] == "all_n447"
    ]))
    ax.axhline(p95_ref, color="black", ls="--", lw=1.1, label=f"Mean null $q_{{0.95}}$ ({p95_ref:.3f})")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in feats], fontsize=9.5)
    ax.set_ylabel(r"KSG $I(z; X \mid g)$ (nats)")
    ax.set_title("Conditional mutual information beyond GEBCO")
    ax.set_ylim(-0.006, 0.195)
    ax.legend(frameon=True, fontsize=9.6, loc="upper right")
    panel_tag(ax, "(c)", config)
    # Panel (d): Spatial map of 2018-2023 p10 B5 (705 nm) ODW proxy
    ax = axes[1, 1]
    ax.set_facecolor("#d9d9d9")
    im = ax.imshow(
        b5_water,
        extent=(west, east, south, north),
        origin="upper",
        cmap="YlOrRd",
        vmin=0.01,
        vmax=0.09,
        aspect="auto",
    )
    lon_pts = west + coords[:, 1] * (east - west)
    lat_pts = north - coords[:, 0] * (north - south)
    ax.scatter(lon_pts, lat_pts, s=7, c="#1b4f72", alpha=0.65, edgecolors="none", label="Soundings ($n = 447$)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(r"10th-pct $B_5$ (705 nm) reflectance", fontsize=10.5)
    cbar.ax.tick_params(labelsize=9.8)
    spm_rows = read_csv_rows(stage_dir / "e6_domain_spm_summary.csv")
    snd_row = next(r for r in spm_rows if r["composite"] == "2018_2023_p10" and r["domain_scope"] == "soundings_n447")
    valid_b5 = b5_water[np.isfinite(b5_water)]
    grid_pct = 100.0 * float(np.mean(valid_b5 > 0.03))
    snd_pct = 100.0 * float(snd_row["odw_frac_b5_gt_003"])
    ax.text(
        0.03, 0.05,
        f"{grid_pct:.1f}% water grid > 0.03\n({snd_pct:.1f}% of soundings)",
        transform=ax.transAxes, fontsize=10.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.88, edgecolor="0.4"),
    )
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(r"Minimum-turbidity $B_5$ (705 nm) and ODW domain")
    ax.legend(frameon=True, fontsize=9.6, loc="upper center", bbox_to_anchor=(0.5, -0.19))
    panel_tag(ax, "(d)", config)
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(config["style"]["savefig_dpi"])
    png_path = fig_dir / "Figure_B1_Optical_Negative_Transfer_And_SPM_300dpi.png"
    pdf_path = fig_dir / "Figure_B1_Optical_Negative_Transfer_And_SPM.pdf"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Wrote {png_path.name} and {pdf_path.name}", flush=True)


def main() -> int:
    config = load_config()
    config["style"]["font_size"] = 10.8
    config["style"]["axes_labelsize"] = 11.5
    config["style"]["xtick_labelsize"] = 10.2
    config["style"]["ytick_labelsize"] = 10.2
    config["style"]["legend_fontsize"] = 9.8
    config["style"]["panel_tag_size"] = 13.0
    apply_style(config)
    plt.rcParams.update({"axes.titlesize": 12.2})
    stage_dir = data_root() / "results" / "ecss_stage_b"
    fig_dir = stage_dir / "figures"
    plot_fig_b1(stage_dir, fig_dir, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
