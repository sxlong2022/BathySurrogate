#!/usr/bin/env python3
"""Render Figure 8 (Figure A5) with a 5 km scale bar and north arrow."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Final
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import data_root, load_config, require_file, resolve_input
from plot_stage_a_diagnostics import apply_style, panel_tag

SCALE_BAR_LON_DEGREES: Final = 0.05224


def add_cartographic_annotations(ax: plt.Axes, extent: tuple[float, float, float, float]) -> None:
    """Add a 5 km longitude scale and compact north arrow in open water."""
    west, south, east, north = extent
    lon_span, lat_span = east - west, north - south
    x0 = east - SCALE_BAR_LON_DEGREES - 0.035 * lon_span
    y0 = north - 0.060 * lat_span
    ax.plot([x0, x0 + SCALE_BAR_LON_DEGREES], [y0, y0], color="white", linewidth=4.0, solid_capstyle="butt")
    ax.plot([x0, x0 + SCALE_BAR_LON_DEGREES], [y0, y0], color="black", linewidth=1.8, solid_capstyle="butt")
    ticks = [x0, x0 + SCALE_BAR_LON_DEGREES]
    for x in ticks:
        ax.plot([x, x], [y0 - 0.006 * lat_span, y0 + 0.006 * lat_span], color="white", linewidth=3.0)
        ax.plot([x, x], [y0 - 0.006 * lat_span, y0 + 0.006 * lat_span], color="black", linewidth=1.2)
    ax.text(x0 + SCALE_BAR_LON_DEGREES / 2.0, y0 + 0.010 * lat_span, "5 km",
            ha="center", va="bottom", fontsize=8.6, weight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.88, edgecolor="none"))
    xn = east - 0.022 * lon_span
    yn = north - 0.190 * lat_span
    ax.annotate("", xy=(xn, yn + 0.030 * lat_span), xytext=(xn, yn),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.3, mutation_scale=11),
                bbox=dict(boxstyle="circle,pad=0.18", facecolor="white", alpha=0.82, edgecolor="none"))
    ax.text(xn, yn + 0.036 * lat_span, "N", ha="center", va="bottom", fontsize=8.8, weight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.82, edgecolor="none"))

def main() -> int:
    cfg = load_config()
    apply_style(cfg)
    plt.rcParams.update({"font.size": 10.0, "axes.labelsize": 10.6, "axes.titlesize": 11.0, "xtick.labelsize": 9.4, "ytick.labelsize": 9.4})
    stage_dir = data_root() / "results" / "ecss_stage_a"
    d = np.load(require_file(str(stage_dir / "e5_bathymetry_uncertainty_map.npz")))
    folds = np.load(require_file(resolve_input(cfg, "spatial_folds")))
    coords = np.asarray(folds["coordinates"], dtype=np.float64)
    west, south, east, north = tuple(float(v) for v in cfg["domain"]["extent"])
    lon_pts = west + coords[:, 1] * (east - west)
    lat_pts = north - coords[:, 0] * (north - south)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.1), sharey=True)
    panels = [
        (d["depth_hat"], "YlGnBu", 0.0, 55.0, r"Water depth $\hat{z}$ (m)", "Reconstructed bathymetry", False),
        (d["residual_beyond_gebco"], "RdBu_r", -12.0, 12.0, r"Residual $\hat{z} - g$ (m)", r"Correction beyond $\mathrm{GEBCO\_2024}$", False),
        (d["width_90_m"], "magma_r", 15.0, 50.0, "90% interval width (m)", "Slope-normalized uncertainty width", True),
    ]
    water = np.asarray(d["water"], dtype=bool)
    in_aoa = np.asarray(d["in_aoa"], dtype=bool)
    aoa_pct = 100.0 * float(np.mean(in_aoa[water]))

    for idx, (ax, (arr, cmap, vmin, vmax, clabel, title, show_aoa)) in enumerate(zip(axes, panels)):
        ax.set_facecolor("#d9d9d9")
        im = ax.imshow(arr, extent=(west, east, south, north), origin="upper", cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        if show_aoa:
            ax.contour(np.where(water, in_aoa.astype(float), np.nan), levels=[0.5], colors=["#000000"], linewidths=1.5, linestyles="--", extent=(west, east, south, north), origin="upper")
            ax.scatter(lon_pts, lat_pts, s=5, c="#1b4f72", alpha=0.55, edgecolors="none")
            ax.text(0.03, 0.05, f"AOA: {aoa_pct:.1f}% grid\nMedian width: {np.nanmedian(arr):.1f} m",
                    transform=ax.transAxes, fontsize=8.8, bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.92, edgecolor="0.4"))
        cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.055, pad=0.17)
        cbar.set_label(clabel, fontsize=9.8)
        cbar.ax.tick_params(labelsize=8.8)
        ax.set_xlabel("Longitude (°E)")
        if idx == 0:
            ax.set_ylabel("Latitude (°N)")
        ax.set_title(title)
        ax.set_xticks([122.4, 122.5, 122.6])
        panel_tag(ax, f"({chr(97 + idx)})", cfg)
        if idx == 0:
            add_cartographic_annotations(ax, (west, south, east, north))

    fig.tight_layout()
    fig_dir = stage_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = fig_dir / "Figure_A5_Bathymetry_Uncertainty_Map.pdf"
    png_path = fig_dir / "Figure_A5_Bathymetry_Uncertainty_Map_300dpi.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=int(cfg["style"]["savefig_dpi"]))
    plt.close(fig)

    doc_pdf = data_root() / "Documentation" / "Submission(now)" / "figures" / "Figure8_Bathymetry_Conformal_Map.pdf"
    doc_pdf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pdf_path, doc_pdf)
    print(f"[OK] Saved {pdf_path} and synced {doc_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
