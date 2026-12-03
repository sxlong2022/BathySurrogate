#!/usr/bin/env python3
"""Render Figure 2: ECSS Leakage-Controlled Spatial Validation & Diagnostic Pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parent
sys.path[:0] = [str(SCRIPT_DIR), str(CODE_ROOT)]

from _common import apply_style, data_root, load_config  # noqa: E402


def _box(
    ax: plt.Axes,
    xy: tuple[float, float],
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str = "#2c3e50",
    title_color: str = "#1a252f",
) -> None:
    patch = FancyBboxPatch(
        xy, w, h,
        boxstyle="round,pad=0.011,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=1.2,
    )
    ax.add_patch(patch)
    cx = xy[0] + 0.5 * w
    top_y = xy[1] + h - 0.018
    ax.text(cx, top_y, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=title_color, linespacing=1.18)
    ax.text(cx, xy[1] + 0.34 * h, body, ha="center", va="center", fontsize=9.8, color="#1f2933", linespacing=1.35)


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str = "#34495e") -> None:
    arr = FancyArrowPatch(
        start, end,
        arrowstyle="-|>,head_length=5,head_width=3.2",
        linewidth=1.4, color=color, shrinkA=2, shrinkB=2,
    )
    ax.add_patch(arr)


def main() -> int:
    config = load_config()
    apply_style(config)

    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Tier 1: Data & Provenance
    _box(
        ax, (0.015, 0.71), 0.305, 0.26,
        "1. Multi-source data\nand provenance",
        "• Charts: 8,697 → 447 unique (LAT)\n"
        "• GEBCO 2019–2024 (TID 0/17/40/44/70)\n"
        "• Sentinel-2 L2A (283 scenes)",
        fc="#eaf2f8", ec="#2471a3",
    )

    # Tier 2: Leakage-Controlled Spatial CV
    _box(
        ax, (0.348, 0.71), 0.304, 0.26,
        "2. Spatial blocking and\nzero-leakage barrier",
        "• $4\\times4$ grid (16 blocks, 5 folds)\n"
        "• In-fold fit: drift, variogram, NN\n"
        "• Multi-scale & BLOO (0–5 km)",
        fc="#fef9e7", ec="#b7950b",
    )

    # Tier 3: Native Terrain & Geostatistical Calibration
    _box(
        ax, (0.680, 0.71), 0.305, 0.26,
        "3. Out-of-fold\ndiagnostic synthesis",
        "• Block Wilcoxon ($n = 16$) + Holm\n"
        "• 10,000-resample bootstrap 95% CIs\n"
        "• Cartographic map decoupled from CV",
        fc="#eafaf1", ec="#1e8449",
    )

    _arrow(ax, (0.322, 0.84), (0.346, 0.84))
    _arrow(ax, (0.654, 0.84), (0.678, 0.84))

    # Middle Diagnostic Streams (3 columns)
    _box(
        ax, (0.015, 0.30), 0.305, 0.33,
        "Stream A: Optical\nnegative transfer",
        "• 10 m S2 ($B_2$–$B_{11}$) & SPM indices\n"
        "• ODW screening ($B_5 > 0.03$)\n"
        "• KSG CMI $I_{\\mathrm{KSG}}(z; X \\mid g)$ + 300 perms\n"
        "• Blocked permutation importance",
        fc="#fdedec", ec="#c0392b",
    )
    _box(
        ax, (0.348, 0.30), 0.304, 0.33,
        "Stream B: Prior physics\nand geostatistics",
        "• Native 15\" GEBCO terrain\n"
        "• 64×64 vs. native grid confound\n"
        "• OK, RK, UK, GAM, Isotonic\n"
        "• Slope scaling vs. $\\Delta/\\sqrt{12} = 129.9$ m",
        fc="#ebf5fb", ec="#1f618d",
    )
    _box(
        ax, (0.680, 0.30), 0.305, 0.33,
        "Stream C: Applicability\nand conformal UQ",
        "• Semivariogram range $a$ & $n_{\\mathrm{eff}}$\n"
        "• Meyer–Pebesma AOA boundary\n"
        "• Three-way nested conformal ($\\alpha = 0.10$)\n"
        "• Slope-normalized Winkler score",
        fc="#f4ecf7", ec="#7d3c98",
    )

    # Clean non-overlapping orthogonal bus routing from Tier 2 to Streams A, B, C
    ax.plot([0.50, 0.50], [0.705, 0.668], color="#34495e", linewidth=1.4)
    ax.plot([0.167, 0.833], [0.668, 0.668], color="#34495e", linewidth=1.4)
    _arrow(ax, (0.167, 0.668), (0.167, 0.635))
    _arrow(ax, (0.50, 0.668), (0.50, 0.635))
    _arrow(ax, (0.833, 0.668), (0.833, 0.635))

    # Bottom Synthesis Box
    _box(
        ax, (0.04, 0.03), 0.92, 0.19,
        "Diagnostic output synthesis (all metrics strictly out-of-fold)",
        "Benchmark 19 optical, geostatistical, and native-terrain surrogates under spatial blocking;\n"
        "quantify AOA domain boundaries, TID error classes, and slope-normalized conformal intervals.",
        fc="#f2f4f4", ec="#2c3e50",
    )

    _arrow(ax, (0.167, 0.295), (0.30, 0.225))
    _arrow(ax, (0.50, 0.295), (0.50, 0.225))
    _arrow(ax, (0.833, 0.295), (0.70, 0.225))
    out_dir = data_root() / "Documentation" / "Submission(now)" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "Figure2_Validation_Pipeline_ECSS.pdf"
    png_path = out_dir / "Figure2_Validation_Pipeline_ECSS_300dpi.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Wrote {pdf_path.name} and {png_path.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
