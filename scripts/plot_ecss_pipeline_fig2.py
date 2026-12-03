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
        boxstyle="round,pad=0.015,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=1.2,
    )
    ax.add_patch(patch)
    cx = xy[0] + 0.5 * w
    top_y = xy[1] + h - 0.025
    ax.text(cx, top_y, title, ha="center", va="top", fontsize=9.8, fontweight="bold", color=title_color)
    ax.text(cx, xy[1] + 0.36 * h, body, ha="center", va="center", fontsize=8.5, color="#1f2933", linespacing=1.32)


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

    fig, ax = plt.subplots(figsize=(12.4, 6.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Tier 1: Data & Provenance
    _box(
        ax, (0.02, 0.73), 0.28, 0.23,
        "1. Multi-Source Data & Provenance",
        "• Chart soundings: 8,697 → 447 unique (LAT)\n"
        "• GEBCO_2019–2024 (15\", TID 0/17/40/44/70)\n"
        "• Sentinel-2 L2A (283 scenes; Med, p10, Clear)",
        fc="#eaf2f8", ec="#2471a3",
    )

    # Tier 2: Leakage-Controlled Spatial CV
    _box(
        ax, (0.36, 0.73), 0.28, 0.23,
        "2. Spatial Blocking & Zero-Leakage Barrier",
        "• Canonical 4×4 grid (16 blocks, 5 spatial folds)\n"
        "• Training-only fit: drift, variogram, AOA, NN\n"
        "• Multi-scale CV (2×2–8×8) & BLOO (0–5 km)",
        fc="#fef9e7", ec="#b7950b",
    )

    # Tier 3: Native Terrain & Geostatistical Calibration
    _box(
        ax, (0.70, 0.73), 0.28, 0.23,
        "3. Out-of-Fold Diagnostic Synthesis",
        "• Paired block Wilcoxon (n = 16) + Holm corr.\n"
        "• 10,000-resample block bootstrap 95% CIs\n"
        "• Cartographic deployment decoupled from CV",
        fc="#eafaf1", ec="#1e8449",
    )

    _arrow(ax, (0.305, 0.845), (0.355, 0.845))
    _arrow(ax, (0.645, 0.845), (0.695, 0.845))

    # Middle Diagnostic Streams (3 columns)
    _box(
        ax, (0.02, 0.34), 0.30, 0.29,
        "Stream A: Optical Negative Transfer",
        "• 10 m S2 L2A (B2–B11) & SPM proxies (B4/B3, B5)\n"
        "• ODW screening (B5 > 0.03: 96% p10 soundings)\n"
        "• Frenzel–Pompe KSG CMI I(z; X | g) + null\n"
        "• Within-fold blocked permutation importance",
        fc="#fdedec", ec="#c0392b",
    )
    _box(
        ax, (0.35, 0.34), 0.30, 0.29,
        "Stream B: Prior Physics & Geostatistics",
        "• Native 15\" GEBCO terrain (depth, slope, curv., σ)\n"
        "• Resampling confound check (64×64 vs. native)\n"
        "• Geostatistical ceiling: OK, RK, UK, GAM, Iso.\n"
        "• Slope-smoothing law vs. Δ/√12 = 129.9 m",
        fc="#ebf5fb", ec="#1f618d",
    )
    _box(
        ax, (0.68, 0.34), 0.30, 0.29,
        "Stream C: Applicability & Conformal UQ",
        "• Spherical variogram range a = 3.63 km (n_eff = 60.3)\n"
        "• Meyer–Pebesma Area of Applicability (AOA)\n"
        "• Three-way nested conformal (α = 0.10)\n"
        "• Slope-conditioned heteroscedastic Winkler score",
        fc="#f4ecf7", ec="#7d3c98",
    )

    # Clean non-overlapping orthogonal bus routing from Tier 2 to Streams A, B, C
    ax.plot([0.50, 0.50], [0.725, 0.68], color="#34495e", linewidth=1.4)
    ax.plot([0.17, 0.83], [0.68, 0.68], color="#34495e", linewidth=1.4)
    _arrow(ax, (0.17, 0.68), (0.17, 0.635))
    _arrow(ax, (0.50, 0.68), (0.50, 0.635))
    _arrow(ax, (0.83, 0.68), (0.83, 0.635))

    # Bottom Synthesis Box
    _box(
        ax, (0.10, 0.04), 0.80, 0.20,
        "Operational Decision & Reporting Contract (All Metrics Strictly Out-of-Fold)",
        "Prioritize calibrated regional priors (RK / native-terrain RF) over Blue/Green optical fusion in hyper-turbid estuaries;\n"
        "report n_eff, AOA domain boundaries, TID error classes, and gradient-normalized conformal uncertainty intervals.",
        fc="#f2f4f4", ec="#2c3e50",
    )

    _arrow(ax, (0.17, 0.335), (0.32, 0.245))
    _arrow(ax, (0.50, 0.335), (0.50, 0.245))
    _arrow(ax, (0.83, 0.335), (0.68, 0.245))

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
