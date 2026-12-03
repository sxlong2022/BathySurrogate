#!/usr/bin/env python3
"""Render the active ECSS figure set or the archived legacy figure set.

The default ECSS sequence produces:
    Figure 2       Validation and diagnostic pipeline
    Figures 3, 4, 6, 7  Stage A benchmark, spatial, prior, and UQ diagnostics
    Figure 5       Optical negative-transfer diagnostics
    Figure 8       Bathymetry, prior residual, and conformal width map
    Figure S1      S3GM conditioning and spatial-holdout dichotomy

Usage:
    python scripts/plot_all_figures.py
    python scripts/plot_all_figures.py --legacy
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))

#: Active ECSS generators from Supplementary Material Table S24.
ECSS_FIGURES = [
    ("Figure 2  Validation and diagnostic pipeline", "plot_ecss_pipeline_fig2.py"),
    ("Figures 3, 4, 6, 7  Stage A diagnostics", "plot_stage_a_diagnostics.py"),
    ("Figure 5  Optical negative transfer", "plot_stage_b_optical.py"),
    ("Figure 8  Bathymetry and conformal width map", "plot_stage_a_bathymetry_map.py"),
    ("Figure S1  S3GM diagnostic dichotomy", "plot_figure_s2.py"),
]

#: Archived EMS figure sequence retained for reproducibility.
FIGURES = [
    ("Figure 3  Feature ablation ladder", "plot_figure3.py"),
    ("Figure 4  Multi-model OOF scatter", "plot_figure4.py"),
    ("Figure 5  Block-level inference", "plot_figure5.py"),
    ("Figure 6  Depth and distance strata", "plot_figure6.py"),
    ("Figure 7  Decadal mapping", "plot_figure7.py"),
    ("Figure S2  S3GM dichotomy", "plot_figure_s2.py"),
    ("Figure S3  Block sensitivity", "plot_figure_s3.py"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse figure-runner options."""
    parser = argparse.ArgumentParser(
        description="Render active ECSS Figures 2-8 and S1, or the archived legacy sequence."
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Render archived Figures 3-7 and S2-S3 with plot_figure3.py through plot_figure_s3.py.",
    )
    return parser.parse_args(argv)


def select_figures(legacy: bool) -> tuple[tuple[str, str], ...]:
    """Return the requested ordered figure-generator sequence."""
    return tuple(FIGURES if legacy else ECSS_FIGURES)


def main(argv: list[str] | None = None) -> int:
    """Render the selected figures sequentially."""
    args = parse_args(argv)
    figures = select_figures(args.legacy)
    mode = "LEGACY" if args.legacy else "ECSS"

    print("=" * 70)
    print(f"RENDERING {mode} MANUSCRIPT FIGURES")
    print("=" * 70)

    for label, script in figures:
        path = os.path.join(SCRIPTS_DIR, script)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Figure script not found: {path}")

        print(f"\n---> {label}: {script}", flush=True)
        subprocess.run([sys.executable, path], check=True)

    print("\n" + "=" * 70)
    print(f"[OK] Rendered {len(figures)} figure generators.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
