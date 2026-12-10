#!/usr/bin/env python3
"""Render the active CAGEO figure set.

The sequence produces:
    Figure 2            Validation and diagnostic pipeline
    Figures 3, 4, 6, 7  Stage A benchmark, spatial, prior, and UQ diagnostics
    Figure 5            Optical negative-transfer diagnostics
    Figure 8            Bathymetry, prior residual, and conformal width map
    Figure S1           S3GM conditioning and spatial-holdout dichotomy

Usage:
    python scripts/plot_all_figures.py
"""

from __future__ import annotations

import os
import subprocess
import sys

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))

#: Active CAGEO generators from Supplementary Material Table S24.
CAGEO_FIGURES = [
    ("Figure 2  Validation and diagnostic pipeline", "plot_pipeline_fig2.py"),
    ("Figures 3, 4, 6, 7  Stage A diagnostics", "plot_stage_a_diagnostics.py"),
    ("Figure 5  Optical negative transfer", "plot_stage_b_optical.py"),
    ("Figure 8  Bathymetry and conformal width map", "plot_stage_a_bathymetry_map.py"),
    ("Figure S1  S3GM diagnostic dichotomy", "plot_figure_s1.py"),
]


def select_figures() -> tuple[tuple[str, str], ...]:
    """Return the ordered CAGEO figure-generator sequence."""
    return tuple(CAGEO_FIGURES)


def main() -> int:
    """Render all active CAGEO figure generators sequentially."""
    figures = select_figures()

    print("=" * 70)
    print("RENDERING CAGEO MANUSCRIPT FIGURES")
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
