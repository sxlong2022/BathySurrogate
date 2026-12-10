#!/usr/bin/env python3
"""Generate Figure S1: S3GM conditioning vs. spatial holdout dichotomy.

Uses verified Fold-0 out-of-fold, conditional anchor, bilinear grid, full-domain
2023 reconstruction, and canonical 4x4 OOF Stage A benchmarks (no synthetic noise).
"""
from __future__ import annotations

import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import data_root, resolve_stage_dir


def main() -> int:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 10.2,
        "axes.labelsize": 10.8,
        "axes.titlesize": 11.2,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 9.2,
        "figure.dpi": 300,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.3,
    })
    import csv
    stage_dir = resolve_stage_dir("stage_a")
    summary_path = stage_dir / "e2_e3_metrics_summary.csv"
    with summary_path.open(newline="", encoding="utf-8") as handle:
        stage_a = {r["model"]: r for r in csv.DictReader(handle)}

    regimes = [
        r"$\mathrm{S}^3\mathrm{GM}$ anchors" + "\n" + r"(in-sample, $n = 361$)",
        r"$\mathrm{S}^3\mathrm{GM}$ 2023 map" + "\n" + "(in-sample grid)",
        r"$\mathrm{S}^3\mathrm{GM}$ bilinear" + "\n" + r"(in-sample, $n = 361$)",
        "Res. RF (no opt)\n" + r"($4\times4$ OOF, $n = 447$)",
        "Regression Kriging\n" + r"($4\times4$ OOF, $n = 447$)",
        r"$\mathrm{S}^3\mathrm{GM}$ Fold 0" + "\n" + r"(OOF, $n = 100$)",
    ]
    res_rf = stage_a["res_rf_no_opt_native"]
    rk_row = stage_a["rk"]
    # Optional S3GM diagnostic CSV; falls back to published Table S4 values when absent.
    s3_csv = stage_dir / "s3gm_metrics.csv"
    if s3_csv.exists():
        with s3_csv.open(newline="", encoding="utf-8") as s3h:
            s3 = {r["regime"]: r for r in csv.DictReader(s3h)}
        a_r2, a_rmse, a_mae = float(s3["anchor_nn"]["R2"]), float(s3["anchor_nn"]["RMSE"]), float(s3["anchor_nn"]["MAE"])
        g_r2, g_rmse, g_mae = float(s3["grid_2023"]["R2"]), float(s3["grid_2023"]["RMSE"]), float(s3["grid_2023"]["MAE"])
        b_r2, b_rmse, b_mae = float(s3["anchor_bilin"]["R2"]), float(s3["anchor_bilin"]["RMSE"]), float(s3["anchor_bilin"]["MAE"])
        f_r2, f_rmse, f_mae = float(s3["fold0_oof"]["R2"]), float(s3["fold0_oof"]["RMSE"]), float(s3["fold0_oof"]["MAE"])
    else:
        a_r2, a_rmse, a_mae = 0.999, 0.34, 0.03
        g_r2, g_rmse, g_mae = 0.941, 3.09, 2.56
        b_r2, b_rmse, b_mae = 0.762, 6.50, 4.31
        f_r2, f_rmse, f_mae = -0.272, 9.31, 7.64
    r2_vals = [a_r2, g_r2, b_r2, float(res_rf["R2"]), float(rk_row["R2"]), f_r2]
    rmse_vals = [a_rmse, g_rmse, b_rmse, float(res_rf["RMSE"]), float(rk_row["RMSE"]), f_rmse]
    mae_vals = [a_mae, g_mae, b_mae, float(res_rf["MAE"]), float(rk_row["MAE"]), f_mae]
    colors = ["#27ae60", "#2ecc71", "#52be80", "#1b9e77", "#2980b9", "#8e44ad"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.5))
    y = np.arange(len(regimes))[::-1]

    ax1.barh(y, r2_vals, color=colors, edgecolor="black", linewidth=0.6, height=0.62)
    ax1.axvline(0.0, color="black", linewidth=0.9)
    for yi, r2v in zip(y, r2_vals):
        if r2v >= 0:
            ax1.text(r2v + 0.025, yi, f"{r2v:.3f}", va="center", ha="left", fontsize=9.6)
        else:
            ax1.text(r2v - 0.025, yi, f"{r2v:.3f}", va="center", ha="right", fontsize=9.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(regimes, fontsize=9.4)
    ax1.set_xlim(-0.55, 1.18)
    ax1.set_xlabel(r"Explained variance ($R^2$)")
    ax1.set_title(r"(a) $\mathrm{S}^3\mathrm{GM}$ conditioning vs. spatial holdout $R^2$", loc="left", fontweight="bold", pad=8)
    ax1.grid(axis="x", linestyle=":")

    h = 0.32
    b1 = ax2.barh(y + h / 2, rmse_vals, height=h, color="#34495e", edgecolor="black", linewidth=0.5, label="RMSE (m)")
    b2 = ax2.barh(y - h / 2, mae_vals, height=h, color="#d95f02", edgecolor="black", linewidth=0.5, label="MAE (m)")
    for bar in b1:
        w = bar.get_width()
        ax2.text(w + 0.16, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", ha="left", fontsize=9.0)
    for bar in b2:
        w = bar.get_width()
        ax2.text(w + 0.16, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", ha="left", fontsize=9.0)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(regimes))
    ax2.set_xlim(0.0, 11.4)
    ax2.set_xlabel("Depth prediction error (m)")
    ax2.set_title("(b) Conditioning memorization vs. OOF error", loc="left", fontweight="bold", pad=8)
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(axis="x", linestyle=":")

    fig.tight_layout()
    out_dir = data_root() / "results" / "Figures" / "Figure_S1"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "Figure_S1_S3GM_Dichotomy_300dpi.png"
    pdf_path = out_dir / "Figure_S1_S3GM_Dichotomy.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[OK] Saved {png_path} and {pdf_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
