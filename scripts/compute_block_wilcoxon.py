#!/usr/bin/env python3
"""Block-level statistical inference for every model comparison.

The independent unit is the spatial block, not the pixel. A pixel-level test
would inflate significance through spatial autocorrelation, so each
comparison is reduced to one paired difference per block before testing.

Reported per comparison:
    mean and median paired MAE difference, Wilcoxon signed-rank statistic and
    p-value, and a percentile bootstrap confidence interval over blocks.

Usage:
    python scripts/compute_block_wilcoxon.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import (bootstrap_mean_ci, load_config, model_style, require_file,
                     resolve_input, resolve_output)


def main() -> int:
    """Print the block-level comparison table."""
    from scipy.stats import wilcoxon

    config = load_config()

    table = pd.read_csv(require_file(
        resolve_input(config, "oof_predictions"),
        "Run: python scripts/build_oof_predictions.py",
    ))

    n_resamples = int(config["analysis"]["bootstrap_resamples"])
    seed = int(config["analysis"]["bootstrap_seed"])

    comparisons = [
        ("rf_enh", "rf_old"),
        ("rf_enh", "lyzenga"),
        ("rf_enh", "stumpf"),
        ("rf_enh", "idw"),
        ("rf_no_opt", "rf_enh"),
        ("res_rf_no_opt", "res_rf_opt"),
        ("rf_no_opt", "idw"),
        ("gebco_lin", "idw"),
        ("res_rf_no_opt", "gebco_lin"),
        ("gebco_nc", "rf_enh"),
    ]
    unique_blocks = np.sort(np.unique(table["block_id"].values))
    n_blocks = unique_blocks.size
    n_points = len(table)

    print(f"Soundings: {n_points} | spatial blocks: {n_blocks}")
    print("=" * 112)
    print(f"{'comparison (A vs B)':<44} {'mean dMAE':>10} {'median':>9} {'W':>8} {'p (2-sided)':>12} {'95% bootstrap CI':>22}")
    print("-" * 112)

    rows = []
    for model_a, model_b in comparisons:
        mae_a = np.empty(n_blocks, dtype=float)
        mae_b = np.empty(n_blocks, dtype=float)
        for idx, block in enumerate(unique_blocks):
            subset = table[table["block_id"] == block]
            y_t = subset["true_depth"].values
            y_a = subset[model_a].values
            y_b = subset[model_b].values
            valid = np.isfinite(y_t) & np.isfinite(y_a) & np.isfinite(y_b)
            if not np.any(valid):
                raise ValueError(f"No paired finite predictions in block {block} for '{model_a}' vs '{model_b}'.")
            mae_a[idx] = float(np.mean(np.abs(y_a[valid] - y_t[valid])))
            mae_b[idx] = float(np.mean(np.abs(y_b[valid] - y_t[valid])))
        difference = mae_b - mae_a
        if np.all(difference == 0):
            statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value = wilcoxon(difference, alternative="two-sided")
        low, high = bootstrap_mean_ci(difference, n_resamples=n_resamples, seed=seed)
        label = f"{model_style(config, model_a)['short_label']} vs {model_style(config, model_b)['short_label']}"
        print(f"{label:<44} {difference.mean():>+10.2f} {np.median(difference):>+9.2f} {statistic:>8.1f} {p_value:>12.4e} {'[' + f'{low:+.2f}, {high:+.2f}' + ']':>22}")
        rows.append({
            "comparison": label,
            "mean_dmae": float(difference.mean()),
            "median_dmae": float(np.median(difference)),
            "wilcoxon_w": float(statistic),
            "p_value": float(p_value),
            "ci_low": low,
            "ci_high": high,
        })
    print("-" * 112)
    print("Positive dMAE means model A has the lower error.")
    output_path = os.path.join(resolve_output(config, "validation_dir"), "block_wilcoxon_summary.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"\n[OK] Wrote {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
