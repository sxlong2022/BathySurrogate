"""End-to-end test for the deterministic synthetic BathySurrogate tutorial."""

from __future__ import annotations

import csv
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "examples" / "run_synthetic_tutorial.py"


class SyntheticTutorialTests(unittest.TestCase):
    def test_tutorial_writes_finite_metrics_and_preview(self) -> None:
        """Given a temporary output root, the CLI writes finite metrics and a PNG."""
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir) / "tutorial"
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--out-dir",
                    str(out_dir),
                    "--seed",
                    "42",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            summary_path = out_dir / "synthetic_summary.csv"
            preview_path = out_dir / "synthetic_diagnostics.png"
            self.assertTrue(summary_path.is_file())
            self.assertTrue(preview_path.is_file())
            self.assertGreater(preview_path.stat().st_size, 1_000)

            with summary_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertGreaterEqual(len(rows), 30)
            metrics = {f"{row['section']}.{row['metric']}": row["value"] for row in rows}
            required = {
                "spatial.block_count_3x3",
                "spatial.block_count_4x4",
                "spatial.block_count_6x6",
                "variogram.raw_depth.n_eff",
                "variogram.linear_residual.n_eff",
                "aoa.in_aoa_fraction",
                "model.ok.r2",
                "model.rk.r2",
                "model.rf_no_opt_native.r2",
                "model.res_rf_no_opt_native.r2",
                "optical.odw_fraction_b5",
                "optical.cmi_nats",
                "optical.cmi_p_value",
                "conformal.naive_random.mean_coverage",
                "conformal.nested_block.mean_coverage",
                "conformal.nested_slope.mean_coverage",
            }
            self.assertTrue(required.issubset(metrics))
            for row in rows:
                if row["kind"] == "numeric":
                    self.assertTrue(math.isfinite(float(row["value"])), row["metric"])


if __name__ == "__main__":
    unittest.main()
