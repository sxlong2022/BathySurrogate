"""Behavioral tests for CAGEO and archived legacy figure-runner selection."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

_MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "plot_all_figures.py"
_SPEC = importlib.util.spec_from_file_location("bathysurrogate_plot_all_figures", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


class FigureSequenceTests(unittest.TestCase):
    def test_default_sequence_uses_active_cageo_generators(self) -> None:
        figures = _MODULE.select_figures(False)
        self.assertEqual(
            tuple(script for _, script in figures),
            (
                "plot_pipeline_fig2.py",
                "plot_stage_a_diagnostics.py",
                "plot_stage_b_optical.py",
                "plot_stage_a_bathymetry_map.py",
                "plot_figure_s1.py",
            ),
        )

    def test_legacy_sequence_preserves_archived_generators(self) -> None:
        figures = _MODULE.select_figures(True)
        self.assertEqual(
            tuple(script for _, script in figures),
            (
                "legacy/plot_figure3.py",
                "legacy/plot_figure4.py",
                "legacy/plot_figure5.py",
                "legacy/plot_figure6.py",
                "legacy/plot_figure7.py",
                "legacy/plot_figure_s3.py",
            ),
        )

    def test_legacy_flag_selects_legacy_sequence(self) -> None:
        args = _MODULE.parse_args(["--legacy"])
        self.assertTrue(args.legacy)
        self.assertEqual(_MODULE.select_figures(args.legacy), tuple(_MODULE.FIGURES))


if __name__ == "__main__":
    unittest.main()
