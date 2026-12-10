"""Behavioral tests for CAGEO figure-runner selection."""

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
    def test_sequence_uses_active_cageo_generators(self) -> None:
        figures = _MODULE.select_figures()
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


if __name__ == "__main__":
    unittest.main()
