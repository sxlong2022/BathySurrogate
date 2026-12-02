"""Behavioral tests for native GEBCO diagnostics and conformal uncertainty."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bathysurrogate.spatial_diagnostics import (  # noqa: E402
    NativeGebcoGrid,
    block_aware_conformal_uq,
    compute_aoa_dissimilarity,
    load_native_gebco_grid,
    naive_random_conformal_uq,
    sample_native_gebco_features,
)


class NativeGebcoGridTests(unittest.TestCase):
    def test_planar_ramp_has_analytical_slope_and_zero_curvature(self) -> None:
        """Given a planar elevation ramp, terrain derivatives match analytic values."""
        lat = np.linspace(30.70, 30.72, 5)[::-1]
        lon = np.linspace(122.45, 122.47, 6)[::-1]
        mid_lat = np.deg2rad(30.71)
        y_m = (lat - 30.71) * 111_320.0
        x_m = (lon - 122.46) * 111_320.0 * np.cos(mid_lat)
        elev = 10.0 + 0.01 * y_m[:, None] + 0.02 * x_m[None, :]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ramp.nc"
            with netCDF4.Dataset(path, "w") as dataset:
                dataset.createDimension("lat", lat.size)
                dataset.createDimension("lon", lon.size)
                dataset.createVariable("lat", "f8", ("lat",))[:] = lat
                dataset.createVariable("lon", "f8", ("lon",))[:] = lon
                dataset.createVariable("elevation", "f8", ("lat", "lon"))[:] = elev

            grid = load_native_gebco_grid(path)

        self.assertTrue(np.all(np.diff(grid.lat) > 0.0))
        self.assertTrue(np.all(np.diff(grid.lon) > 0.0))
        expected_slope = np.hypot(0.01, 0.02)
        np.testing.assert_allclose(
            grid.slope_m_per_m[1:-1, 1:-1], expected_slope, rtol=1e-10
        )
        np.testing.assert_allclose(
            grid.slope_m_per_km[1:-1, 1:-1], expected_slope * 1000.0, rtol=1e-10
        )
        np.testing.assert_allclose(grid.laplacian[1:-1, 1:-1], 0.0, atol=1e-12)
        dy_m = abs(lat[1] - lat[0]) * 111_320.0
        dx_m = abs(lon[1] - lon[0]) * 111_320.0 * np.cos(mid_lat)
        expected_std = np.sqrt(2.0 / 3.0) * np.hypot(0.01 * dy_m, 0.02 * dx_m)
        np.testing.assert_allclose(grid.local_std_3x3[1:-1, 1:-1], expected_std, rtol=1e-10)
        sorted_elev = elev[::-1, ::-1]
        np.testing.assert_allclose(grid.depth_clipped, np.maximum(-sorted_elev, 0.0))

    def test_land_and_mixed_coast_cells_flag_neighbors(self) -> None:
        """Given coastal land cells and aligned TID grid, the 3x3 flag marks neighbors."""
        lat = np.linspace(30.70, 30.74, 5)
        lon = np.linspace(122.45, 122.49, 5)
        elev = np.full((5, 5), -10.0)
        elev[2, 2] = 2.0
        elev[0, 4] = 0.0
        tid = np.ones((5, 5), dtype=float)
        tid[2, 2] = 0.0
        tid[0, 4] = 0.0

        with tempfile.TemporaryDirectory() as tmp:
            elev_path = Path(tmp) / "elev.nc"
            tid_path = Path(tmp) / "tid.nc"
            with netCDF4.Dataset(elev_path, "w") as dataset:
                dataset.createDimension("lat", lat.size)
                dataset.createDimension("lon", lon.size)
                dataset.createVariable("lat", "f8", ("lat",))[:] = lat
                dataset.createVariable("lon", "f8", ("lon",))[:] = lon
                dataset.createVariable("elevation", "f8", ("lat", "lon"))[:] = elev
            with netCDF4.Dataset(tid_path, "w") as dataset:
                dataset.createDimension("lat", lat.size)
                dataset.createDimension("lon", lon.size)
                dataset.createVariable("lat", "f8", ("lat",))[:] = lat
                dataset.createVariable("lon", "f8", ("lon",))[:] = lon
                dataset.createVariable("tid", "f8", ("lat", "lon"))[:] = tid

            grid = load_native_gebco_grid(elev_path, tid_path)

        self.assertEqual(grid.mixed_coast_flag[2, 2], 1)
        self.assertEqual(grid.mixed_coast_flag[1, 1], 1)
        self.assertEqual(grid.mixed_coast_flag[0, 0], 0)
        self.assertEqual(grid.mixed_coast_flag[0, 4], 1)
        self.assertEqual(grid.mixed_coast_flag[1, 3], 1)
        np.testing.assert_array_equal(grid.tid, tid)
    def test_sampling_uses_north_up_normalized_coordinates(self) -> None:
        """Given normalized coordinates, sampling maps y=0 to north and x=0 to west."""
        lat = np.array([30.70, 30.72])
        lon = np.array([122.45, 122.47])
        depth = 10.0 + 100.0 * (lat[:, None] - 30.70) + 1000.0 * (lon[None, :] - 122.45)
        zeros = np.zeros_like(depth)
        grid = NativeGebcoGrid(
            lat=lat,
            lon=lon,
            elev=-depth,
            depth_clipped=depth,
            tid=np.array([[1.0, 2.0], [3.0, 4.0]]),
            slope_m_per_m=zeros,
            slope_m_per_km=zeros,
            laplacian=zeros,
            local_std_3x3=zeros,
            mixed_coast_flag=np.zeros_like(depth, dtype=np.uint8),
            attrs={
                "source": "synthetic",
                "tid_source": None,
                "extent": (122.35, 30.62, 122.60, 30.80),
                "width_km": 23.948,
                "height_km": 19.956,
                "dy_m": 1.0,
                "dx_m": 1.0,
            },
        )

        samples = sample_native_gebco_features(
            grid, np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]),
            extent=(122.45, 30.70, 122.47, 30.72),
        )

        np.testing.assert_allclose(samples["depth_clipped"], [12.0, 21.0, 30.0])
        np.testing.assert_allclose(samples["depth_nearest"][0], 12.0)
        np.testing.assert_allclose(samples["depth_nearest"][2], 30.0)
        np.testing.assert_allclose(samples["tid"][[0, 2]], [3.0, 2.0])
        self.assertIn(samples["tid"][1], (1.0, 4.0))


class AreaOfApplicabilityTests(unittest.TestCase):
    def test_shifted_query_is_outside_aoa(self) -> None:
        """Given training data near zero, a shifted query exceeds the AOA threshold."""
        rng = np.random.default_rng(7)
        train = rng.normal(size=(300, 3))
        query = np.vstack([train[:10], np.full((1, 3), 25.0)])

        result = compute_aoa_dissimilarity(train, query)

        self.assertEqual(result["di_train"].shape, (300,))
        self.assertEqual(result["in_aoa"].shape, (11,))
        self.assertGreater(result["di_query"][-1], result["di_threshold"])
        self.assertFalse(result["in_aoa"][-1])


class ConformalUncertaintyTests(unittest.TestCase):
    def test_each_fold_quantile_excludes_its_held_out_rows(self) -> None:
        """Given five folds, each interval uses only calibration scores from other folds."""
        y_pred = np.zeros(30)
        y_true = np.arange(1.0, 31.0)
        fold_ids = np.repeat(np.arange(5), 6)
        block_ids = fold_ids.copy()

        result = block_aware_conformal_uq(y_true, y_pred, fold_ids, block_ids, alpha=0.10)

        for fold in range(5):
            calibration = np.sort(y_true[fold_ids != fold])
            rank = int(np.ceil((calibration.size + 1) * 0.90))
            expected_q = calibration[min(rank, calibration.size) - 1]
            held_out = fold_ids == fold
            np.testing.assert_allclose(result["lower"][held_out], -expected_q)
            np.testing.assert_allclose(result["upper"][held_out], expected_q)
        np.testing.assert_allclose(result["width"], result["upper"] - result["lower"])

    def test_gaussian_residuals_reach_nominal_coverage(self) -> None:
        """Given Gaussian residuals, blocked conformal coverage stays near 90 percent."""
        rng = np.random.default_rng(42)
        size = 5_000
        fold_ids = np.arange(size) % 5
        y_pred = np.full(size, 10.0)
        y_true = y_pred + rng.normal(size=size)

        result = block_aware_conformal_uq(y_true, y_pred, fold_ids, fold_ids)

        self.assertGreater(result["mean_coverage"], 0.87)
        self.assertLess(result["mean_coverage"], 0.93)
        self.assertGreater(result["mean_width"], 0.0)
        self.assertTrue(np.isfinite(result["mean_winkler"]))

    def test_gradient_normalized_widths_track_heteroscedastic_scale(self) -> None:
        """Given increasing residual scale, normalized intervals widen with that scale."""
        rng = np.random.default_rng(123)
        size = 4_000
        scales = np.linspace(0.5, 2.5, size)
        fold_ids = np.arange(size) % 5
        y_pred = np.zeros(size)
        y_true = rng.normal(size=size) * scales

        result = block_aware_conformal_uq(
            y_true, y_pred, fold_ids, fold_ids, scale_factors=scales
        )

        self.assertGreater(result["mean_coverage"], 0.87)
        self.assertLess(result["mean_coverage"], 0.93)
        self.assertLess(np.mean(result["width"][:400]), np.mean(result["width"][-400:]))

    def test_random_conformal_reaches_nominal_coverage(self) -> None:
        """Given Gaussian residuals, random five-fold conformal coverage stays near 90 percent."""
        rng = np.random.default_rng(99)
        size = 3_000
        y_pred = np.zeros(size)
        y_true = rng.normal(size=size)

        result = naive_random_conformal_uq(y_true, y_pred, seed=42)

        self.assertGreater(result["mean_coverage"], 0.87)
        self.assertLess(result["mean_coverage"], 0.93)


if __name__ == "__main__":
    unittest.main()
