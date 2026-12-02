"""Regression tests for leakage-free geostatistical and calibration models."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bathysurrogate.geostatistics import (  # noqa: E402
    VariogramModel,
    coords_norm_to_utm_km,
    effective_sample_size,
    empirical_semivariogram,
    fit_variogram_wls,
    gam_spline_predict,
    isotonic_predict,
    log_depth_predict,
    ordinary_kriging_predict,
    regression_kriging_predict,
    universal_kriging_predict,
)


class CoordinateAndVariogramTests(unittest.TestCase):
    def test_coords_norm_to_utm_km_uses_row_column_order(self) -> None:
        coords = np.array([[0.0, 0.0], [1.0, 1.0], [0.5, 0.25]])
        expected = np.array([[0.0, 0.0], [23.948, 19.956], [5.987, 9.978]])
        np.testing.assert_allclose(coords_norm_to_utm_km(coords), expected)

    def test_empirical_semivariogram_bins_pairs(self) -> None:
        coords = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
        values = np.array([0.0, 1.0, 2.0, 4.0])
        lags, gamma, counts = empirical_semivariogram(
            coords, values, max_lag_km=4.5, n_lags=3
        )
        np.testing.assert_allclose(lags, [0.75, 2.25, 3.75])
        np.testing.assert_allclose(gamma, [0.5, 2.0, 6.25])
        np.testing.assert_array_equal(counts, [2, 2, 2])

    def test_fit_variogram_recovers_known_spherical_parameters(self) -> None:
        rng = np.random.default_rng(17)
        coords = rng.uniform(0.0, 25.0, size=(400, 2))
        distances = cdist(coords, coords)
        nugget, partial_sill, range_km = 0.4, 3.0, 8.0
        ratio = np.minimum(distances / range_km, 1.0)
        structure = 1.5 * ratio - 0.5 * ratio**3
        covariance = partial_sill * (1.0 - structure)
        np.fill_diagonal(covariance, nugget + partial_sill)
        covariance.flat[:: coords.shape[0] + 1] += 1e-8
        values = rng.multivariate_normal(np.zeros(coords.shape[0]), covariance)

        model = fit_variogram_wls(coords, values, max_lag_km=20.0, n_lags=16)

        self.assertEqual(model.model_type, "spherical")

        self.assertAlmostEqual(model.partial_sill, partial_sill, delta=1.0)
        self.assertAlmostEqual(model.nugget, nugget, delta=0.8)
        self.assertAlmostEqual(model.range_km, range_km, delta=3.0)
        self.assertTrue(0.0 < model.nugget_ratio < 0.5)
        self.assertTrue(np.isfinite(model.wls_sse))

    def test_fit_variogram_zero_variance_is_safe(self) -> None:
        coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        model = fit_variogram_wls(coords, np.full(3, 4.0))
        self.assertEqual(model.partial_sill, 0.0)
        self.assertEqual(model.nugget, 0.0)
        self.assertEqual(model.nugget_ratio, 0.0)
        self.assertEqual(model.wls_sse, 0.0)

    def test_effective_sample_size_respects_bounds(self) -> None:
        rng = np.random.default_rng(5)
        coords = rng.uniform(0.0, 10.0, size=(24, 2))
        independent = VariogramModel("spherical", 1.0, 0.0, 1.0, 1.0, 0.0)
        correlated = VariogramModel("spherical", 0.0, 1.0, 1000.0, 0.0, 0.0)
        n_independent = effective_sample_size(coords, independent)
        n_correlated = effective_sample_size(coords, correlated)
        self.assertAlmostEqual(n_independent, 24.0)
        self.assertGreaterEqual(n_correlated, 1.0)
        self.assertLess(n_correlated, 2.0)


class KrigingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.train_km = np.array(
            [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0], [1.0, 0.5]]
        )
        self.train_y = np.array([1.0, 2.0, 1.5, 3.0, 2.2])
        self.vario = VariogramModel("spherical", 0.1, 2.0, 5.0, 0.1 / 2.1, 0.0)

    def test_ordinary_kriging_interpolates_training_points(self) -> None:
        mean, variance = ordinary_kriging_predict(
            self.train_km, self.train_y, self.train_km, self.vario
        )
        np.testing.assert_allclose(mean, self.train_y, atol=1e-6)
        self.assertTrue(np.all(variance >= -1e-10))
        self.assertLess(float(np.max(variance)), 1e-4)

    def test_ordinary_kriging_preserves_constant_field(self) -> None:
        query = np.array([[0.5, 0.5], [3.0, 3.0]])
        mean, variance = ordinary_kriging_predict(
            self.train_km, np.full(5, 7.0), query, self.vario
        )
        np.testing.assert_allclose(mean, 7.0, atol=1e-8)
        self.assertTrue(np.all(np.isfinite(variance)))

    def test_ordinary_kriging_handles_duplicate_coordinates(self) -> None:
        train_km = np.vstack([self.train_km, self.train_km[0]])
        train_y = np.append(self.train_y, self.train_y[0])
        query = np.vstack([self.train_km, self.train_km[0]])
        mean, variance = ordinary_kriging_predict(train_km, train_y, query, self.vario)
        expected = np.append(self.train_y, self.train_y[0])
        np.testing.assert_allclose(mean, expected, atol=1e-6)
        self.assertTrue(np.all(np.isfinite(variance)))

    def test_ordinary_kriging_auto_variogram_matches_manual_training_fit(self) -> None:
        query = np.array([[0.4, 0.4], [1.5, 1.2]])
        automatic = ordinary_kriging_predict(self.train_km, self.train_y, query)
        manual = ordinary_kriging_predict(
            self.train_km,
            self.train_y,
            query,
            fit_variogram_wls(self.train_km, self.train_y),
        )
        np.testing.assert_allclose(automatic[0], manual[0])
        np.testing.assert_allclose(automatic[1], manual[1])

    def test_regression_kriging_beats_linear_drift_with_correlated_residuals(self) -> None:
        rng = np.random.default_rng(123)
        train_km = rng.uniform(0.0, 10.0, size=(140, 2))
        query_km = rng.uniform(0.0, 10.0, size=(90, 2))
        train_x = rng.normal(size=(140, 2))
        query_x = rng.normal(size=(90, 2))

        def field(coords: np.ndarray) -> np.ndarray:
            return 3.0 * np.sin(coords[:, 0] / 2.5) * np.cos(coords[:, 1] / 3.0)

        def trend(features: np.ndarray) -> np.ndarray:
            return 4.0 + 1.5 * features[:, 0] - 0.7 * features[:, 1]

        train_y = trend(train_x) + field(train_km) + rng.normal(0.0, 0.05, 140)
        query_true = trend(query_x) + field(query_km)
        linear_pred = LinearRegression().fit(train_x, train_y).predict(query_x)
        rk_pred, _ = regression_kriging_predict(
            train_km, train_x, train_y, query_km, query_x
        )
        linear_rmse = float(np.sqrt(np.mean((linear_pred - query_true) ** 2)))
        rk_rmse = float(np.sqrt(np.mean((rk_pred - query_true) ** 2)))
        self.assertLess(rk_rmse, 0.7 * linear_rmse)

    def test_regression_kriging_matches_manual_train_only_fit(self) -> None:
        rng = np.random.default_rng(11)
        train_km = rng.uniform(0.0, 8.0, size=(70, 2))
        query_km = rng.uniform(0.0, 8.0, size=(12, 2))
        train_x = rng.normal(size=(70, 2))
        query_x = rng.normal(size=(12, 2))
        train_y = 2.0 + train_x[:, 0] + np.sin(train_km[:, 0] / 2.0)
        actual, actual_var = regression_kriging_predict(
            train_km, train_x, train_y, query_km, query_x
        )
        drift = LinearRegression().fit(train_x, train_y)
        residual = train_y - drift.predict(train_x)
        vario = fit_variogram_wls(train_km, residual)
        residual_mean, expected_var = ordinary_kriging_predict(
            train_km, residual, query_km, vario
        )
        np.testing.assert_allclose(actual, drift.predict(query_x) + residual_mean)
        np.testing.assert_allclose(actual_var, expected_var)

    def test_universal_kriging_returns_finite_predictions(self) -> None:
        rng = np.random.default_rng(21)
        train_km = rng.uniform(0.0, 10.0, size=(80, 2))
        query_km = rng.uniform(0.0, 10.0, size=(15, 2))
        train_g = rng.uniform(0.0, 30.0, size=80)
        query_g = rng.uniform(0.0, 30.0, size=15)
        train_y = 1.0 + 0.4 * train_g + 0.2 * train_km[:, 0] + np.cos(train_km[:, 1])
        pred, variance = universal_kriging_predict(
            train_km, train_g, train_y, query_km, query_g
        )
        self.assertEqual(pred.shape, (15,))
        self.assertEqual(variance.shape, (15,))
        self.assertTrue(np.all(np.isfinite(pred)))
        self.assertTrue(np.all(np.isfinite(variance)))


class CalibrationTests(unittest.TestCase):
    def test_gam_spline_returns_finite_predictions(self) -> None:
        rng = np.random.default_rng(31)
        train_km = rng.uniform(0.0, 10.0, size=(90, 2))
        query_km = rng.uniform(0.0, 10.0, size=(20, 2))
        train_g = rng.uniform(0.0, 40.0, size=90)
        query_g = rng.uniform(0.0, 40.0, size=20)
        train_y = 2.0 + np.sqrt(train_g) + np.sin(train_km[:, 0]) + train_km[:, 1] / 10.0
        pred = gam_spline_predict(train_km, train_g, train_y, query_km, query_g)
        self.assertEqual(pred.shape, (20,))
        self.assertTrue(np.all(np.isfinite(pred)))

    def test_isotonic_is_monotone_and_clips(self) -> None:
        train_g = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        train_y = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
        query_g = np.array([-1.0, 0.5, 2.5, 10.0])
        pred = isotonic_predict(train_g, train_y, query_g)
        self.assertTrue(np.all(np.diff(pred) >= -1e-12))
        self.assertEqual(pred[0], isotonic_predict(train_g, train_y, np.array([0.0]))[0])
        self.assertEqual(pred[-1], isotonic_predict(train_g, train_y, np.array([4.0]))[0])

    def test_log_depth_recovers_power_law(self) -> None:
        train_g = np.linspace(0.0, 20.0, 60)
        query_g = np.linspace(0.5, 19.5, 25)
        train_y = 3.0 * (train_g + 1.0) ** 1.2 - 1.0
        expected = 3.0 * (query_g + 1.0) ** 1.2 - 1.0
        np.testing.assert_allclose(
            log_depth_predict(train_g, train_y, query_g), expected, rtol=1e-10, atol=1e-10
        )


if __name__ == "__main__":
    unittest.main()
