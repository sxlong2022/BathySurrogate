"""Unit tests for Stage B (E6) optical diagnostics and KSG CMI."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

_MOD_PATH = Path(__file__).resolve().parents[1] / "bathysurrogate" / "optical_diagnostics.py"
_SPEC = importlib.util.spec_from_file_location("bathysurrogate_optical_diagnostics", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)

OpticalDiagnosticsError = _MOD.OpticalDiagnosticsError
build_optical_feature_matrix = _MOD.build_optical_feature_matrix
cmi_permutation_test = _MOD.cmi_permutation_test
compute_spm_proxies = _MOD.compute_spm_proxies
ksg_conditional_mi = _MOD.ksg_conditional_mi
lyzenga_fit_predict = _MOD.lyzenga_fit_predict
stumpf_fit_predict = _MOD.stumpf_fit_predict
summarize_spm_proxies = _MOD.summarize_spm_proxies


class SpmProxyTests(unittest.TestCase):
    def test_spm_proxies_and_odw_fractions_match_analytic_values(self) -> None:
        bands = {
            "B2": np.array([0.04, 0.08, 0.09]),
            "B3": np.array([0.05, 0.10, 0.12]),
            "B4": np.array([0.02, 0.05, 0.12]),
            "B5": np.array([0.01, 0.04, 0.11]),
            "B8A": np.array([0.005, 0.02, 0.04]),
            "B11": np.array([0.002, 0.01, 0.02]),
        }
        proxies = compute_spm_proxies(bands)
        self.assertAlmostEqual(float(proxies["B4_B3"][0]), 0.4, places=6)
        self.assertAlmostEqual(float(proxies["NDTI"][2]), 0.0, places=6)
        summary = summarize_spm_proxies(bands)
        self.assertAlmostEqual(summary.odw_fraction_b5, 2.0 / 3.0, places=6)
        self.assertAlmostEqual(summary.odw_fraction_b4, 2.0 / 3.0, places=6)

    def test_feature_matrix_shapes_and_nan_rejection(self) -> None:
        bands = {k: np.full(12, 0.05) for k in ("B2", "B3", "B4", "B5", "B8A", "B11")}
        mat, names = build_optical_feature_matrix(bands, "full_spectrum")
        self.assertEqual(mat.shape, (12, len(names)))
        self.assertEqual(len(names), 13)
        bad = dict(bands)
        bad["B4"] = np.array([0.05] * 11 + [np.nan])
        with self.assertRaises(OpticalDiagnosticsError):
            compute_spm_proxies(bad)


class OpticalModelTests(unittest.TestCase):
    def test_lyzenga_and_stumpf_recover_exact_synthetic_relations(self) -> None:
        rng = np.random.default_rng(7)
        b3 = rng.uniform(0.05, 0.12, size=80)
        b2 = rng.uniform(0.03, 0.10, size=80)
        bands_tr = {"B2": b2[:60], "B3": b3[:60]}
        bands_qu = {"B2": b2[60:], "B3": b3[60:]}

        z_lyz = 5.0 - 12.0 * np.log(b2) + 8.0 * np.log(b3)
        pred_lyz = lyzenga_fit_predict(bands_tr, z_lyz[:60], bands_qu)
        self.assertTrue(np.allclose(pred_lyz, z_lyz[60:], atol=1e-6))

        ratio = np.log(1000.0 * b2) / np.log(1000.0 * b3)
        z_st = -10.0 + 35.0 * ratio
        pred_st = stumpf_fit_predict(bands_tr, z_st[:60], bands_qu)
        self.assertTrue(np.allclose(pred_st, z_st[60:], atol=1e-6))


class KsgCmiTests(unittest.TestCase):
    def test_ksg_cmi_separates_conditional_independence_from_dependence(self) -> None:
        rng = np.random.default_rng(123)
        n = 450
        g = rng.normal(0.0, 1.0, size=n)
        # Conditionally independent given g: both driven only by g + independent noise
        z_ind = 0.85 * g + 0.4 * rng.normal(size=n)
        x_ind = 0.80 * g + 0.5 * rng.normal(size=n)
        res_ind = cmi_permutation_test(z_ind, x_ind, g, k=5, n_permutations=80, seed=11)
        self.assertLess(abs(res_ind["cmi_nats"]), 0.08)
        self.assertGreater(res_ind["p_value"], 0.05)

        # Conditionally dependent given g: shared latent eps_shared
        eps_shared = rng.normal(size=n)
        z_dep = 0.7 * g + 0.7 * eps_shared + 0.2 * rng.normal(size=n)
        x_dep = 0.6 * g + 0.7 * eps_shared + 0.2 * rng.normal(size=n)
        cmi_dep = ksg_conditional_mi(z_dep, x_dep, g, k=5, jitter_seed=19)
        res_dep = cmi_permutation_test(z_dep, x_dep, g, k=5, n_permutations=80, seed=19)
        self.assertGreater(cmi_dep, 0.35)
        self.assertLess(res_dep["p_value"], 0.02)


if __name__ == "__main__":
    unittest.main()
