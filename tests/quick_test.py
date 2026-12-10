#!/usr/bin/env python3
# noqa: SIZE_OK - single-entry installation smoke test required by the release workflow
"""
Quick Test Script for BathySurrogate

This script performs verification tests to ensure the BathySurrogate framework
is correctly installed and configured. It tests:
1. Module imports (NumPy, PyYAML, PyTorch, scikit-learn, bathysurrogate)
2. GPU availability (CUDA detection and memory reporting)
3. Basic Random Forest surrogate functionality (training & prediction)
4. YAML configuration file loading and validation
5. S3GM model wrapper configuration initialization
6. CAGEO diagnostic module exports and synthetic geostatistics, spatial, and optical checks

Usage:
    python tests/quick_test.py

Expected runtime: < 30 seconds
"""

import sys
import os
from pathlib import Path

# Safe stdout encoding handling for Windows cross-platform compatibility
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

def print_header(text):
    """Print formatted section header"""
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}")

def print_test(name, passed, message=""):
    """Print test result safely across all operating systems and encodings"""
    status = "[PASS]" if passed else "[FAIL]"
    print(f"{status}: {name}")
    if message:
        print(f"       {message}")

def test_imports():
    """Test 1: Verify all required modules can be imported"""
    print_header("Test 1: Module Imports")
    
    tests = []
    
    # Test core scientific computing libraries
    try:
        import numpy as np
        tests.append(("NumPy", True, f"version {np.__version__}"))
    except ImportError as e:
        tests.append(("NumPy", False, str(e)))
    
    try:
        import yaml
        tests.append(("PyYAML", True, ""))
    except ImportError as e:
        tests.append(("PyYAML", False, str(e)))
    
    # Test PyTorch
    try:
        import torch
        tests.append(("PyTorch", True, f"version {torch.__version__}"))
    except ImportError as e:
        tests.append(("PyTorch", False, str(e)))
    
    # Test scikit-learn
    try:
        import sklearn
        tests.append(("scikit-learn", True, f"version {sklearn.__version__}"))
    except ImportError as e:
        tests.append(("scikit-learn", False, str(e)))
    
    # Test BathySurrogate package modules (with fallback for GEE dependency)
    try:
        from bathysurrogate import classic_models
        tests.append(("bathysurrogate.classic_models", True, ""))
    except ImportError as e:
        tests.append(("bathysurrogate.classic_models", False, str(e)))
    
    try:
        from bathysurrogate import preprocessor
        tests.append(("bathysurrogate.preprocessor", True, ""))
    except ImportError as e:
        if "ee" in str(e):
            tests.append(("bathysurrogate.preprocessor (GEE warning)", True, "Note: 'ee' module optional for offline testing"))
        else:
            tests.append(("bathysurrogate.preprocessor", False, str(e)))
    
    try:
        from bathysurrogate import s3gm_wrapper
        tests.append(("bathysurrogate.s3gm_wrapper", True, ""))
    except ImportError as e:
        if "ee" in str(e):
            tests.append(("bathysurrogate.s3gm_wrapper (GEE warning)", True, "Note: 'ee' module optional for offline testing"))
        else:
            tests.append(("bathysurrogate.s3gm_wrapper", False, str(e)))
    
    try:
        from bathysurrogate import s3gm_config
        tests.append(("bathysurrogate.s3gm_config", True, ""))
    except ImportError as e:
        tests.append(("bathysurrogate.s3gm_config", False, str(e)))
    
    try:
        from bathysurrogate import utils
        tests.append(("bathysurrogate.utils", True, ""))
    except ImportError as e:
        if "ee" in str(e):
            tests.append(("bathysurrogate.utils (GEE warning)", True, "Note: 'ee' module optional for offline testing"))
        else:
            tests.append(("bathysurrogate.utils", False, str(e)))
    
    # Print results
    for name, passed, message in tests:
        print_test(name, passed, message)
    
    return all(passed for _, passed, _ in tests)

def test_gpu():
    """Test 2: Check GPU availability (optional)"""
    print_header("Test 2: GPU Availability (Optional)")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            memory_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            print_test("CUDA GPU", True, 
                      f"{device_name}, {memory_gb:.1f} GB memory")
            return True
        else:
            print_test("CUDA GPU", False, 
                      "No GPU detected. Framework will run on CPU (slower)")
            print("       Note: GPU with >=6GB VRAM recommended for S3GM")
            return True  # Not a critical failure
    except Exception as e:
        print_test("GPU Check", False, str(e))
        return True  # Not a critical failure

def test_random_forest():
    """Test 3: Test basic Random Forest functionality"""
    print_header("Test 3: Random Forest Functionality")
    
    try:
        import numpy as np
        from sklearn.ensemble import RandomForestRegressor
        
        # Generate synthetic data
        np.random.seed(42)
        X_train = np.random.rand(100, 7)  # 7 baseline spectral features
        y_train = np.random.rand(100) * 50  # Depths 0-50m
        X_test = np.random.rand(20, 7)
        
        # Train RF model
        rf = RandomForestRegressor(
            n_estimators=10,  # Small for quick test
            max_depth=5,
            random_state=42
        )
        rf.fit(X_train, y_train)
        
        # Make predictions
        predictions = rf.predict(X_test)
        
        # Verify predictions are reasonable
        if len(predictions) == 20 and np.all(np.isfinite(predictions)):
            print_test("RF Training & Prediction", True, 
                      f"Predicted depths: {predictions[0]:.2f}m (example)")
            return True
        else:
            print_test("RF Training & Prediction", False, 
                      "Invalid predictions")
            return False
            
    except Exception as e:
        print_test("RF Training & Prediction", False, str(e))
        return False

def test_config_loading():
    """Test 4: Test configuration file loading"""
    print_header("Test 4: Configuration File Loading")
    
    try:
        import yaml
        
        # Test classic models config
        config_path = Path(__file__).parent.parent / "configs" / "classic_models.yaml"
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            if 'rf_params' in config:
                n_est = config['rf_params'].get('model_params', {}).get('n_estimators', 'N/A')
                print_test("classic_models.yaml", True, 
                          f"n_estimators={n_est}")
            else:
                print_test("classic_models.yaml", False, 
                          "Missing 'rf_params' section")
                return False
        else:
            print_test("classic_models.yaml", False, "File not found")
            return False
        
        # Test S3GM config
        config_path = Path(__file__).parent.parent / "configs" / "s3gm_default.yaml"
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            if 'beta_max' in config and 'sampling' in config:
                alpha = config['sampling'].get('alpha', 'N/A')
                beta_max = config.get('beta_max', 'N/A')
                print_test("s3gm_default.yaml", True, 
                          f"alpha={alpha}, beta_max={beta_max}")
            else:
                print_test("s3gm_default.yaml", False, 
                          "Missing required parameters (beta_max or sampling)")
                return False
        else:
            print_test("s3gm_default.yaml", False, "File not found")
            return False
        
        return True
        
    except Exception as e:
        print_test("Configuration Loading", False, str(e))
        return False

def test_s3gm_wrapper():
    """Test 5: Test S3GM wrapper initialization"""
    print_header("Test 5: S3GM Wrapper Initialization")
    
    try:
        from bathysurrogate.s3gm_config import S3GMConfig
        
        # Create minimal config
        config = S3GMConfig(
            num_components=5,
            image_size=64,
            num_frames=6,
            beta_max=1000
        )
        
        print_test("S3GMConfig Creation", True, 
                  f"components={config.num_components}, size={config.image_size}x{config.image_size}")
        
        # Note: Full S3GM model initialization requires checkpoint loading and GPU allocation.
        # The configuration dataclass test is sufficient for installation verification.
        print("       Note: Full S3GM sampling execution verified via run_bathymetry.py --stage 2")
        
        return True
        
    except Exception as e:
        print_test("S3GM Wrapper", False, str(e))
        return False


def test_cageo_diagnostics():
    """Test 6: Verify CAGEO diagnostic exports and synthetic smoke workflows."""
    print_header("Test 6: CAGEO Diagnostic Modules")
    passed = True

    try:
        import numpy as np
        import bathysurrogate
        from bathysurrogate import geostatistics, optical_diagnostics, spatial_diagnostics

        modules = {
            "geostatistics": geostatistics,
            "spatial_diagnostics": spatial_diagnostics,
            "optical_diagnostics": optical_diagnostics,
        }
        missing = [name for name, module in modules.items()
                   if name not in bathysurrogate.__all__
                   or getattr(bathysurrogate, name, None) is not module]
        if missing:
            print_test("Public diagnostic exports", False, f"Missing or incorrect: {missing}")
            return False
        print_test("Public diagnostic exports", True, ", ".join(modules))
    except (ImportError, AttributeError) as exc:
        print_test("Public diagnostic exports", False, str(exc))
        return False

    try:
        train_km = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0],
                             [2.0, 2.0], [1.0, 0.5]])
        train_y = np.array([1.0, 2.0, 1.5, 3.0, 2.2])
        vario = geostatistics.VariogramModel("spherical", 0.1, 2.0, 5.0, 0.1 / 2.1, 0.0)
        pred, variance = geostatistics.ordinary_kriging_predict(train_km, train_y, train_km, vario)
        valid = (pred.shape == train_y.shape and np.allclose(pred, train_y, atol=1e-6)
                 and np.all(np.isfinite(variance)))
        print_test("Geostatistics smoke check", valid, "ordinary kriging interpolates synthetic soundings")
        passed = passed and valid
    except (ValueError, TypeError, RuntimeError, ArithmeticError) as exc:
        print_test("Geostatistics smoke check", False, str(exc))
        passed = False

    try:
        rng = np.random.default_rng(42)
        train_x = rng.normal(size=(60, 3))
        query_x = np.vstack([train_x[:5], np.full((1, 3), 20.0)])
        aoa = spatial_diagnostics.compute_aoa_dissimilarity(train_x, query_x)
        y_pred = np.zeros(30)
        y_true = np.arange(1.0, 31.0)
        fold_ids = np.repeat(np.arange(5), 6)
        conformal = spatial_diagnostics.block_aware_conformal_uq(
            y_true, y_pred, fold_ids, fold_ids, alpha=0.10)
        valid = (aoa["in_aoa"].shape == (6,) and not aoa["in_aoa"][-1]
                 and conformal["lower"].shape == (30,)
                 and np.isfinite(conformal["mean_width"]) and conformal["mean_width"] > 0.0)
        print_test("Spatial diagnostics smoke check", valid, "AOA screening and blocked conformal intervals")
        passed = passed and valid
    except (ValueError, TypeError, RuntimeError, ArithmeticError) as exc:
        print_test("Spatial diagnostics smoke check", False, str(exc))
        passed = False

    try:
        bands = {
            "B2": np.array([0.04, 0.08, 0.09]),
            "B3": np.array([0.05, 0.10, 0.12]),
            "B4": np.array([0.02, 0.05, 0.12]),
            "B5": np.array([0.01, 0.04, 0.11]),
            "B8A": np.array([0.005, 0.02, 0.04]),
            "B11": np.array([0.002, 0.01, 0.02]),
        }
        proxies = optical_diagnostics.compute_spm_proxies(bands)
        summary = optical_diagnostics.summarize_spm_proxies(bands)
        matrix, names = optical_diagnostics.build_optical_feature_matrix(bands, "full_spectrum")
        valid = (np.isclose(proxies["B4_B3"][0], 0.4)
                 and np.isclose(summary.odw_fraction_b5, 2.0 / 3.0)
                 and matrix.shape == (3, 13) and len(names) == 13)
        print_test("Optical diagnostics smoke check", valid, "SPM proxies, ODW fraction, and full-spectrum features")
        passed = passed and valid
    except (ValueError, TypeError, RuntimeError, ArithmeticError) as exc:
        print_test("Optical diagnostics smoke check", False, str(exc))
        passed = False

    return passed
def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("  BathySurrogate Verification Test Suite")
    print("="*60)
    print("\nThis test verifies basic framework functionality.")
    print("Expected runtime: < 30 seconds\n")
    
    results = []
    
    # Run tests
    results.append(("Module Imports", test_imports()))
    results.append(("GPU Availability", test_gpu()))
    results.append(("Random Forest", test_random_forest()))
    results.append(("Configuration Loading", test_config_loading()))
    results.append(("S3GM Wrapper", test_s3gm_wrapper()))
    results.append(("CAGEO Diagnostics", test_cageo_diagnostics()))
    
    # Summary
    print_header("Test Summary")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        print(f"{status} {name}")
    
    print(f"\nResults: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n[PASS] All tests passed! BathySurrogate is ready to use.")
        print("\nNext steps:")
        print("  1. Update GEE credentials in data_acquisition_preprocessing.py")
        print("  2. Prepare input datasets (Sentinel-2, GEBCO grids, nautical chart soundings)")
        print("  3. Run: python run_bathymetry.py --stage 1.5 (Train surrogate model)")
        return 0
    else:
        print("\n[FAIL] Some tests failed. Please check the error messages above.")
        print("\nTroubleshooting:")
        print("  - Ensure conda environment is activated: conda activate bathysurrogate")
        print("  - Reinstall dependencies: conda env update -f environment.yml")
        print("  - Report issues: https://github.com/sxlong2022/BathySurrogate/issues")
        return 1

if __name__ == "__main__":
    sys.exit(main())
