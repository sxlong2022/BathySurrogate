# BathySurrogate

Software and analysis pipeline for **Optical Negative Transfer, Prior Smoothing, and Spatial Validation in Turbid-Estuary Bathymetry**.

- **Journal:** *Estuarine, Coastal and Shelf Science* (2026, Under Review)
- **Repository:** https://github.com/sxlong2022/BathySurrogate
- **Corresponding author:** Xiaolong Song, `xlsong@tju.edu.cn`

## Overview

BathySurrogate is an open-source Python framework for bathymetric diagnosis and reconstruction in turbid coastal archipelagos. The ECSS study evaluates 19 geostatistical, optical, terrain, and generative models against 447 independent nautical chart soundings in the Shengsi Archipelago, Changjiang Estuary (`122.35–122.60°E`, `30.62–30.80°N`).

The pipeline combines Sentinel-2 Level-2A optical composites, GEBCO 2019–2024 priors, native 15-arcsec terrain diagnostics, spatially blocked cross-validation, buffered leave-one-out evaluation, Area of Applicability analysis, and conditional conformal uncertainty quantification. The S³GM generative model provides a diagnostic environmental surrogate conditioned within observational bounds.

## Verified ECSS Findings

- **Optical negative transfer:** 96% of sounding sites remain optically deep ($R_{\mathrm{rs}}(705\,\mathrm{nm}) > 0.025$) in the clearest-decile Sentinel-2 L2A composites. KSG conditional mutual information shows negligible Blue–Green signal beyond GEBCO ($I_{\mathrm{KSG}} = 0.005\text{--}0.011\,\mathrm{nats}$, $p_{\mathrm{Holm}} \ge 0.46$). Red and Red-Edge bands track suspended sediment plumes.
- **Native-terrain parity:** Native 15-arcsec terrain Random Forest (`rf_no_opt_native`) reaches $R^2 = 0.783$ and $\mathrm{MAE} = 4.42\,\mathrm{m}$. Regression Kriging (`rk`) reaches $R^2 = 0.785$ and $\mathrm{MAE} = 4.30\,\mathrm{m}$. Both models use no optical bands and outperform `IDW (power = 4)` and downsampled 64 × 64 surrogates.
- **Prior physics:** GEBCO error decomposition covers 2019–2024 releases, Type Identifier (TID) provenance, vertical datum offset, and sub-grid 15-arcsec slope smoothing.
- **Spatial validation:** The protocol uses 4 × 4 and 6 × 6 blocking, BLOO buffers of 0.5–3.0 km, and effective sample size $n_{\mathrm{eff}} = 5.4$. The AOA contains 63.3% of soundings and 95.4% of the 150 m water grid.
- **Conditional conformal UQ:** Three-way nested calibration preserves approximately 90% nominal coverage. Slope-normalized widths reduce flat-shelf $Q_1$ intervals by 32%.
- **S³GM diagnostic dichotomy:** Conditional anchor fidelity is $R^2 = 0.999$ ($n = 361$). Fold 0 spatial holdout performance is $R^2 = -0.272$, $\mathrm{MAE} = 7.64\,\mathrm{m}$ ($n = 100$).

## Authors and Affiliations

1. **Xiaolong Song** (corresponding author, `xlsong@tju.edu.cn`)
   - State Key Laboratory of Hydraulic Engineering Intelligent Construction and Operation, Tianjin University, Tianjin 300354, China
   - Institute for Sedimentation on River and Coastal Engineering, Tianjin University, Tianjin 300354, China
2. **Boliang Liu**
   - State Key Laboratory of Hydraulic Engineering Intelligent Construction and Operation, Tianjin University, Tianjin 300354, China
3. **Zhong Xiao**
   - State Key Laboratory of Hydraulic Engineering Intelligent Construction and Operation, Tianjin University, Tianjin 300354, China
4. **Haijue Xu**
   - State Key Laboratory of Hydraulic Engineering Intelligent Construction and Operation, Tianjin University, Tianjin 300354, China
   - Institute for Sedimentation on River and Coastal Engineering, Tianjin University, Tianjin 300354, China
5. **Yuchuan Bai**
   - State Key Laboratory of Hydraulic Engineering Intelligent Construction and Operation, Tianjin University, Tianjin 300354, China
   - Institute for Sedimentation on River and Coastal Engineering, Tianjin University, Tianjin 300354, China

## System Requirements

### Hardware

- GPU with CUDA support and at least 6 GB VRAM. The study used an NVIDIA GeForce RTX 2060 with 6 GB VRAM.
- Intel Core i9-10900K, 10 cores and 20 threads.
- 16 GB DDR4 RAM.
- At least 50 GB storage for imagery, intermediate arrays, and cartographic products.

### Software

- Windows 10 (64-bit) or Linux.
- Python 3.9.21.
- PyTorch 2.3.1 with CUDA 11.8.
- Conda for environment creation.

All local preprocessing, training, cross-validation, sampling, and statistical analyses ran on a single dedicated workstation, while Sentinel-2 L2A archiving and compositing ran on Google Earth Engine.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/sxlong2022/BathySurrogate.git
cd BathySurrogate
```

### 2. Create the environment

```bash
conda env create -f environment.yml
conda activate bathysurrogate
```

`environment.yml` preserves the pinned Supplementary Material Table S23 environment. It includes Python 3.9.21, PyTorch 2.3.1, CUDA 11.8, NumPy 1.24.4, SciPy 1.13.1, pandas 2.0.3, scikit-learn 1.6.0, netCDF4 1.7.2, Matplotlib 3.7.5, PyYAML 6.0.2, tqdm 4.65.2, joblib 1.4.2, Pillow 9.5.0, `earthengine-api >= 1.5.5`, and `einops >= 0.8.0`.

`statsmodels` is resolved by the workstation environment outside the pinned manifest, as documented in Supplementary Material Section F.1 for the quantile-regression fits of Appendix D.9.

### 3. Verify the installation

Run both test commands from the repository root:

```bash
python tests/quick_test.py
python -m unittest discover -s tests -p "test_*.py" -v
```

The quick test reports 6/6 checks. Test 6 verifies the public `geostatistics`, `spatial_diagnostics`, and `optical_diagnostics` exports. It also runs synthetic ordinary kriging, AOA, blocked conformal, SPM proxy, and optical feature-matrix checks.

## Project Structure

```text
.
|-- .gitignore
|-- bathysurrogate/
|   |-- __init__.py
|   |-- classic_models.py
|   |-- geostatistics.py
|   |-- gpu_memory.py
|   |-- main.py
|   |-- optical_diagnostics.py
|   |-- preprocessor.py
|   |-- s3gm_config.py
|   |-- s3gm_wrapper.py
|   |-- spatial_diagnostics.py
|   `-- utils.py
|-- CITATION.cff
|-- configs/
|   |-- classic_models.yaml
|   |-- figures.yaml
|   `-- s3gm_default.yaml
|-- data_acquisition_preprocessing.py
|-- environment.yml
|-- LICENSE
|-- miwc.py
|-- README.md
|-- run_bathymetry.py
|-- S3GM/
|   `-- Code/
|       |-- configs/
|       |   |-- __init__.py
|       |   `-- config.py
|       |-- LICENSE
|       |-- models/
|       |   |-- __init__.py
|       |   |-- ema.py
|       |   |-- fp16_util.py
|       |   |-- nn.py
|       |   |-- rpe.py
|       |   `-- unet_video.py
|       |-- run.sh
|       |-- sample_cy.py
|       |-- sample_kol.py
|       |-- sampler/
|       |   |-- __init__.py
|       |   |-- sample.py
|       |   |-- sampler.py
|       |   |-- sde.py
|       |   `-- utils.py
|       `-- trainer/
|           |-- __init__.py
|           |-- datasets.py
|           |-- loss.py
|           |-- train.py
|           `-- utils.py
|-- scripts/
|   |-- _common.py
|   |-- _e6_helpers.py
|   |-- build_oof_predictions.py
|   |-- build_rf_time_series.py
|   |-- compute_block_sensitivity.py
|   |-- compute_block_wilcoxon.py
|   |-- compute_strata_metrics.py
|   |-- compute_temporal_metrics.py
|   |-- extract_gee_s2_l2a_multiband.py
|   |-- generate_ablation_data_and_plot.py
|   |-- harmonize_ablation_experiment.py
|   |-- plot_all_figures.py
|   |-- plot_ecss_pipeline_fig2.py
|   |-- plot_figure_s2.py
|   |-- plot_figure_s3.py
|   |-- plot_figure3.py
|   |-- plot_figure4.py
|   |-- plot_figure5.py
|   |-- plot_figure6.py
|   |-- plot_figure7.py
|   |-- plot_stage_a_bathymetry_map.py
|   |-- plot_stage_a_diagnostics.py
|   |-- plot_stage_b_optical.py
|   |-- run_ecss_e0_e4_provenance_physics.py
|   |-- run_ecss_e1_spatial_leakage.py
|   |-- run_ecss_e2_e3_e5_geostats_uq.py
|   |-- run_ecss_e5_conditional_and_map.py
|   `-- run_ecss_e6_optical_mechanism.py
`-- tests/
    |-- quick_test.py
    |-- test_e6_optical_mechanism.py
    |-- test_geostatistics.py
    |-- test_plot_all_figures.py
    `-- test_spatial_diagnostics.py
```

## ECSS Reproduction Workflow

The following sequence follows Supplementary Material Table S24. All randomness uses seed 42. Run commands from the repository root.

### 1. Environment and tests

```bash
conda env create -f environment.yml
conda activate bathysurrogate
python tests/quick_test.py
python -m unittest discover -s tests -p "test_*.py" -v
```

### 2. Authenticate Earth Engine

```bash
earthengine authenticate
```

Set the Google Earth Engine project before Stage 1:

```python
ee.Initialize(project='YOUR_GEE_PROJECT_ID')
```

`scripts/extract_gee_s2_l2a_multiband.py` exports the six-band Sentinel-2 L2A composites used by the Stage B optical diagnostics.

### 3. Run the operational pipeline

```bash
python run_bathymetry.py --stage 1
python run_bathymetry.py --stage 1.5
python run_bathymetry.py --stage 1.8
python run_bathymetry.py --stage 2
python run_bathymetry.py --stage 3
python run_bathymetry.py --stage 4
python run_bathymetry.py --stage 5
```

### 4. Run the ECSS analyses

```bash
python scripts/run_ecss_e0_e4_provenance_physics.py
python scripts/run_ecss_e1_spatial_leakage.py
python scripts/run_ecss_e2_e3_e5_geostats_uq.py
python scripts/run_ecss_e5_conditional_and_map.py
python scripts/run_ecss_e6_optical_mechanism.py
```

### 5. Render the active ECSS figures

```bash
python scripts/plot_ecss_pipeline_fig2.py
python scripts/plot_stage_a_diagnostics.py
python scripts/plot_stage_b_optical.py
python scripts/plot_stage_a_bathymetry_map.py
python scripts/plot_figure_s2.py
```

These five generators produce Figures 2–8 and Figure S1. The unified runner executes the same sequence:

```bash
python scripts/plot_all_figures.py
```

Use the archived figure sequence with:

```bash
python scripts/plot_all_figures.py --legacy
```

The legacy sequence preserves `plot_figure3.py` through `plot_figure7.py`, followed by `plot_figure_s2.py` and `plot_figure_s3.py`.

## Data Root and Reporting Conventions

Derived data are excluded from version control. Set `BATHYSURROGATE_DATA_ROOT` to use an existing data tree:

```bash
export BATHYSURROGATE_DATA_ROOT=/path/to/data_tree
```

On Windows PowerShell:

```powershell
$env:BATHYSURROGATE_DATA_ROOT = "<data-root>"
```

When the variable is unset, the repository root is used.

- Benchmark metrics derive from out-of-fold predictions in `results/validation/oof_predictions_all_models.csv`.
- S³GM anchor and grid fidelity are in-sample diagnostics. Fold 0 holdout metrics are spatial out-of-fold diagnostics.
- Statistical inference uses 16 spatial blocks.
- The distance metric is written `IDW (power = 4)`. The symbol $p$ is reserved for statistical p-values and probability densities.
- Full-dataset reconstruction supports cartographic visualization.

## Configuration

Model hyperparameters and figure settings are externalized in YAML files.

### Random Forest configuration

`configs/classic_models.yaml` defines the operational surrogate parameters, including 500 trees, maximum depth 25, square-root feature sampling, and seed 42.

### S³GM configuration

`configs/s3gm_default.yaml` defines the VPSDE and DPS sampling parameters:

```yaml
sde_type: 'vpsde'
beta_min: 0.1
beta_max: 1000

sampling:
  alpha: 0.1
  gamma_spatial: 0.1
  inner_loop: 1
  snr: 0.01
```

### Figure configuration

`configs/figures.yaml` defines input contracts, output roots, domain geometry, model labels, ablation tiers, Random Forest settings, ECSS publication styling, and block-sensitivity fallbacks.

## Citation

If you use BathySurrogate in your research, please cite:

```bibtex
@article{song2026optical,
  title={Optical Negative Transfer, Prior Smoothing, and Spatial Validation in Turbid-Estuary Bathymetry},
  author={Song, Xiaolong and Liu, Boliang and Xiao, Zhong and Xu, Haijue and Bai, Yuchuan},
  journal={Estuarine, Coastal and Shelf Science},
  year={2026},
  note={Under Review}
}
```

Machine-readable citation metadata is available in `CITATION.cff`.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

## Contact and Issues

- GitHub Issues: https://github.com/sxlong2022/BathySurrogate/issues
- Maintainer: Xiaolong Song, `xlsong@tju.edu.cn`, Tianjin University
