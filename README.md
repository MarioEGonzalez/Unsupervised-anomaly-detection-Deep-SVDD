# Unsupervised Anomaly Detection with Deep SVDD for Offshore Jacket Structures

Repository associated with the study:

**Healthy-Only Vibration-Based Unsupervised Structural Damage Detection in an Offshore Wind Turbine Jacket-Type Support Structure Using Deep SVDD**

This repository contains the main scripts, experiment configuration, and statistical/result files used to reproduce the healthy-only anomaly-detection workflow evaluated in the study.

## Method overview

The workflow includes:

- Experimental vibration signals from an offshore wind turbine jacket-type support structure.
- Eight triaxial accelerometers providing 24 acceleration channels.
- STFT log-power feature extraction.
- Healthy-only train/validation/test partitioning.
- Variance-based Top-K feature selection.
- Standardization fitted only on healthy training data.
- Isolation Forest baseline.
- Autoencoder baseline.
- Standard Deep SVDD.
- Dispersion-regularized Deep SVDD as an ablation experiment.
- Healthy-only split-conformal threshold calibration.
- Repeated evaluation across 10 predefined random seeds.
- Statistical comparison using Wilcoxon signed-rank tests, Holm correction, and Friedman tests.
- Sensitivity analysis for feature dimensionality.
- Sensitivity analysis for healthy-only threshold calibration.
- Analysis of excitation-amplitude effects.
- Damage-condition-specific analysis for the four structural damage scenarios.
- Sensitivity analysis of precision and F1-score to assumed damage prevalence.

## Repository structure

```text
Unsupervised-anomaly-detection-Deep-SVDD/
├── CODE/
├── CONFIGS/
│   └── experiment_config.json
├── TABLES/
├── README.md
├── requirements.txt
└── LICENSE
```

## Experimental configuration

The main experiment uses:

- Sampling frequency: approximately 275 Hz
- Physical accelerometers: 8 triaxial sensors
- Acceleration channels: 24
- Samples per channel and experimental test: 2417
- STFT window: Hann
- Window length: 256 samples
- Overlap: 128 samples
- Hop size: 128 samples
- FFT length: 256
- Primary number of selected features: `K = 4096`
- Feature-dimensionality sensitivity: `K = {1024, 2048, 4096, 8192}`
- Primary conformal calibration level: `alpha = 0.05`
- Threshold sensitivity: `alpha = {0.01, 0.05, 0.10}`
- Random seeds: `11, 22, 33, 42, 55, 66, 77, 88, 99, 111`

The complete configuration is provided in:

```text
CONFIGS/experiment_config.json
```

## Data

The raw experimental dataset is **not redistributed in this repository**.

The study uses vibration data originating from previously published investigations of the offshore wind turbine jacket-type support structure described by Vidal et al. and organized according to the formulation reported by Leon-Medina et al.

Users should obtain the source dataset from the corresponding original publication/source and place it locally before running the preprocessing scripts.

The dataset used in this study contains:

- 5740 experimental tests
- 2460 healthy tests
- 3280 damaged tests
- 4 structural damage conditions
- 820 tests per damage condition
- 2417 temporal samples per channel and test
- 24 acceleration channels

Each complete experimental observation is represented as a `2417 × 24` multichannel vibration record before STFT feature extraction.

## Main execution order

The principal scripts are intended to be executed in numerical order:

```text
01_audit_metadata_amplitude.py
02_create_stratified_splits.py
03_generate_stft_features.py
04_prepare_preprocessing.py
06_run_overnight_models.py
07_run_k_sensitivity.py
08_finalize_analysis.py
09_generate_final_figures.py
10_generate_latent_analysis.py
12_finalize_selected_latent_figures.py
13_analyze_threshold_sensitivity.py
14_generate_confusion_matrices_all_models.py
15_analyze_damage_conditions.py
16_analyze_prevalence_sensitivity.py
```

The exploratory script used only to inspect multiple latent-coordinate candidates is not required to reproduce the final reported figures.

Scripts 15 and 16 perform post-hoc analyses using the already trained primary Deep SVDD models. They do not retrain the models or recalibrate the healthy-only decision threshold.

## Installation

A Python environment can be created using the dependencies listed in:

```text
requirements.txt
```

Example:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

## Main reported results

For the primary configuration (`K = 4096`, `alpha = 0.05`), standard Deep SVDD achieved:

- ROC-AUC: `0.9211 ± 0.0218`
- F1-score: `0.8460 ± 0.0265`
- Recall: `0.7374 ± 0.0392`
- Specificity: `0.9583 ± 0.0085`
- Balanced accuracy: `0.8478 ± 0.0180`

The damage-condition analysis showed that detection performance varies across the four structural damage scenarios. Damage 2 produced the lowest mean performance:

- ROC-AUC: `0.8769 ± 0.0244`
- Recall: `0.6061 ± 0.0484`
- Balanced accuracy: `0.7822 ± 0.0222`

The prevalence-sensitivity analysis showed that precision and F1-score depend strongly on the assumed damage prevalence. For example:

- At 10% damage prevalence: F1-score `0.6982 ± 0.0260`
- At 1% damage prevalence: F1-score `0.2559 ± 0.0378`
- Original benchmark prevalence (89.9%): F1-score `0.8460 ± 0.0265`

These prevalence calculations do not involve model retraining or threshold recalibration.

## Reproducibility note

All preprocessing decisions that define the anomaly-detection system are estimated using healthy data only. Damaged observations are excluded from feature ranking, scaler fitting, model training, early stopping, and threshold calibration, and are used only for final evaluation.

The damage-condition labels are used only for post-hoc evaluation of condition-specific detector performance.

The prevalence-sensitivity analysis changes only the assumed class prevalence while retaining the observed seed-level recall and specificity.

The ten random seeds represent repeated healthy-data partitions and model fits of the same experimental dataset; they are not independent experimental campaigns.

## Citation

If you use this repository, please cite the associated article once the final bibliographic information is available.

## License

This repository is distributed under the MIT License. See `LICENSE`.
