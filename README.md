# Unsupervised Anomaly Detection with Deep SVDD for Offshore Jacket Structures

Repository associated with the study:

**Healthy-Only Vibration-Based Unsupervised Structural Damage Detection in an Offshore Wind Turbine Jacket-Type Support Structure Using Deep SVDD**

This repository contains the main scripts, experimental configuration, and result files required to reproduce the healthy-only structural damage detection workflow evaluated in the study.

## Method overview

The workflow includes:

- Experimental vibration signals from an offshore wind turbine jacket-type support structure.
- Eight triaxial accelerometers providing 24 acceleration channels.
- STFT log-power feature extraction.
- Healthy-only train, validation, and test partitioning.
- Variance-based Top-K feature selection using healthy training observations only.
- Feature standardization fitted exclusively on healthy training data.
- Isolation Forest baseline.
- Autoencoder baseline.
- Standard Deep SVDD.
- Dispersion-regularized Deep SVDD as an ablation experiment.
- Healthy-only split-conformal threshold calibration.
- Repeated evaluation across 10 predefined random seeds.
- Wilcoxon signed-rank tests with Holm correction.
- Friedman tests for repeated-condition comparisons.
- Sensitivity analysis for feature dimensionality.
- Sensitivity analysis for healthy-only threshold calibration.
- Analysis of excitation-amplitude effects.
- Damage-condition-specific evaluation for four structural damage scenarios.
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

The main experimental configuration uses:

- Sampling frequency: approximately 275 Hz
- Physical accelerometers: 8 triaxial sensors
- Acceleration channels: 24
- Samples per channel and experimental test: 2417
- STFT window: Hann
- Window length: 256 samples
- Overlap: 128 samples
- Hop size: 128 samples
- FFT length: 256
- One-sided spectrum
- Primary number of selected features: `K = 4096`
- Feature-dimensionality sensitivity: `K = {1024, 2048, 4096, 8192}`
- Primary conformal calibration level: `alpha = 0.05`
- Threshold sensitivity: `alpha = {0.01, 0.05, 0.10}`
- Random seeds: `11, 22, 33, 42, 55, 66, 77, 88, 99, 111`

The complete experimental configuration is provided in:

```text
CONFIGS/experiment_config.json
```

## Data

The raw experimental dataset is not redistributed in this repository.

The study uses vibration data originating from previously published investigations of an offshore wind turbine jacket-type support structure.

The dataset used in the analysis contains:

- 5740 experimental tests
- 2460 healthy tests
- 3280 damaged tests
- 4 structural damage conditions
- 820 tests per damage condition
- 2417 temporal samples per channel and experimental test
- 24 acceleration channels

Each experimental observation is represented before feature extraction as a multichannel vibration record with dimensions:

```text
2417 × 24
```

The 24 acceleration channels are obtained from eight physical triaxial accelerometers measuring the three orthogonal components `x`, `y`, and `z`.

The STFT is applied independently to each acceleration channel before the resulting time-frequency coefficients are concatenated into a fixed-length feature vector.

## Main execution order

The principal scripts are executed in numerical order:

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

### Script 15: damage-condition analysis

`15_analyze_damage_conditions.py` evaluates the four structural damage conditions separately using the already trained primary standard Deep SVDD models.

The analysis:

- retains the primary configuration `K = 4096`;
- uses the same healthy-only calibrated threshold for each random seed;
- does not retrain the model;
- does not reselect features;
- does not refit the scaler;
- does not modify early stopping;
- does not recalibrate the operating threshold;
- identifies the four damage conditions from the verified experimental metadata;
- evaluates each damage condition against the corresponding unseen healthy test subset;
- reports ROC-AUC, recall, and balanced accuracy;
- performs Friedman tests across the four damage conditions;
- performs Holm-corrected pairwise Wilcoxon signed-rank tests;
- generates representative damage-specific confusion matrices for seed 42.

The statistical conclusions are based on all 10 matched random seeds. Seed 42 is used only for representative visualization.

### Script 16: prevalence-sensitivity analysis

`16_analyze_prevalence_sensitivity.py` evaluates the dependence of precision and F1-score on the assumed proportion of damaged observations.

The analysis uses the observed seed-level recall and specificity of the primary standard Deep SVDD model and evaluates the following assumed damage prevalences:

```text
1%
5%
10%
20%
89.9% benchmark prevalence
```

This analysis does not involve:

- model retraining;
- resampling;
- feature reselection;
- scaler refitting; or
- threshold recalibration.

Only the assumed class prevalence is changed while the observed class-conditional detection rates are retained.

## Installation

Install the required Python packages using:

```bash
pip install -r requirements.txt
```

A virtual environment can optionally be created before installation.

Example:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

## Primary reported results

For the primary configuration:

```text
K = 4096
alpha = 0.05
```

standard Deep SVDD achieved:

- ROC-AUC: `0.9211 ± 0.0218`
- F1-score: `0.8460 ± 0.0265`
- Recall: `0.7374 ± 0.0392`
- Specificity: `0.9583 ± 0.0085`
- Balanced accuracy: `0.8478 ± 0.0180`

## Damage-condition-specific results

The damage-condition-specific analysis showed that detector sensitivity varies across the four structural damage scenarios.

| Damage condition | ROC-AUC | Recall | Balanced accuracy |
|---|---:|---:|---:|
| Damage 1 | `0.9483 ± 0.0294` | `0.7859 ± 0.0807` | `0.8721 ± 0.0382` |
| Damage 2 | `0.8769 ± 0.0244` | `0.6061 ± 0.0484` | `0.7822 ± 0.0222` |
| Damage 3 | `0.9171 ± 0.0194` | `0.7546 ± 0.0144` | `0.8564 ± 0.0058` |
| Damage 4 | `0.9422 ± 0.0221` | `0.8030 ± 0.0413` | `0.8807 ± 0.0215` |

Damage 2 produced the lowest mean performance across the evaluated metrics.

The Friedman test identified statistically significant differences among the four damage conditions for ROC-AUC, recall, and balanced accuracy.

## Damage-prevalence sensitivity

The primary benchmark evaluation contains:

```text
3280 damaged observations
369 unseen healthy observations
```

corresponding to a damage prevalence of approximately:

```text
89.9%
```

Because precision and F1-score depend on class prevalence, additional prevalence scenarios were evaluated.

| Assumed damage prevalence | Precision | F1-score |
|---|---:|---:|
| 1% | `0.1559 ± 0.0293` | `0.2559 ± 0.0378` |
| 5% | `0.4869 ± 0.0516` | `0.5844 ± 0.0347` |
| 10% | `0.6656 ± 0.0443` | `0.6982 ± 0.0260` |
| 20% | `0.8167 ± 0.0289` | `0.7741 ± 0.0228` |
| 89.9% benchmark | `0.9937 ± 0.0012` | `0.8460 ± 0.0265` |

Under the fixed class-conditional-rate assumption used in this analysis, recall, specificity, and balanced accuracy remain unchanged while precision and F1-score vary with the assumed prevalence.

The prevalence analysis should therefore be interpreted as a class-prior sensitivity analysis rather than as a complete simulation of field deployment.

## Reproducibility

The complete anomaly-detection system follows a healthy-only development protocol.

Damaged observations are excluded from:

- feature ranking;
- feature-standardization fitting;
- model training;
- neural-network early stopping;
- model selection; and
- threshold calibration.

Damaged observations are introduced only during final evaluation.

Damage-condition labels are used exclusively during the post-hoc condition-specific evaluation and do not influence model development or threshold calibration.

The ten predefined random seeds correspond to repeated healthy-data partitions and repeated model fits of the same experimental dataset. They should not be interpreted as independent experimental campaigns.

## Citation

If you use this repository, please cite the associated article once the final bibliographic information becomes available.

## License

This repository is distributed under the MIT License. See `LICENSE`.
