# Unsupervised Anomaly Detection with Deep SVDD for Offshore Jacket Structures

Repository associated with the study:

**Unsupervised Structural Damage Detection in an Offshore Wind Turbine Jacket-Type Support Structure Using Deep SVDD**

This repository contains the main scripts, experiment configuration, and final statistical/result tables used to reproduce the healthy-only anomaly-detection workflow evaluated in the study.

## Method overview

The workflow includes:

- Experimental vibration signals from an offshore wind turbine jacket-type support structure.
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
- Statistical comparison using Wilcoxon, Holm correction, and Friedman tests.
- Sensitivity analyses for feature dimensionality, threshold calibration, and excitation amplitude.

## Repository structure

```text
Unsupervised-anomaly-detection-Deep-SVDD/
├── code/
├── configs/
│   └── experiment_config.json
├── tables/
│   ├── final_main_model_paired_wilcoxon_holm.csv
│   ├── final_sensitivity_statistics.csv
│   ├── overnight_batch_primary_results.csv
│   └── overnight_batch_summary.csv
├── README.md
├── requirements.txt
└── LICENSE
```

## Experimental configuration

The main experiment uses:

- Sampling frequency: 275 Hz
- 24 acceleration channels
- STFT window: Hann
- Window length: 256 samples
- Overlap: 128 samples
- FFT length: 256
- Primary number of selected features: `K = 4096`
- Sensitivity values: `K = {1024, 2048, 4096, 8192}`
- Primary conformal calibration level: `alpha = 0.05`
- Threshold sensitivity: `alpha = {0.01, 0.05, 0.10}`
- Random seeds: `11, 22, 33, 42, 55, 66, 77, 88, 99, 111`

The complete configuration is provided in:

```text
configs/experiment_config.json
```

## Data

The raw experimental dataset is **not redistributed in this repository**.

The study uses vibration data originating from previously published investigations of the offshore wind turbine jacket-type support structure described by Vidal et al. and organized according to the formulation reported by Leon-Medina et al.

Users should obtain the source dataset from the corresponding original publication/source and place it locally before running the preprocessing scripts.

The raw matrix used in this study has:

- 5740 experimental tests
- 2460 healthy tests
- 3280 damaged tests
- 2417 temporal samples per channel
- 24 acceleration channels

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
```

The exploratory script used only to inspect multiple latent-coordinate candidates is not required to reproduce the final reported figures.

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

The final statistical comparisons and sensitivity analyses are available in the `tables/` directory.

## Reproducibility note

All preprocessing decisions that define the anomaly-detection system are estimated using healthy data only. Damaged observations are excluded from feature ranking, scaler fitting, model training, early stopping, and threshold calibration, and are used only for final evaluation.

The ten random seeds represent repeated healthy-data partitions of the same experimental dataset; they are not independent experimental campaigns.

## Citation

If you use this repository, please cite the associated article once the final bibliographic information is available.

## License

This repository is distributed under the MIT License. See `LICENSE`.
