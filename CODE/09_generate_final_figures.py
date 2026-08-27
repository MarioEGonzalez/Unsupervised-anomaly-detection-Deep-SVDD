
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

PROJECT_ROOT = Path(
    r"C:\Users\Usuario\Documents\3. Unsupervised Structural Damage Detection"
)

RUN_OVERNIGHT = PROJECT_ROOT / "04_runs" / "overnight_batch_v1"
RESULTS_TABLES = PROJECT_ROOT / "05_results" / "tables"
RESULTS_FIGURES = PROJECT_ROOT / "05_results" / "figures"
MANUSCRIPT_FIGURES = PROJECT_ROOT / "06_manuscript" / "figures"
RUN_FIGURES = PROJECT_ROOT / "04_runs" / "final_figures_v1"

K_SUMMARY = RESULTS_TABLES / "final_k_sensitivity_summary_ci95.csv"
AMP_SUMMARY = RESULTS_TABLES / "final_deep_svdd_by_amplitude_summary.csv"

SEEDS = (11, 22, 33, 42, 55, 66, 77, 88, 99, 111)
REPRESENTATIVE_SEED = 42
PRIMARY_K = 4096
PRIMARY_ALPHA = 0.05

MAIN_MODELS = (
    ("IsolationForest", "standard", "Isolation Forest"),
    ("Autoencoder", "standard", "Autoencoder"),
    ("DeepSVDD", "standard", "Deep SVDD"),
    ("DeepSVDD", "dispersion", "Deep SVDD + dispersion"),
)


def expected_figure_names():
    return [
        "roc_mean_10seeds.pdf",
        "pr_mean_10seeds.pdf",
        "confusion_matrix_seed042_if.pdf",
        "confusion_matrix_seed042_ae.pdf",
        "confusion_matrix_seed042_svdd.pdf",
        "confusion_matrix_seed042_svdd_dispersion.pdf",
        "k_sensitivity.pdf",
        "deep_svdd_by_amplitude.pdf",
        "deep_svdd_anomaly_scores_seed042.pdf",
        "deep_svdd_training_seed042.pdf",
    ]


def model_run_name(model, variant, seed):
    if model == "IsolationForest":
        return f"IF_seed{seed:03d}_K{PRIMARY_K}"
    if model == "Autoencoder":
        return f"AE_seed{seed:03d}_K{PRIMARY_K}"
    if model == "DeepSVDD" and variant == "standard":
        return f"SVDD_standard_seed{seed:03d}_K{PRIMARY_K}"
    if model == "DeepSVDD" and variant == "dispersion":
        return f"SVDD_dispersion_seed{seed:03d}_K{PRIMARY_K}"
    raise ValueError((model, variant))


def mean_curve_ci95(curves):
    arr = np.asarray(curves, dtype=float)
    if arr.ndim != 2:
        raise ValueError("curves must be a 2D array")
    n = arr.shape[0]
    mean = np.mean(arr, axis=0)
    if n > 1:
        std = np.std(arr, axis=0, ddof=1)
        half = 1.96 * std / np.sqrt(n)
    else:
        half = np.zeros_like(mean)
    lo = np.clip(mean - half, 0.0, 1.0)
    hi = np.clip(mean + half, 0.0, 1.0)
    return mean, lo, hi


def load_bundle(model, variant, seed):
    run_dir = RUN_OVERNIGHT / model_run_name(model, variant, seed)
    scores_path = run_dir / "scores.npz"
    metrics_path = run_dir / "metrics.json"

    if not scores_path.exists():
        raise FileNotFoundError(scores_path)
    if not metrics_path.exists():
        raise FileNotFoundError(metrics_path)

    with np.load(scores_path) as data:
        bundle = {
            "val_idx": data["val_idx"].astype(int),
            "val_scores": data["val_scores"].astype(float),
            "healthy_test_idx": data["healthy_test_idx"].astype(int),
            "healthy_test_scores": data[
                "healthy_test_scores"
            ].astype(float),
            "damage_idx": data["damage_idx"].astype(int),
            "damage_scores": data["damage_scores"].astype(float),
        }

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return bundle, metrics


def labels_and_scores(bundle):
    healthy = bundle["healthy_test_scores"]
    damage = bundle["damage_scores"]

    y_true = np.concatenate([
        np.zeros(len(healthy), dtype=int),
        np.ones(len(damage), dtype=int),
    ])
    scores = np.concatenate([healthy, damage])
    return y_true, scores


def save_figure(fig, filename):
    RESULTS_FIGURES.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_FIGURES.mkdir(parents=True, exist_ok=True)

    out = RESULTS_FIGURES / filename
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    shutil.copy2(out, MANUSCRIPT_FIGURES / filename)
    return out


def plot_mean_roc():
    grid = np.linspace(0.0, 1.0, 501)

    fig, ax = plt.subplots(figsize=(6.8, 5.2))

    for model, variant, label in MAIN_MODELS:
        curves = []
        aucs = []

        for seed in SEEDS:
            bundle, metrics = load_bundle(model, variant, seed)
            y_true, scores = labels_and_scores(bundle)
            fpr, tpr, _ = roc_curve(y_true, scores)

            interp = np.interp(grid, fpr, tpr)
            interp[0] = 0.0
            interp[-1] = 1.0
            curves.append(interp)
            aucs.append(float(metrics["primary"]["roc_auc"]))

        mean, lo, hi = mean_curve_ci95(curves)
        auc_mean = float(np.mean(aucs))
        auc_std = float(np.std(aucs, ddof=1))

        ax.plot(
            grid,
            mean,
            linewidth=1.8,
            label=f"{label} (AUC={auc_mean:.3f}±{auc_std:.3f})",
        )
        ax.fill_between(grid, lo, hi, alpha=0.15)

    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Mean ROC curves across 10 seeds")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    return save_figure(fig, "roc_mean_10seeds.pdf")


def plot_mean_pr():
    grid = np.linspace(0.0, 1.0, 501)

    fig, ax = plt.subplots(figsize=(6.8, 5.2))

    for model, variant, label in MAIN_MODELS:
        curves = []
        aps = []

        for seed in SEEDS:
            bundle, metrics = load_bundle(model, variant, seed)
            y_true, scores = labels_and_scores(bundle)
            precision, recall, _ = precision_recall_curve(
                y_true, scores
            )

            order = np.argsort(recall)
            recall_sorted = recall[order]
            precision_sorted = precision[order]

            recall_unique, idx = np.unique(
                recall_sorted, return_index=True
            )
            precision_unique = precision_sorted[idx]

            interp = np.interp(
                grid,
                recall_unique,
                precision_unique,
            )
            curves.append(interp)
            aps.append(
                float(metrics["primary"]["average_precision"])
            )

        mean, lo, hi = mean_curve_ci95(curves)
        ap_mean = float(np.mean(aps))
        ap_std = float(np.std(aps, ddof=1))

        ax.plot(
            grid,
            mean,
            linewidth=1.8,
            label=f"{label} (AP={ap_mean:.3f}±{ap_std:.3f})",
        )
        ax.fill_between(grid, lo, hi, alpha=0.15)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Mean Precision–Recall curves across 10 seeds")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    return save_figure(fig, "pr_mean_10seeds.pdf")


def confusion_filename(model, variant):
    if model == "IsolationForest":
        return "confusion_matrix_seed042_if.pdf"
    if model == "Autoencoder":
        return "confusion_matrix_seed042_ae.pdf"
    if variant == "standard":
        return "confusion_matrix_seed042_svdd.pdf"
    return "confusion_matrix_seed042_svdd_dispersion.pdf"


def plot_confusion_matrices():
    outputs = []

    for model, variant, label in MAIN_MODELS:
        bundle, metrics = load_bundle(
            model, variant, REPRESENTATIVE_SEED
        )
        y_true, scores = labels_and_scores(bundle)
        threshold = float(metrics["primary"]["threshold"])
        y_pred = (scores > threshold).astype(int)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        image = ax.imshow(cm)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:d}",
                    ha="center",
                    va="center",
                    fontsize=11,
                )

        ax.set_xticks([0, 1], labels=["Healthy", "Damage"])
        ax.set_yticks([0, 1], labels=["Healthy", "Damage"])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(
            f"{label} — predefined seed 42\n"
            f"healthy-only α={PRIMARY_ALPHA:.2f}"
        )

        outputs.append(
            save_figure(
                fig,
                confusion_filename(model, variant),
            )
        )

    return outputs


def plot_k_sensitivity():
    if not K_SUMMARY.exists():
        raise FileNotFoundError(K_SUMMARY)

    df = pd.read_csv(K_SUMMARY)

    fig, ax = plt.subplots(figsize=(7.0, 5.0))

    for model, variant, label in (
        ("Autoencoder", "standard", "Autoencoder"),
        ("DeepSVDD", "standard", "Deep SVDD"),
        ("DeepSVDD", "dispersion", "Deep SVDD + dispersion"),
    ):
        sub = df[
            (df["model"] == model)
            & (df["variant"] == variant)
        ].sort_values("k")

        x = sub["k"].to_numpy()
        y = sub["roc_auc_mean"].to_numpy()
        lo = sub["roc_auc_ci95_low"].to_numpy()
        hi = sub["roc_auc_ci95_high"].to_numpy()

        yerr = np.vstack([y - lo, hi - y])

        ax.errorbar(
            x,
            y,
            yerr=yerr,
            marker="o",
            capsize=3,
            linewidth=1.5,
            label=label,
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks([1024, 2048, 4096, 8192])
    ax.get_xaxis().set_major_formatter(
        plt.ScalarFormatter()
    )
    ax.set_xlabel("Number of selected features, K")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Sensitivity to Top-K dimensionality")
    ax.set_ylim(0.75, 0.98)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    return save_figure(fig, "k_sensitivity.pdf")


def plot_amplitude_performance():
    if not AMP_SUMMARY.exists():
        raise FileNotFoundError(AMP_SUMMARY)

    df = pd.read_csv(AMP_SUMMARY).sort_values("amplitude")

    fig, ax = plt.subplots(figsize=(7.0, 5.0))

    for metric, label in (
        ("roc_auc", "ROC-AUC"),
        ("f1", "F1-score"),
        ("recall", "Recall"),
        ("specificity", "Specificity"),
    ):
        x = df["amplitude"].to_numpy()
        y = df[f"{metric}_mean"].to_numpy()
        lo = np.clip(
            df[f"{metric}_ci95_low"].to_numpy(),
            0.0,
            1.0,
        )
        hi = np.clip(
            df[f"{metric}_ci95_high"].to_numpy(),
            0.0,
            1.0,
        )
        yerr = np.vstack([y - lo, hi - y])

        ax.errorbar(
            x,
            y,
            yerr=yerr,
            marker="o",
            capsize=3,
            linewidth=1.5,
            label=label,
        )

    ax.set_xlabel("Excitation amplitude factor")
    ax.set_ylabel("Performance")
    ax.set_title(
        "Deep SVDD performance by excitation amplitude"
    )
    ax.set_xticks([0.5, 1.0, 2.0, 3.0])
    ax.set_ylim(0.0, 1.03)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    return save_figure(fig, "deep_svdd_by_amplitude.pdf")


def plot_anomaly_scores_seed42():
    bundle, metrics = load_bundle(
        "DeepSVDD", "standard", REPRESENTATIVE_SEED
    )

    healthy = bundle["healthy_test_scores"]
    damage = bundle["damage_scores"]
    threshold = float(metrics["primary"]["threshold"])

    all_scores = np.concatenate([healthy, damage])
    bins = np.histogram_bin_edges(all_scores, bins="fd")

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.hist(
        healthy,
        bins=bins,
        density=True,
        alpha=0.45,
        label="Healthy test",
    )
    ax.hist(
        damage,
        bins=bins,
        density=True,
        alpha=0.45,
        label="Damage",
    )
    ax.axvline(
        threshold,
        linestyle="--",
        linewidth=1.5,
        label="Healthy-only threshold",
    )

    ax.set_xlabel("Deep SVDD anomaly score")
    ax.set_ylabel("Density")
    ax.set_title(
        "Anomaly-score distribution — predefined seed 42"
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    return save_figure(
        fig,
        "deep_svdd_anomaly_scores_seed042.pdf",
    )


def plot_training_seed42():
    run_dir = RUN_OVERNIGHT / model_run_name(
        "DeepSVDD", "standard", REPRESENTATIVE_SEED
    )
    history_path = run_dir / "training_history.csv"

    if not history_path.exists():
        raise FileNotFoundError(history_path)

    df = pd.read_csv(history_path)

    if "loss" not in df.columns or "val_loss" not in df.columns:
        raise ValueError(
            f"Expected loss and val_loss columns in {history_path}"
        )

    epochs = (
        df["epoch_1based"].to_numpy()
        if "epoch_1based" in df.columns
        else np.arange(1, len(df) + 1)
    )

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.plot(
        epochs,
        df["loss"].to_numpy(),
        linewidth=1.5,
        label="Training loss",
    )
    ax.plot(
        epochs,
        df["val_loss"].to_numpy(),
        linewidth=1.5,
        label="Healthy validation loss",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(
        "Deep SVDD training history — predefined seed 42"
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    return save_figure(
        fig,
        "deep_svdd_training_seed042.pdf",
    )


def preflight():
    missing = []

    for p in (K_SUMMARY, AMP_SUMMARY):
        if not p.exists():
            missing.append(str(p))

    for model, variant, _ in MAIN_MODELS:
        for seed in SEEDS:
            run_dir = RUN_OVERNIGHT / model_run_name(
                model, variant, seed
            )
            for fname in ("scores.npz", "metrics.json"):
                if not (run_dir / fname).exists():
                    missing.append(str(run_dir / fname))

    history = (
        RUN_OVERNIGHT
        / model_run_name(
            "DeepSVDD", "standard", REPRESENTATIVE_SEED
        )
        / "training_history.csv"
    )
    if not history.exists():
        missing.append(str(history))

    if missing:
        raise FileNotFoundError(
            "Missing required files:\n"
            + "\n".join(missing[:30])
            + ("\n..." if len(missing) > 30 else "")
        )


def main():
    started = time.perf_counter()

    RESULTS_FIGURES.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_FIGURES.mkdir(parents=True, exist_ok=True)
    RUN_FIGURES.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print("FINAL FIGURES V1")
    print("=" * 96)
    print("No model training will be performed.")
    print("Predefined example seed: 42")
    print("Primary K: 4096")
    print("Primary healthy-only threshold alpha: 0.05")
    print("=" * 96)

    preflight()

    generated = []

    generated.append(str(plot_mean_roc()))
    generated.append(str(plot_mean_pr()))
    generated.extend(str(p) for p in plot_confusion_matrices())
    generated.append(str(plot_k_sensitivity()))
    generated.append(str(plot_amplitude_performance()))
    generated.append(str(plot_anomaly_scores_seed42()))
    generated.append(str(plot_training_seed42()))

    names = [Path(p).name for p in generated]
    expected = expected_figure_names()

    if set(names) != set(expected):
        raise RuntimeError(
            f"Figure set mismatch.\nGenerated={names}\nExpected={expected}"
        )

    manifest = {
        "analysis": "final_figures_v1",
        "models_retrained": False,
        "representative_seed": REPRESENTATIVE_SEED,
        "representative_seed_selection": (
            "predefined seed 42; not selected from performance"
        ),
        "primary_k": PRIMARY_K,
        "primary_alpha": PRIMARY_ALPHA,
        "seeds_for_mean_curves": list(SEEDS),
        "figures": expected,
        "results_figure_dir": str(RESULTS_FIGURES),
        "manuscript_figure_dir": str(MANUSCRIPT_FIGURES),
        "elapsed_seconds": time.perf_counter() - started,
    }

    (RUN_FIGURES / "MASTER_MANIFEST.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("FINAL FIGURES FINISHED")
    print("Generated:")
    for name in expected:
        print(" -", RESULTS_FIGURES / name)
    print("Manifest:", RUN_FIGURES / "MASTER_MANIFEST.json")


if __name__ == "__main__":
    main()
