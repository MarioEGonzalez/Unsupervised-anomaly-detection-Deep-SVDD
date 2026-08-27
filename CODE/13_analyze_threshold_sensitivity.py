
from __future__ import annotations

import json
import math
import shutil
import time
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, t, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(
    r"C:\Users\Usuario\Documents\3. Unsupervised Structural Damage Detection"
)

SOURCE_RUN = PROJECT_ROOT / "04_runs" / "overnight_batch_v1"
RUN_OUT = PROJECT_ROOT / "04_runs" / "threshold_sensitivity_v1"

RESULTS_TABLES = PROJECT_ROOT / "05_results" / "tables"
RESULTS_STATS = PROJECT_ROOT / "05_results" / "statistics"
RESULTS_FIGURES = PROJECT_ROOT / "05_results" / "figures"
MANUSCRIPT_FIGURES = PROJECT_ROOT / "06_manuscript" / "figures"

SEEDS = (11, 22, 33, 42, 55, 66, 77, 88, 99, 111)
PRIMARY_K = 4096
PRIMARY_ALPHA = 0.05
SENSITIVITY_ALPHAS = (0.01, 0.05, 0.10)

MODELS = (
    ("IsolationForest", "standard", "Isolation Forest"),
    ("Autoencoder", "standard", "Autoencoder"),
    ("DeepSVDD", "standard", "Deep SVDD"),
    ("DeepSVDD", "dispersion", "Deep SVDD + dispersion"),
)

OPERATING_METRICS = (
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "balanced_accuracy",
)

DEEP_STATS_METRICS = (
    "recall",
    "specificity",
    "f1",
    "balanced_accuracy",
)


def expected_output_names():
    return [
        "final_threshold_sensitivity_summary.csv",
        "final_threshold_sensitivity_deep_svdd_friedman.csv",
        "final_threshold_sensitivity_deep_svdd_pairwise_wilcoxon_holm.csv",
        "deep_svdd_threshold_sensitivity.pdf",
        "MASTER_MANIFEST.json",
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


def conformal_threshold(calibration_scores, alpha):
    scores = np.asarray(
        calibration_scores,
        dtype=np.float64,
    ).reshape(-1)

    if scores.size == 0:
        raise ValueError("Empty calibration score vector.")
    if not np.isfinite(scores).all():
        raise ValueError("Calibration scores contain NaN/Inf.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0,1).")

    n = int(scores.size)
    k = int(
        math.ceil(
            (n + 1) * (1.0 - float(alpha))
        )
    )
    k = min(max(k, 1), n)

    threshold = float(
        np.sort(scores)[k - 1]
    )

    return {
        "alpha": float(alpha),
        "n_calibration": n,
        "order_statistic_1based": k,
        "threshold": threshold,
        "decision_rule": "anomaly if score > threshold",
    }


def evaluate_scores(
    healthy_scores,
    damage_scores,
    threshold,
):
    healthy = np.asarray(
        healthy_scores,
        dtype=np.float64,
    ).reshape(-1)

    damage = np.asarray(
        damage_scores,
        dtype=np.float64,
    ).reshape(-1)

    y_true = np.concatenate([
        np.zeros(len(healthy), dtype=np.int64),
        np.ones(len(damage), dtype=np.int64),
    ])

    scores = np.concatenate([
        healthy,
        damage,
    ])

    y_pred = (
        scores > float(threshold)
    ).astype(np.int64)

    tn = int(
        np.sum(
            (y_true == 0)
            & (y_pred == 0)
        )
    )
    fp = int(
        np.sum(
            (y_true == 0)
            & (y_pred == 1)
        )
    )
    fn = int(
        np.sum(
            (y_true == 1)
            & (y_pred == 0)
        )
    )
    tp = int(
        np.sum(
            (y_true == 1)
            & (y_pred == 1)
        )
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else np.nan
    )

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "specificity": float(
            specificity
        ),
        "false_positive_rate": float(
            fpr
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                scores,
            )
        ),
        "average_precision": float(
            average_precision_score(
                y_true,
                scores,
            )
        ),
    }


def holm_adjust(p_values):
    p = np.asarray(
        p_values,
        dtype=np.float64,
    )

    if p.ndim != 1:
        raise ValueError(
            "p_values must be 1D."
        )

    m = len(p)

    if m == 0:
        return p.copy()

    order = np.argsort(p)
    adjusted_sorted = np.empty(
        m,
        dtype=np.float64,
    )

    running_max = 0.0

    for rank, idx in enumerate(order):
        factor = m - rank
        adjusted = min(
            1.0,
            factor * p[idx],
        )
        running_max = max(
            running_max,
            adjusted,
        )
        adjusted_sorted[rank] = (
            running_max
        )

    adjusted = np.empty(
        m,
        dtype=np.float64,
    )

    for rank, idx in enumerate(order):
        adjusted[idx] = (
            adjusted_sorted[rank]
        )

    return adjusted


def mean_ci95(values):
    x = np.asarray(
        values,
        dtype=np.float64,
    )

    n = len(x)

    mean = float(
        np.mean(x)
    )

    if n <= 1:
        return mean, np.nan, np.nan

    sd = float(
        np.std(
            x,
            ddof=1,
        )
    )

    half = float(
        t.ppf(
            0.975,
            df=n - 1,
        )
        * sd
        / np.sqrt(n)
    )

    return (
        mean,
        mean - half,
        mean + half,
    )


def load_run(
    model,
    variant,
    seed,
):
    run_dir = (
        SOURCE_RUN
        / model_run_name(
            model,
            variant,
            seed,
        )
    )

    scores_path = (
        run_dir
        / "scores.npz"
    )

    metrics_path = (
        run_dir
        / "metrics.json"
    )

    if not scores_path.exists():
        raise FileNotFoundError(
            scores_path
        )

    if not metrics_path.exists():
        raise FileNotFoundError(
            metrics_path
        )

    with np.load(scores_path) as data:
        scores = {
            "val": data[
                "val_scores"
            ].astype(np.float64),
            "healthy_test": data[
                "healthy_test_scores"
            ].astype(np.float64),
            "damage": data[
                "damage_scores"
            ].astype(np.float64),
        }

    metrics = json.loads(
        metrics_path.read_text(
            encoding="utf-8"
        )
    )

    return scores, metrics


def verify_against_stored(
    metrics_json,
    alpha,
    recomputed,
):
    stored_rows = metrics_json[
        "sensitivity"
    ]

    matches = [
        row
        for row in stored_rows
        if np.isclose(
            float(row["alpha"]),
            float(alpha),
        )
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one stored sensitivity "
            f"row for alpha={alpha}, got {len(matches)}"
        )

    stored = matches[0]

    numeric_keys = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy",
        "roc_auc",
        "average_precision",
    ]

    for key in numeric_keys:
        if not np.isclose(
            float(stored[key]),
            float(recomputed[key]),
            rtol=1e-10,
            atol=1e-12,
        ):
            raise RuntimeError(
                f"Stored/recomputed mismatch "
                f"for alpha={alpha}, key={key}: "
                f"stored={stored[key]}, "
                f"recomputed={recomputed[key]}"
            )


def collect_all_results():
    rows = []

    for (
        model,
        variant,
        label,
    ) in MODELS:

        for seed in SEEDS:

            scores, metrics = load_run(
                model,
                variant,
                seed,
            )

            for alpha in SENSITIVITY_ALPHAS:

                cal = conformal_threshold(
                    scores["val"],
                    alpha,
                )

                perf = evaluate_scores(
                    scores["healthy_test"],
                    scores["damage"],
                    cal["threshold"],
                )

                full = {
                    **cal,
                    **perf,
                }

                verify_against_stored(
                    metrics,
                    alpha,
                    full,
                )

                rows.append({
                    "model": model,
                    "variant": variant,
                    "label": label,
                    "seed": seed,
                    "k": PRIMARY_K,
                    "alpha": float(alpha),
                    **full,
                })

    return pd.DataFrame(rows)


def summarize_results(
    df,
):
    rows = []

    group_cols = [
        "model",
        "variant",
        "label",
        "alpha",
    ]

    for keys, sub in df.groupby(
        group_cols,
        sort=True,
    ):
        model, variant, label, alpha = keys

        row = {
            "model": model,
            "variant": variant,
            "label": label,
            "alpha": float(alpha),
            "n_seeds": int(len(sub)),
        }

        for metric in (
            "threshold",
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "balanced_accuracy",
            "roc_auc",
            "average_precision",
        ):
            vals = sub[
                metric
            ].to_numpy(
                dtype=np.float64
            )

            mean, lo, hi = (
                mean_ci95(vals)
            )

            row[
                f"{metric}_mean"
            ] = mean

            row[
                f"{metric}_std"
            ] = float(
                np.std(
                    vals,
                    ddof=1,
                )
            )

            row[
                f"{metric}_ci95_low"
            ] = lo

            row[
                f"{metric}_ci95_high"
            ] = hi

        rows.append(row)

    return pd.DataFrame(rows)


def deep_svdd_friedman(
    df,
):
    deep = df[
        (df["model"] == "DeepSVDD")
        & (df["variant"] == "standard")
    ].copy()

    rows = []

    for metric in DEEP_STATS_METRICS:

        arrays = []

        for alpha in SENSITIVITY_ALPHAS:
            sub = (
                deep[
                    deep["alpha"]
                    == alpha
                ]
                .sort_values("seed")
            )

            arrays.append(
                sub[
                    metric
                ].to_numpy(
                    dtype=np.float64
                )
            )

        stat, p = (
            friedmanchisquare(
                *arrays
            )
        )

        rows.append({
            "model": "DeepSVDD",
            "variant": "standard",
            "metric": metric,
            "n_seeds": len(SEEDS),
            "n_alpha_levels": len(
                SENSITIVITY_ALPHAS
            ),
            "friedman_chi2": float(stat),
            "p_value": float(p),
            "significant_0p05": bool(
                p < 0.05
            ),
        })

    return pd.DataFrame(rows)


def deep_svdd_pairwise(
    df,
):
    deep = df[
        (df["model"] == "DeepSVDD")
        & (df["variant"] == "standard")
    ].copy()

    rows = []

    for metric in DEEP_STATS_METRICS:

        local = []

        for a1, a2 in combinations(
            SENSITIVITY_ALPHAS,
            2,
        ):
            x = (
                deep[
                    deep["alpha"] == a1
                ]
                .sort_values("seed")[
                    metric
                ]
                .to_numpy(
                    dtype=np.float64
                )
            )

            y = (
                deep[
                    deep["alpha"] == a2
                ]
                .sort_values("seed")[
                    metric
                ]
                .to_numpy(
                    dtype=np.float64
                )
            )

            diff = x - y

            if np.allclose(
                diff,
                0.0,
            ):
                stat = 0.0
                p = 1.0
            else:
                stat, p = wilcoxon(
                    x,
                    y,
                    alternative="two-sided",
                    zero_method="wilcox",
                    correction=False,
                    mode="auto",
                )

            local.append({
                "model": "DeepSVDD",
                "variant": "standard",
                "metric": metric,
                "alpha_1": float(a1),
                "alpha_2": float(a2),
                "mean_alpha_1": float(
                    np.mean(x)
                ),
                "mean_alpha_2": float(
                    np.mean(y)
                ),
                "mean_difference_alpha1_minus_alpha2": float(
                    np.mean(diff)
                ),
                "wilcoxon_statistic": float(stat),
                "p_value_raw": float(p),
            })

        adjusted = holm_adjust(
            [
                row["p_value_raw"]
                for row in local
            ]
        )

        for row, p_adj in zip(
            local,
            adjusted,
        ):
            row[
                "p_value_holm"
            ] = float(
                p_adj
            )
            row[
                "significant_holm_0p05"
            ] = bool(
                p_adj < 0.05
            )
            rows.append(row)

    return pd.DataFrame(rows)


def plot_deep_svdd_threshold_sensitivity(
    summary,
):
    deep = summary[
        (summary["model"] == "DeepSVDD")
        & (
            summary["variant"]
            == "standard"
        )
    ].sort_values("alpha")

    metrics = [
        ("recall", "Recall"),
        ("specificity", "Specificity"),
        ("f1", "F1-score"),
        (
            "balanced_accuracy",
            "Balanced accuracy",
        ),
    ]

    fig, ax = plt.subplots(
        figsize=(7.4, 5.4)
    )

    x = deep[
        "alpha"
    ].to_numpy(
        dtype=float
    )

    for metric, label in metrics:

        y = deep[
            f"{metric}_mean"
        ].to_numpy(
            dtype=float
        )

        lo = np.clip(
            deep[
                f"{metric}_ci95_low"
            ].to_numpy(
                dtype=float
            ),
            0.0,
            1.0,
        )

        hi = np.clip(
            deep[
                f"{metric}_ci95_high"
            ].to_numpy(
                dtype=float
            ),
            0.0,
            1.0,
        )

        yerr = np.vstack([
            y - lo,
            hi - y,
        ])

        ax.errorbar(
            x,
            y,
            yerr=yerr,
            marker="o",
            capsize=4,
            linewidth=1.6,
            label=label,
        )

    ax.axvline(
        PRIMARY_ALPHA,
        linestyle="--",
        linewidth=1.1,
        label=r"Primary $\alpha=0.05$",
    )

    ax.set_xticks(
        list(SENSITIVITY_ALPHAS)
    )

    ax.set_xlabel(
        r"Healthy-only conformal level $\alpha$"
    )

    ax.set_ylabel(
        "Performance"
    )

    ax.set_title(
        "Deep SVDD threshold sensitivity across 10 seeds"
    )

    ax.set_ylim(
        0.0,
        1.03,
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend(
        frameon=False,
    )

    RESULTS_FIGURES.mkdir(
        parents=True,
        exist_ok=True,
    )

    MANUSCRIPT_FIGURES.mkdir(
        parents=True,
        exist_ok=True,
    )

    out = (
        RESULTS_FIGURES
        / "deep_svdd_threshold_sensitivity.pdf"
    )

    fig.savefig(
        out,
        bbox_inches="tight",
    )

    plt.close(fig)

    shutil.copy2(
        out,
        MANUSCRIPT_FIGURES
        / out.name,
    )

    return out


def main():
    started = time.perf_counter()

    RUN_OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_TABLES.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_STATS.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_FIGURES.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 96)
    print(
        "THRESHOLD SENSITIVITY ANALYSIS V1"
    )
    print("=" * 96)
    print(
        "No model retraining will be performed."
    )
    print(
        f"Primary K: {PRIMARY_K}"
    )
    print(
        f"Primary alpha: {PRIMARY_ALPHA}"
    )
    print(
        "Sensitivity alphas:",
        SENSITIVITY_ALPHAS,
    )
    print(
        "All thresholds are calibrated "
        "from healthy validation scores only."
    )
    print("=" * 96)

    all_results = (
        collect_all_results()
    )

    summary = (
        summarize_results(
            all_results
        )
    )

    friedman_df = (
        deep_svdd_friedman(
            all_results
        )
    )

    pairwise_df = (
        deep_svdd_pairwise(
            all_results
        )
    )

    summary_path = (
        RESULTS_TABLES
        / "final_threshold_sensitivity_summary.csv"
    )

    friedman_path = (
        RESULTS_STATS
        / "final_threshold_sensitivity_deep_svdd_friedman.csv"
    )

    pairwise_path = (
        RESULTS_STATS
        / "final_threshold_sensitivity_deep_svdd_pairwise_wilcoxon_holm.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    friedman_df.to_csv(
        friedman_path,
        index=False,
    )

    pairwise_df.to_csv(
        pairwise_path,
        index=False,
    )

    fig_path = (
        plot_deep_svdd_threshold_sensitivity(
            summary
        )
    )

    manifest = {
        "analysis": "threshold_sensitivity_v1",
        "models_retrained": False,
        "primary_k": PRIMARY_K,
        "primary_alpha": PRIMARY_ALPHA,
        "sensitivity_alphas": list(
            SENSITIVITY_ALPHAS
        ),
        "seeds": list(SEEDS),
        "models": [
            {
                "model": model,
                "variant": variant,
                "label": label,
            }
            for (
                model,
                variant,
                label,
            ) in MODELS
        ],
        "threshold_policy": (
            "healthy-only split-conformal upper threshold"
        ),
        "damage_used_for_threshold_calibration": False,
        "stored_sensitivity_recomputed_and_verified": True,
        "statistics": {
            "deep_svdd_standard_friedman_metrics": list(
                DEEP_STATS_METRICS
            ),
            "pairwise_test": (
                "paired Wilcoxon signed-rank"
            ),
            "multiple_comparison_correction": (
                "Holm within each metric"
            ),
            "statistical_alpha": 0.05,
        },
        "outputs": {
            "summary": str(
                summary_path
            ),
            "friedman": str(
                friedman_path
            ),
            "pairwise": str(
                pairwise_path
            ),
            "figure": str(
                fig_path
            ),
        },
        "elapsed_seconds": float(
            time.perf_counter()
            - started
        ),
    }

    manifest_path = (
        RUN_OUT
        / "MASTER_MANIFEST.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 96)
    print(
        "THRESHOLD SENSITIVITY FINISHED"
    )
    print("=" * 96)

    print()
    print(
        "Deep SVDD standard summary:"
    )

    cols = [
        "alpha",
        "recall_mean",
        "specificity_mean",
        "f1_mean",
        "balanced_accuracy_mean",
    ]

    deep_summary = summary[
        (summary["model"] == "DeepSVDD")
        & (
            summary["variant"]
            == "standard"
        )
    ].sort_values("alpha")

    print(
        deep_summary[
            cols
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "Friedman tests:"
    )

    print(
        friedman_df.to_string(
            index=False
        )
    )

    print()
    print(
        "Outputs:"
    )
    print(
        " -",
        summary_path,
    )
    print(
        " -",
        friedman_path,
    )
    print(
        " -",
        pairwise_path,
    )
    print(
        " -",
        fig_path,
    )
    print(
        " -",
        manifest_path,
    )


if __name__ == "__main__":
    main()
