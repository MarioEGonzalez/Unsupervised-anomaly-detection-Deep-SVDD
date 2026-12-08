"""
Damage-condition-specific evaluation for the primary Deep SVDD model.

The script evaluates Damage 1-4 separately using the already trained
K=4096 Deep SVDD models and the corresponding healthy-only calibrated
thresholds. It reports condition-specific performance, matched-seed
statistical comparisons, and representative confusion matrices for seed 42.
"""

from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,
    roc_auc_score,
)


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(
    r"C:\Users\Usuario\Documents\3. Unsupervised Structural Damage Detection"
)

RUNS_DIR = PROJECT_ROOT / "04_runs" / "overnight_batch_v1"

METADATA_FILE = (
    PROJECT_ROOT
    / "01_data"
    / "01_verified"
    / "metadata_final"
    / "verified_reconstructed_metadata.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "05_results"
    / "damage_conditions"
)

FIGURE_DIR = OUTPUT_DIR / "figures"


# =============================================================================
# EXPERIMENT SETTINGS
# =============================================================================

SEEDS = (11, 22, 33, 42, 55, 66, 77, 88, 99, 111)

REPRESENTATIVE_SEED = 42

PRIMARY_K = 4096
PRIMARY_ALPHA = 0.05

DAMAGE_STATE_MAP = {
    "crack_level_1": "Damage 1",
    "crack_level_2": "Damage 2",
    "crack_level_3": "Damage 3",
    "crack_level_4": "Damage 4",
}

DAMAGE_ORDER = (
    "Damage 1",
    "Damage 2",
    "Damage 3",
    "Damage 4",
)

METRICS = (
    "roc_auc",
    "recall",
    "balanced_accuracy",
)


# =============================================================================
# UTILITIES
# =============================================================================

def conformal_threshold(
    scores: np.ndarray,
    alpha: float = PRIMARY_ALPHA,
) -> float:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)

    n = len(scores)

    if n == 0:
        raise ValueError("Validation score array is empty.")

    k = math.ceil((n + 1) * (1.0 - alpha))
    k = min(max(k, 1), n)

    return float(np.sort(scores)[k - 1])


def load_metadata() -> pd.DataFrame:
    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found:\n{METADATA_FILE}"
        )

    metadata = pd.read_csv(METADATA_FILE)

    required_columns = {
        "row_index_0based",
        "structural_state",
    }

    missing = required_columns.difference(metadata.columns)

    if missing:
        raise ValueError(
            f"Missing metadata columns: {sorted(missing)}"
        )

    metadata = metadata.copy()

    metadata["row_index_0based"] = (
        metadata["row_index_0based"].astype(np.int64)
    )

    metadata["damage_condition"] = (
        metadata["structural_state"].map(DAMAGE_STATE_MAP)
    )

    counts = (
        metadata["damage_condition"]
        .value_counts()
        .reindex(DAMAGE_ORDER)
    )

    expected = pd.Series(
        [820, 820, 820, 820],
        index=DAMAGE_ORDER,
    )

    if not counts.equals(expected):
        raise ValueError(
            "Unexpected damage-condition counts:\n"
            f"{counts}"
        )

    return metadata


def load_scores(seed: int) -> dict[str, np.ndarray]:
    run_dir = (
        RUNS_DIR
        / f"SVDD_standard_seed{seed:03d}_K{PRIMARY_K}"
    )

    scores_file = run_dir / "scores.npz"

    if not scores_file.exists():
        raise FileNotFoundError(
            f"Score file not found:\n{scores_file}"
        )

    with np.load(scores_file) as data:
        required = {
            "val_scores",
            "healthy_test_scores",
            "damage_idx",
            "damage_scores",
        }

        missing = required.difference(data.files)

        if missing:
            raise ValueError(
                f"Missing arrays in {scores_file}: "
                f"{sorted(missing)}"
            )

        return {
            "val_scores": np.asarray(
                data["val_scores"],
                dtype=np.float64,
            ),
            "healthy_test_scores": np.asarray(
                data["healthy_test_scores"],
                dtype=np.float64,
            ),
            "damage_idx": np.asarray(
                data["damage_idx"],
                dtype=np.int64,
            ),
            "damage_scores": np.asarray(
                data["damage_scores"],
                dtype=np.float64,
            ),
        }


def get_damage_labels(
    damage_idx: np.ndarray,
    metadata: pd.DataFrame,
) -> np.ndarray:
    lookup = metadata.set_index("row_index_0based")

    missing_idx = np.setdiff1d(
        damage_idx,
        lookup.index.to_numpy(dtype=np.int64),
    )

    if len(missing_idx) > 0:
        raise ValueError(
            "Damage indices are missing from the metadata: "
            f"{missing_idx[:10]}"
        )

    labels = (
        lookup.loc[damage_idx, "damage_condition"]
        .to_numpy()
    )

    if pd.isna(labels).any():
        raise ValueError(
            "At least one damaged observation has no damage-condition label."
        )

    return labels.astype(str)


def holm_adjust(p_values: list[float]) -> np.ndarray:
    p_values = np.asarray(
        p_values,
        dtype=np.float64,
    )

    m = len(p_values)

    order = np.argsort(p_values)

    adjusted = np.empty(
        m,
        dtype=np.float64,
    )

    running_max = 0.0

    for rank, idx in enumerate(order):
        multiplier = m - rank

        corrected = multiplier * p_values[idx]

        running_max = max(
            running_max,
            corrected,
        )

        adjusted[idx] = min(
            running_max,
            1.0,
        )

    return adjusted


# =============================================================================
# DAMAGE-CONDITION EVALUATION
# =============================================================================

def evaluate_seed(
    seed: int,
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    data = load_scores(seed)

    val_scores = data["val_scores"]
    healthy_scores = data["healthy_test_scores"]
    damage_idx = data["damage_idx"]
    damage_scores = data["damage_scores"]

    if len(healthy_scores) != 369:
        raise ValueError(
            f"Seed {seed}: expected 369 healthy test observations, "
            f"found {len(healthy_scores)}."
        )

    if len(damage_scores) != 3280:
        raise ValueError(
            f"Seed {seed}: expected 3280 damaged observations, "
            f"found {len(damage_scores)}."
        )

    if len(damage_idx) != len(damage_scores):
        raise ValueError(
            f"Seed {seed}: damage_idx and damage_scores have different lengths."
        )

    threshold = conformal_threshold(
        val_scores,
        PRIMARY_ALPHA,
    )

    damage_labels = get_damage_labels(
        damage_idx,
        metadata,
    )

    rows = []

    representative = {}

    for condition in DAMAGE_ORDER:
        mask = damage_labels == condition

        condition_scores = damage_scores[mask]

        if len(condition_scores) != 820:
            raise ValueError(
                f"Seed {seed}, {condition}: expected 820 observations, "
                f"found {len(condition_scores)}."
            )

        scores = np.concatenate(
            [
                healthy_scores,
                condition_scores,
            ]
        )

        y_true = np.concatenate(
            [
                np.zeros(
                    len(healthy_scores),
                    dtype=np.int64,
                ),
                np.ones(
                    len(condition_scores),
                    dtype=np.int64,
                ),
            ]
        )

        y_pred = (
            scores > threshold
        ).astype(np.int64)

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        )

        tn, fp, fn, tp = cm.ravel()

        specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else np.nan
        )

        roc_auc = roc_auc_score(
            y_true,
            scores,
        )

        recall = recall_score(
            y_true,
            y_pred,
        )

        balanced_accuracy = balanced_accuracy_score(
            y_true,
            y_pred,
        )

        rows.append(
            {
                "seed": seed,
                "damage_condition": condition,
                "n_healthy": len(healthy_scores),
                "n_damage": len(condition_scores),
                "threshold": threshold,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "specificity": float(specificity),
                "roc_auc": float(roc_auc),
                "recall": float(recall),
                "balanced_accuracy": float(
                    balanced_accuracy
                ),
            }
        )

        if seed == REPRESENTATIVE_SEED:
            representative[condition] = {
                "cm": cm,
                "threshold": threshold,
            }

    return pd.DataFrame(rows), representative


# =============================================================================
# SUMMARY
# =============================================================================

def build_summary(
    per_seed: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for condition in DAMAGE_ORDER:
        subset = per_seed[
            per_seed["damage_condition"] == condition
        ]

        row = {
            "damage_condition": condition,
        }

        for metric in METRICS:
            values = subset[
                metric
            ].to_numpy(dtype=np.float64)

            row[f"{metric}_mean"] = float(
                np.mean(values)
            )

            row[f"{metric}_std"] = float(
                np.std(
                    values,
                    ddof=1,
                )
            )

        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# STATISTICAL TESTS
# =============================================================================

def run_friedman_tests(
    per_seed: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for metric in METRICS:
        groups = []

        for condition in DAMAGE_ORDER:
            values = (
                per_seed[
                    per_seed["damage_condition"]
                    == condition
                ]
                .sort_values("seed")[metric]
                .to_numpy(dtype=np.float64)
            )

            groups.append(values)

        statistic, p_value = friedmanchisquare(
            *groups
        )

        rows.append(
            {
                "metric": metric,
                "friedman_chi2": float(statistic),
                "p_value": float(p_value),
            }
        )

    return pd.DataFrame(rows)


def run_pairwise_tests(
    per_seed: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for metric in METRICS:
        comparisons = []
        raw_p_values = []

        for condition_a, condition_b in combinations(
            DAMAGE_ORDER,
            2,
        ):
            a = (
                per_seed[
                    per_seed["damage_condition"]
                    == condition_a
                ]
                .sort_values("seed")[metric]
                .to_numpy(dtype=np.float64)
            )

            b = (
                per_seed[
                    per_seed["damage_condition"]
                    == condition_b
                ]
                .sort_values("seed")[metric]
                .to_numpy(dtype=np.float64)
            )

            statistic, p_value = wilcoxon(
                a,
                b,
                alternative="two-sided",
                zero_method="wilcox",
            )

            comparisons.append(
                {
                    "metric": metric,
                    "condition_a": condition_a,
                    "condition_b": condition_b,
                    "wilcoxon_statistic": float(
                        statistic
                    ),
                    "p_value_raw": float(
                        p_value
                    ),
                }
            )

            raw_p_values.append(
                float(p_value)
            )

        adjusted = holm_adjust(
            raw_p_values
        )

        for result, p_holm in zip(
            comparisons,
            adjusted,
        ):
            result["p_value_holm"] = float(
                p_holm
            )

            result["significant_0.05"] = bool(
                p_holm < 0.05
            )

            rows.append(result)

    return pd.DataFrame(rows)


# =============================================================================
# REPRESENTATIVE CONFUSION MATRICES
# =============================================================================

def plot_confusion_matrices(
    representative: dict,
) -> None:
    if not representative:
        raise ValueError(
            "Representative seed results are unavailable."
        )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 8),
    )

    axes = axes.ravel()

    for ax, condition in zip(
        axes,
        DAMAGE_ORDER,
    ):
        cm = representative[
            condition
        ]["cm"].astype(np.int64)

        row_sums = cm.sum(
            axis=1,
            keepdims=True,
        )

        proportions = (
            cm / row_sums
        )

        image = ax.imshow(
            proportions,
            vmin=0.0,
            vmax=1.0,
            cmap="Blues",
        )

        for i in range(2):
            for j in range(2):
                value = int(
                    cm[i, j]
                )

                percentage = (
                    proportions[i, j]
                    * 100.0
                )

                text_color = (
                    "white"
                    if proportions[i, j] > 0.55
                    else "black"
                )

                ax.text(
                    j,
                    i,
                    f"{value}\n({percentage:.1f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=11,
                )

        ax.set_xticks(
            [0, 1],
            labels=[
                "Healthy",
                "Damage",
            ],
        )

        ax.set_yticks(
            [0, 1],
            labels=[
                "Healthy",
                condition,
            ],
        )

        ax.set_xlabel(
            "Predicted class"
        )

        ax.set_ylabel(
            "True class"
        )

        ax.set_title(
            f"Healthy vs {condition}"
        )

    fig.suptitle(
        "Damage-specific confusion matrices for standard Deep SVDD\n"
        f"(K = {PRIMARY_K}, representative seed = {REPRESENTATIVE_SEED})",
        fontsize=13,
    )

    fig.tight_layout(
        rect=[
            0.0,
            0.0,
            1.0,
            0.94,
        ]
    )

    png_path = (
        FIGURE_DIR
        / "damage_condition_confusion_seed42.png"
    )

    pdf_path = (
        FIGURE_DIR
        / "damage_condition_confusion_seed42.pdf"
    )

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(fig)


# =============================================================================
# REPRESENTATIVE CONFUSION MATRIX TABLE
# =============================================================================

def build_representative_table(
    per_seed: pd.DataFrame,
) -> pd.DataFrame:
    subset = (
        per_seed[
            per_seed["seed"]
            == REPRESENTATIVE_SEED
        ]
        .copy()
    )

    subset["damage_condition"] = pd.Categorical(
        subset["damage_condition"],
        categories=DAMAGE_ORDER,
        ordered=True,
    )

    subset = subset.sort_values(
        "damage_condition"
    )

    return subset[
        [
            "seed",
            "damage_condition",
            "tn",
            "fp",
            "fn",
            "tp",
            "specificity",
            "recall",
            "balanced_accuracy",
            "roc_auc",
            "threshold",
        ]
    ]


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata = load_metadata()

    all_results = []

    representative = {}

    for seed in SEEDS:
        seed_results, seed_representative = (
            evaluate_seed(
                seed,
                metadata,
            )
        )

        all_results.append(
            seed_results
        )

        if seed == REPRESENTATIVE_SEED:
            representative = (
                seed_representative
            )

    per_seed = pd.concat(
        all_results,
        ignore_index=True,
    )

    condition_order = {
        condition: index
        for index, condition in enumerate(
            DAMAGE_ORDER
        )
    }

    per_seed["_condition_order"] = (
        per_seed["damage_condition"]
        .map(condition_order)
    )

    per_seed = (
        per_seed
        .sort_values(
            [
                "seed",
                "_condition_order",
            ]
        )
        .drop(
            columns="_condition_order"
        )
        .reset_index(
            drop=True
        )
    )

    summary = build_summary(
        per_seed
    )

    friedman = run_friedman_tests(
        per_seed
    )

    pairwise = run_pairwise_tests(
        per_seed
    )

    representative_table = (
        build_representative_table(
            per_seed
        )
    )

    per_seed.to_csv(
        OUTPUT_DIR
        / "damage_condition_per_seed.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR
        / "damage_condition_summary.csv",
        index=False,
    )

    friedman.to_csv(
        OUTPUT_DIR
        / "damage_condition_friedman.csv",
        index=False,
    )

    pairwise.to_csv(
        OUTPUT_DIR
        / "damage_condition_wilcoxon_holm.csv",
        index=False,
    )

    representative_table.to_csv(
        OUTPUT_DIR
        / "damage_condition_seed42_confusion.csv",
        index=False,
    )

    plot_confusion_matrices(
        representative
    )

    print("=" * 80)
    print("DAMAGE-CONDITION-SPECIFIC ANALYSIS")
    print("=" * 80)

    print("\nSummary:")
    print(
        summary.to_string(
            index=False
        )
    )

    print("\nFriedman tests:")
    print(
        friedman.to_string(
            index=False
        )
    )

    print("\nHolm-corrected pairwise Wilcoxon tests:")
    print(
        pairwise.to_string(
            index=False
        )
    )

    print(
        "\nRepresentative seed-42 confusion matrices:"
    )

    print(
        representative_table.to_string(
            index=False
        )
    )

    print(
        f"\nResults saved in:\n{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
