"""
Damage-prevalence sensitivity analysis for the primary Deep SVDD model.

Uses the observed seed-level recall and specificity from the 10 already-trained
K=4096 models and recalculates expected precision and F1-score for assumed
damage prevalences of 1%, 5%, 10%, 20% and the original benchmark prevalence.
"""

from pathlib import Path
import math
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(r"C:\Users\Usuario\Documents\3. Unsupervised Structural Damage Detection")
RUNS = ROOT / "04_runs" / "overnight_batch_v1"
OUT = ROOT / "05_results" / "reviewer4_prevalence_analysis"

SEEDS = (11, 22, 33, 42, 55, 66, 77, 88, 99, 111)
ALPHA = 0.05
BENCHMARK_PREVALENCE = 3280 / (3280 + 369)
PREVALENCES = (0.01, 0.05, 0.10, 0.20, BENCHMARK_PREVALENCE)


def conformal_threshold(scores, alpha=ALPHA):
    scores = np.asarray(scores, dtype=float).ravel()
    n = len(scores)
    k = min(max(math.ceil((n + 1) * (1 - alpha)), 1), n)
    return float(np.sort(scores)[k - 1])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    for seed in SEEDS:
        path = RUNS / f"SVDD_standard_seed{seed:03d}_K4096" / "scores.npz"
        with np.load(path) as d:
            val_scores = d["val_scores"].astype(float)
            healthy_scores = d["healthy_test_scores"].astype(float)
            damage_scores = d["damage_scores"].astype(float)

        threshold = conformal_threshold(val_scores)

        scores = np.concatenate([healthy_scores, damage_scores])
        y_true = np.concatenate([
            np.zeros(len(healthy_scores), dtype=int),
            np.ones(len(damage_scores), dtype=int),
        ])
        y_pred = (scores > threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        recall = tp / (tp + fn)
        specificity = tn / (tn + fp)
        balanced_accuracy = (recall + specificity) / 2

        for prevalence in PREVALENCES:
            precision = (
                recall * prevalence
                / (
                    recall * prevalence
                    + (1 - specificity) * (1 - prevalence)
                )
            )
            f1 = 2 * precision * recall / (precision + recall)

            rows.append({
                "seed": seed,
                "damage_prevalence": prevalence,
                "precision": precision,
                "f1": f1,
                "recall": recall,
                "specificity": specificity,
                "balanced_accuracy": balanced_accuracy,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "prevalence_sensitivity_per_seed.csv", index=False)

    summary = (
        df.groupby("damage_prevalence")[
            ["precision", "f1", "recall", "specificity", "balanced_accuracy"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.to_csv(OUT / "prevalence_sensitivity_summary.csv", index=False)

    print(summary.to_string(index=False))
    print(f"\nResults saved in:\n{OUT}")


if __name__ == "__main__":
    main()
