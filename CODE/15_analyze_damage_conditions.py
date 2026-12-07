"""
Damage-condition analysis for the primary Deep SVDD model.

Uses the 10 already-trained K=4096 models and the healthy-only alpha=0.05
threshold. Reports ROC-AUC, recall and balanced accuracy for Damage 1-4,
including Friedman and Holm-corrected pairwise Wilcoxon tests.
"""

from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import roc_auc_score, recall_score, balanced_accuracy_score

ROOT = Path(r"C:\Users\Usuario\Documents\3. Unsupervised Structural Damage Detection")
RUNS = ROOT / "04_runs" / "overnight_batch_v1"
OUT = ROOT / "05_results" / "reviewer4_damage_conditions"

SEEDS = (11, 22, 33, 42, 55, 66, 77, 88, 99, 111)
ALPHA = 0.05
DAMAGE_START = 2460
N_PER_DAMAGE = 820


def conformal_threshold(scores, alpha=ALPHA):
    scores = np.asarray(scores, dtype=float).ravel()
    n = len(scores)
    k = min(max(math.ceil((n + 1) * (1 - alpha)), 1), n)
    return float(np.sort(scores)[k - 1])


def damage_label(global_idx):
    d = int(global_idx) - DAMAGE_START
    if not 0 <= d < 4 * N_PER_DAMAGE:
        raise ValueError(f"Unexpected damage index: {global_idx}")
    return d // N_PER_DAMAGE + 1


def holm_adjust(pvals):
    pvals = np.asarray(pvals, dtype=float)
    order = np.argsort(pvals)
    out = np.empty_like(pvals)
    running = 0.0
    m = len(pvals)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        out[idx] = min(running, 1.0)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    for seed in SEEDS:
        path = RUNS / f"SVDD_standard_seed{seed:03d}_K4096" / "scores.npz"
        with np.load(path) as d:
            val_scores = d["val_scores"].astype(float)
            healthy_scores = d["healthy_test_scores"].astype(float)
            damage_idx = d["damage_idx"].astype(int)
            damage_scores = d["damage_scores"].astype(float)

        threshold = conformal_threshold(val_scores)
        y_h = np.zeros(len(healthy_scores), dtype=int)
        labels = np.array([damage_label(i) for i in damage_idx], dtype=int)

        for damage in range(1, 5):
            mask = labels == damage
            scores = np.concatenate([healthy_scores, damage_scores[mask]])
            y_true = np.concatenate([y_h, np.ones(mask.sum(), dtype=int)])
            y_pred = (scores > threshold).astype(int)

            rows.append({
                "seed": seed,
                "damage_condition": f"Damage {damage}",
                "n_healthy": len(healthy_scores),
                "n_damage": int(mask.sum()),
                "threshold": threshold,
                "roc_auc": roc_auc_score(y_true, scores),
                "recall": recall_score(y_true, y_pred),
                "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "damage_condition_per_seed.csv", index=False)

    summary = (
        df.groupby("damage_condition")[["roc_auc", "recall", "balanced_accuracy"]]
        .agg(["mean", "std"])
    )
    summary.to_csv(OUT / "damage_condition_summary.csv")

    friedman_rows = []
    pairwise_rows = []

    for metric in ("roc_auc", "recall", "balanced_accuracy"):
        pivot = df.pivot(index="seed", columns="damage_condition", values=metric)
        cols = [f"Damage {i}" for i in range(1, 5)]

        stat, p = friedmanchisquare(*[pivot[c].values for c in cols])
        friedman_rows.append({
            "metric": metric,
            "friedman_chi2": stat,
            "p_value": p,
        })

        raw = []
        for i in range(4):
            for j in range(i + 1, 4):
                stat_w, p_w = wilcoxon(
                    pivot[cols[i]].values,
                    pivot[cols[j]].values,
                    alternative="two-sided",
                )
                raw.append({
                    "metric": metric,
                    "condition_1": cols[i],
                    "condition_2": cols[j],
                    "wilcoxon_statistic": stat_w,
                    "p_raw": p_w,
                })

        adjusted = holm_adjust([r["p_raw"] for r in raw])
        for r, p_holm in zip(raw, adjusted):
            r["p_holm"] = p_holm
            r["significant_0_05"] = p_holm < 0.05
            pairwise_rows.append(r)

    pd.DataFrame(friedman_rows).to_csv(
        OUT / "damage_condition_friedman.csv", index=False
    )
    pd.DataFrame(pairwise_rows).to_csv(
        OUT / "damage_condition_wilcoxon_holm.csv", index=False
    )

    print(summary)
    print(f"\nResults saved in:\n{OUT}")


if __name__ == "__main__":
    main()
