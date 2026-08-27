
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, t, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(
    r"C:\Users\Usuario\Documents\3. Unsupervised Structural Damage Detection"
)

RUN_OVERNIGHT = PROJECT_ROOT / "04_runs" / "overnight_batch_v1"
RUN_FINAL = PROJECT_ROOT / "04_runs" / "final_analysis_v1"
RESULTS_DIR = PROJECT_ROOT / "05_results" / "tables"
STATS_DIR = PROJECT_ROOT / "05_results" / "statistics"

OVERNIGHT_PRIMARY = RESULTS_DIR / "overnight_batch_primary_results.csv"
K_ALL_PRIMARY = RESULTS_DIR / "k_sensitivity_all_k_primary_results.csv"

SEEDS = (11, 22, 33, 42, 55, 66, 77, 88, 99, 111)
AMPLITUDES = (0.5, 1.0, 2.0, 3.0)
PRIMARY_ALPHA = 0.05

MAIN_MODELS = (
    ("IsolationForest", "standard"),
    ("Autoencoder", "standard"),
    ("DeepSVDD", "standard"),
    ("DeepSVDD", "dispersion"),
)

METRICS = (
    "roc_auc",
    "average_precision",
    "f1",
    "balanced_accuracy",
    "recall",
    "specificity",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def build_reconstructed_metadata() -> pd.DataFrame:
    """
    Reconstruct amplitude metadata from the documented contiguous ordering:
    healthy: 4 amplitude blocks of 615;
    each of 4 damage states: 4 amplitude blocks of 205.
    """
    rows = []

    idx = 0
    for amp in AMPLITUDES:
        for _ in range(615):
            rows.append({
                "index": idx,
                "condition": "healthy",
                "damage_state": "healthy",
                "amplitude": float(amp),
                "metadata_status": "RECONSTRUCTED",
            })
            idx += 1

    for damage_state in range(1, 5):
        for amp in AMPLITUDES:
            for _ in range(205):
                rows.append({
                    "index": idx,
                    "condition": "damage",
                    "damage_state": f"D{damage_state}",
                    "amplitude": float(amp),
                    "metadata_status": "RECONSTRUCTED",
                })
                idx += 1

    df = pd.DataFrame(rows)
    if len(df) != 5740:
        raise RuntimeError("Reconstructed metadata length mismatch.")
    return df


def conformal_threshold(scores, alpha=PRIMARY_ALPHA):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if scores.size == 0:
        raise ValueError("Empty calibration scores.")
    if not np.isfinite(scores).all():
        raise ValueError("Calibration scores contain NaN/Inf.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0,1).")

    n = len(scores)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    threshold = float(np.sort(scores)[k - 1])

    return {
        "alpha": float(alpha),
        "n_calibration": int(n),
        "order_statistic_1based": int(k),
        "threshold": threshold,
    }


def evaluate_scores(healthy_scores, damage_scores, threshold):
    healthy_scores = np.asarray(healthy_scores, dtype=np.float64)
    damage_scores = np.asarray(damage_scores, dtype=np.float64)

    y_true = np.concatenate([
        np.zeros(len(healthy_scores), dtype=int),
        np.ones(len(damage_scores), dtype=int),
    ])
    scores = np.concatenate([healthy_scores, damage_scores])
    y_pred = (scores > threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "specificity": float(tn / (tn + fp)),
        "false_positive_rate": float(fp / (tn + fp)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(
            average_precision_score(y_true, scores)
        ),
    }


def mean_ci95(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return {
            "n": 0, "mean": np.nan, "std": np.nan,
            "ci95_low": np.nan, "ci95_high": np.nan
        }

    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1)) if n > 1 else 0.0

    if n > 1:
        half = float(t.ppf(0.975, n - 1) * std / np.sqrt(n))
    else:
        half = 0.0

    return {
        "n": int(n),
        "mean": mean,
        "std": std,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
    }


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p

    order = np.argsort(p)
    adjusted_sorted = np.empty(m, dtype=np.float64)

    running = 0.0
    for rank, idx in enumerate(order):
        raw = p[idx]
        adj = (m - rank) * raw
        running = max(running, adj)
        adjusted_sorted[rank] = min(running, 1.0)

    adjusted = np.empty(m, dtype=np.float64)
    for rank, idx in enumerate(order):
        adjusted[idx] = adjusted_sorted[rank]

    return adjusted


def model_run_name(model, variant, seed, k=4096):
    if model == "IsolationForest":
        return f"IF_seed{seed:03d}_K{k:04d}"
    if model == "Autoencoder":
        return f"AE_seed{seed:03d}_K{k:04d}"
    if model == "DeepSVDD" and variant == "standard":
        return f"SVDD_standard_seed{seed:03d}_K{k:04d}"
    if model == "DeepSVDD" and variant == "dispersion":
        return f"SVDD_dispersion_seed{seed:03d}_K{k:04d}"
    raise ValueError((model, variant))


def load_score_bundle(model, variant, seed, k=4096):
    run_dir = RUN_OVERNIGHT / model_run_name(model, variant, seed, k)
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


def verify_threshold(bundle, metrics):
    recomputed = conformal_threshold(
        bundle["val_scores"], PRIMARY_ALPHA
    )
    stored = float(metrics["primary"]["threshold"])

    if not np.isclose(
        recomputed["threshold"], stored, rtol=1e-10, atol=1e-12
    ):
        raise RuntimeError(
            f"Threshold mismatch: recomputed={recomputed['threshold']}, "
            f"stored={stored}"
        )
    return stored


def amplitude_analysis(metadata):
    amp_map = metadata.set_index("index")["amplitude"].to_dict()
    rows = []

    for model, variant in MAIN_MODELS:
        for seed in SEEDS:
            bundle, metrics_json = load_score_bundle(
                model, variant, seed, 4096
            )
            threshold = verify_threshold(bundle, metrics_json)

            healthy_idx = bundle["healthy_test_idx"]
            healthy_scores = bundle["healthy_test_scores"]
            damage_idx = bundle["damage_idx"]
            damage_scores = bundle["damage_scores"]

            healthy_amp = np.array(
                [amp_map[int(i)] for i in healthy_idx], dtype=float
            )
            damage_amp = np.array(
                [amp_map[int(i)] for i in damage_idx], dtype=float
            )

            for amp in AMPLITUDES:
                hm = healthy_amp == amp
                dm = damage_amp == amp

                if int(dm.sum()) != 820:
                    raise RuntimeError(
                        f"Damage amplitude count mismatch amp={amp}: "
                        f"{dm.sum()}"
                    )
                if int(hm.sum()) not in (92, 93):
                    raise RuntimeError(
                        f"Healthy test amplitude count mismatch "
                        f"seed={seed}, amp={amp}: {hm.sum()}"
                    )

                met = evaluate_scores(
                    healthy_scores[hm],
                    damage_scores[dm],
                    threshold,
                )

                rows.append({
                    "model": model,
                    "variant": variant,
                    "seed": seed,
                    "k": 4096,
                    "amplitude": amp,
                    "threshold_global_alpha05": threshold,
                    "n_healthy_test": int(hm.sum()),
                    "n_damage": int(dm.sum()),
                    **met,
                })

    return pd.DataFrame(rows)


def summarize_grouped(df, group_cols, metrics=METRICS):
    rows = []
    for keys, grp in df.groupby(list(group_cols), dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        base["n_runs"] = int(grp["seed"].nunique())

        for metric in metrics:
            ci = mean_ci95(grp[metric].values)
            base[f"{metric}_mean"] = ci["mean"]
            base[f"{metric}_std"] = ci["std"]
            base[f"{metric}_ci95_low"] = ci["ci95_low"]
            base[f"{metric}_ci95_high"] = ci["ci95_high"]

        rows.append(base)

    return pd.DataFrame(rows)


def main_model_summary_and_stats():
    if not OVERNIGHT_PRIMARY.exists():
        raise FileNotFoundError(OVERNIGHT_PRIMARY)

    df = pd.read_csv(OVERNIGHT_PRIMARY)
    df = df[df["k"] == 4096].copy()

    keep = []
    for model, variant in MAIN_MODELS:
        mask = (df["model"] == model) & (df["variant"] == variant)
        keep.append(df[mask])
    df = pd.concat(keep, ignore_index=True)

    summary = summarize_grouped(
        df, ("model", "variant"), METRICS
    )

    comparisons = [
        ("IsolationForest", "standard", "IF"),
        ("Autoencoder", "standard", "AE"),
        ("DeepSVDD", "dispersion", "SVDD_dispersion"),
    ]

    paired_rows = []
    for metric in METRICS:
        metric_rows = []

        ref = (
            df[
                (df["model"] == "DeepSVDD")
                & (df["variant"] == "standard")
            ][["seed", metric]]
            .rename(columns={metric: "ref"})
        )

        for model, variant, label in comparisons:
            comp = (
                df[
                    (df["model"] == model)
                    & (df["variant"] == variant)
                ][["seed", metric]]
                .rename(columns={metric: "comp"})
            )

            merged = ref.merge(comp, on="seed", how="inner")
            if len(merged) != 10:
                raise RuntimeError(
                    f"Paired seed count !=10 for {metric} vs {label}"
                )

            diff = merged["ref"].values - merged["comp"].values

            try:
                stat, p = wilcoxon(
                    merged["ref"].values,
                    merged["comp"].values,
                    alternative="two-sided",
                    zero_method="wilcox",
                    method="auto",
                )
            except ValueError:
                stat, p = 0.0, 1.0

            ci = mean_ci95(diff)

            metric_rows.append({
                "metric": metric,
                "reference": "DeepSVDD_standard",
                "comparator": label,
                "n_pairs": 10,
                "mean_difference_ref_minus_comp": ci["mean"],
                "difference_ci95_low": ci["ci95_low"],
                "difference_ci95_high": ci["ci95_high"],
                "wilcoxon_statistic": float(stat),
                "p_raw": float(p),
            })

        adj = holm_adjust([r["p_raw"] for r in metric_rows])
        for r, p_adj in zip(metric_rows, adj):
            r["p_holm_within_metric"] = float(p_adj)
            r["significant_0_05"] = bool(p_adj < 0.05)
            paired_rows.append(r)

    return df, summary, pd.DataFrame(paired_rows)


def k_sensitivity_stats():
    if not K_ALL_PRIMARY.exists():
        raise FileNotFoundError(K_ALL_PRIMARY)

    df = pd.read_csv(K_ALL_PRIMARY)
    summary = summarize_grouped(
        df, ("model", "variant", "k"), METRICS
    )

    friedman_rows = []
    pairwise_rows = []

    for (model, variant), grp in df.groupby(
        ["model", "variant"], dropna=False
    ):
        for metric in ("roc_auc", "f1", "balanced_accuracy"):
            pivot = grp.pivot(
                index="seed", columns="k", values=metric
            ).sort_index(axis=1)

            if list(pivot.columns) != [1024, 2048, 4096, 8192]:
                raise RuntimeError(
                    f"Incomplete K grid for {model}/{variant}/{metric}"
                )
            if pivot.shape != (10, 4):
                raise RuntimeError(
                    f"Unexpected K pivot shape {pivot.shape}"
                )

            stat, p = friedmanchisquare(
                *[pivot[k].values for k in pivot.columns]
            )

            friedman_rows.append({
                "model": model,
                "variant": variant,
                "metric": metric,
                "n_seeds": 10,
                "friedman_chi2": float(stat),
                "p_value": float(p),
            })

            raw_pair = []
            ks = list(pivot.columns)
            for i in range(len(ks)):
                for j in range(i + 1, len(ks)):
                    k1, k2 = ks[i], ks[j]
                    stat_w, p_w = wilcoxon(
                        pivot[k1].values,
                        pivot[k2].values,
                        alternative="two-sided",
                        zero_method="wilcox",
                        method="auto",
                    )
                    diff_ci = mean_ci95(
                        pivot[k1].values - pivot[k2].values
                    )
                    raw_pair.append({
                        "model": model,
                        "variant": variant,
                        "metric": metric,
                        "k1": int(k1),
                        "k2": int(k2),
                        "mean_difference_k1_minus_k2": diff_ci["mean"],
                        "difference_ci95_low": diff_ci["ci95_low"],
                        "difference_ci95_high": diff_ci["ci95_high"],
                        "wilcoxon_statistic": float(stat_w),
                        "p_raw": float(p_w),
                    })

            adj = holm_adjust([r["p_raw"] for r in raw_pair])
            for r, p_adj in zip(raw_pair, adj):
                r["p_holm_within_model_metric"] = float(p_adj)
                r["significant_0_05"] = bool(p_adj < 0.05)
                pairwise_rows.append(r)

    return (
        df,
        summary,
        pd.DataFrame(friedman_rows),
        pd.DataFrame(pairwise_rows),
    )


def amplitude_stats(amplitude_df):
    deep = amplitude_df[
        (amplitude_df["model"] == "DeepSVDD")
        & (amplitude_df["variant"] == "standard")
    ].copy()

    friedman_rows = []
    pairwise_rows = []

    for metric in ("roc_auc", "f1", "balanced_accuracy", "recall"):
        pivot = deep.pivot(
            index="seed", columns="amplitude", values=metric
        ).sort_index(axis=1)

        if list(pivot.columns) != [0.5, 1.0, 2.0, 3.0]:
            raise RuntimeError(
                f"Incomplete amplitude grid for {metric}"
            )

        stat, p = friedmanchisquare(
            *[pivot[a].values for a in pivot.columns]
        )
        friedman_rows.append({
            "model": "DeepSVDD",
            "variant": "standard",
            "k": 4096,
            "metric": metric,
            "n_seeds": 10,
            "friedman_chi2": float(stat),
            "p_value": float(p),
        })

        raw_pair = []
        amps = list(pivot.columns)
        for i in range(len(amps)):
            for j in range(i + 1, len(amps)):
                a1, a2 = amps[i], amps[j]
                stat_w, p_w = wilcoxon(
                    pivot[a1].values,
                    pivot[a2].values,
                    alternative="two-sided",
                    zero_method="wilcox",
                    method="auto",
                )
                diff_ci = mean_ci95(
                    pivot[a1].values - pivot[a2].values
                )
                raw_pair.append({
                    "metric": metric,
                    "amplitude_1": float(a1),
                    "amplitude_2": float(a2),
                    "mean_difference_a1_minus_a2": diff_ci["mean"],
                    "difference_ci95_low": diff_ci["ci95_low"],
                    "difference_ci95_high": diff_ci["ci95_high"],
                    "wilcoxon_statistic": float(stat_w),
                    "p_raw": float(p_w),
                })

        adj = holm_adjust([r["p_raw"] for r in raw_pair])
        for r, p_adj in zip(raw_pair, adj):
            r["p_holm_within_metric"] = float(p_adj)
            r["significant_0_05"] = bool(p_adj < 0.05)
            pairwise_rows.append(r)

    return (
        pd.DataFrame(friedman_rows),
        pd.DataFrame(pairwise_rows),
    )


def preflight():
    missing = []
    for p in (OVERNIGHT_PRIMARY, K_ALL_PRIMARY):
        if not p.exists():
            missing.append(str(p))

    for model, variant in MAIN_MODELS:
        for seed in SEEDS:
            d = RUN_OVERNIGHT / model_run_name(
                model, variant, seed, 4096
            )
            for fname in ("scores.npz", "metrics.json"):
                if not (d / fname).exists():
                    missing.append(str(d / fname))

    if missing:
        raise FileNotFoundError(
            "Missing required files:\n" + "\n".join(missing[:30])
            + ("\n..." if len(missing) > 30 else "")
        )


def main():
    started = time.perf_counter()

    RUN_FINAL.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    STATS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print("FINAL ANALYSIS V1")
    print("=" * 96)
    print("No model training will be performed.")
    print("Analyses:")
    print("- main K=4096 comparison with 95% CI")
    print("- paired Wilcoxon + Holm")
    print("- complete K sensitivity statistics")
    print("- per-amplitude analysis (0.5, 1, 2, 3)")
    print("- Deep SVDD amplitude Friedman + Wilcoxon-Holm")
    print("=" * 96)

    preflight()

    metadata = build_reconstructed_metadata()
    metadata.to_csv(
        RUN_FINAL / "reconstructed_amplitude_metadata.csv",
        index=False,
    )

    main_df, main_summary, main_stats = (
        main_model_summary_and_stats()
    )
    main_summary.to_csv(
        RESULTS_DIR / "final_main_model_summary_k4096.csv",
        index=False,
    )
    main_stats.to_csv(
        STATS_DIR / "final_main_model_paired_wilcoxon_holm.csv",
        index=False,
    )

    (
        k_df,
        k_summary,
        k_friedman,
        k_pairwise,
    ) = k_sensitivity_stats()

    k_summary.to_csv(
        RESULTS_DIR / "final_k_sensitivity_summary_ci95.csv",
        index=False,
    )
    k_friedman.to_csv(
        STATS_DIR / "final_k_sensitivity_friedman.csv",
        index=False,
    )
    k_pairwise.to_csv(
        STATS_DIR / "final_k_sensitivity_pairwise_wilcoxon_holm.csv",
        index=False,
    )

    amp_df = amplitude_analysis(metadata)
    amp_df.to_csv(
        RESULTS_DIR / "final_by_amplitude_primary_results.csv",
        index=False,
    )

    amp_summary = summarize_grouped(
        amp_df,
        ("model", "variant", "amplitude"),
        METRICS,
    )
    amp_summary.to_csv(
        RESULTS_DIR / "final_by_amplitude_summary_ci95.csv",
        index=False,
    )

    deep_amp_summary = amp_summary[
        (amp_summary["model"] == "DeepSVDD")
        & (amp_summary["variant"] == "standard")
    ].copy()
    deep_amp_summary.to_csv(
        RESULTS_DIR / "final_deep_svdd_by_amplitude_summary.csv",
        index=False,
    )

    amp_friedman, amp_pairwise = amplitude_stats(amp_df)
    amp_friedman.to_csv(
        STATS_DIR / "final_deep_svdd_amplitude_friedman.csv",
        index=False,
    )
    amp_pairwise.to_csv(
        STATS_DIR
        / "final_deep_svdd_amplitude_pairwise_wilcoxon_holm.csv",
        index=False,
    )

    manifest = {
        "analysis": "final_analysis_v1",
        "models_retrained": False,
        "primary_k": 4096,
        "primary_alpha": PRIMARY_ALPHA,
        "seeds": list(SEEDS),
        "amplitudes": list(AMPLITUDES),
        "amplitude_metadata_status": "RECONSTRUCTED",
        "amplitude_reconstruction_rule": {
            "healthy": "4 contiguous amplitude blocks x 615",
            "damage": (
                "4 contiguous damage-state blocks; within each, "
                "4 amplitude blocks x 205"
            ),
        },
        "threshold_policy": (
            "global per-run healthy-validation split-conformal "
            "threshold; no per-amplitude recalibration"
        ),
        "inputs": {
            str(OVERNIGHT_PRIMARY): sha256_file(OVERNIGHT_PRIMARY),
            str(K_ALL_PRIMARY): sha256_file(K_ALL_PRIMARY),
        },
        "outputs": {
            "main_summary": str(
                RESULTS_DIR / "final_main_model_summary_k4096.csv"
            ),
            "main_stats": str(
                STATS_DIR
                / "final_main_model_paired_wilcoxon_holm.csv"
            ),
            "k_summary": str(
                RESULTS_DIR / "final_k_sensitivity_summary_ci95.csv"
            ),
            "by_amplitude_summary": str(
                RESULTS_DIR / "final_by_amplitude_summary_ci95.csv"
            ),
            "deep_svdd_by_amplitude": str(
                RESULTS_DIR
                / "final_deep_svdd_by_amplitude_summary.csv"
            ),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }

    (RUN_FINAL / "MASTER_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("FINAL ANALYSIS FINISHED")
    print(
        "Main summary:",
        RESULTS_DIR / "final_main_model_summary_k4096.csv",
    )
    print(
        "Per-amplitude Deep SVDD:",
        RESULTS_DIR
        / "final_deep_svdd_by_amplitude_summary.csv",
    )
    print(
        "Statistics:",
        STATS_DIR / "final_main_model_paired_wilcoxon_holm.csv",
    )
    print(
        "Manifest:",
        RUN_FINAL / "MASTER_MANIFEST.json",
    )


if __name__ == "__main__":
    main()
