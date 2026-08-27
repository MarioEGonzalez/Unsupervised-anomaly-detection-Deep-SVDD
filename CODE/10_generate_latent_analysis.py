
from __future__ import annotations

import gc
import json
import os
import shutil
import time
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

PROJECT_ROOT = Path(
    r"C:\Users\Usuario\Documents\3. Unsupervised Structural Damage Detection"
)

PROCESSED_DIR = PROJECT_ROOT / "01_data" / "04_processed"
SPLITS_DIR = PROJECT_ROOT / "01_data" / "02_splits"

SOURCE_RUN = PROJECT_ROOT / "04_runs" / "overnight_batch_v1"
RUN_OUT = PROJECT_ROOT / "04_runs" / "latent_analysis_v1"

RESULTS_FIGURES = PROJECT_ROOT / "05_results" / "figures"
RESULTS_TABLES = PROJECT_ROOT / "05_results" / "tables"
FINAL_MODELS = PROJECT_ROOT / "05_results" / "final_models"
MANUSCRIPT_FIGURES = PROJECT_ROOT / "06_manuscript" / "figures"

REPRESENTATIVE_SEED = 42
PRIMARY_K = 4096
PRIMARY_ALPHA = 0.05
LATENT_DIM = 64

SVDD_EPOCHS = 500
SVDD_BATCH = 32
SVDD_PATIENCE = 50
SVDD_MIN_DELTA = 1e-7
SVDD_LR = 1e-3
SVDD_L2 = 1e-6

RUN_NAME = "SVDD_standard_seed042_K4096"

# Reproduction tolerance: intentionally strict because this script recreates
# the exact predefined seed-42 run before exposing new latent-space figures.
SCORE_RTOL = 1e-4
SCORE_ATOL = 1e-7
CENTER_RTOL = 1e-5
CENTER_ATOL = 1e-7

# Figure style requested for the manuscript.
HEALTHY_COLOR = "#BFD7EA"
DAMAGE_COLOR = "#6FA8DC"
CENTER_COLOR = "#1F4E79"
EDGE_COLOR = "#2F5597"
GRID_COLOR = "#D9EAF7"


def expected_output_names():
    return [
        "latent_pca_2d_seed042.pdf",
        "latent_pca_3d_seed042.pdf",
        "deep_svdd_score_violin_seed042.pdf",
        "latent_geometry_seed042.csv",
        "latent_embeddings_seed042.npz",
        "deep_svdd_center_seed042.npy",
        "deep_svdd_standard_seed042.weights.h5",
    ]


def score_reproduction_diagnostics(saved, regenerated):
    a = np.asarray(saved, dtype=np.float64).reshape(-1)
    b = np.asarray(regenerated, dtype=np.float64).reshape(-1)

    if a.shape != b.shape:
        raise ValueError(
            f"Score shape mismatch: saved={a.shape}, regenerated={b.shape}"
        )

    diff = b - a
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    denom = float(np.sqrt(np.mean(a ** 2)))
    relative_rmse = rmse / max(denom, np.finfo(float).eps)

    return {
        "n": int(a.size),
        "max_abs_difference": float(np.max(np.abs(diff))) if a.size else 0.0,
        "rmse": rmse,
        "relative_rmse": float(relative_rmse),
        "allclose": bool(
            np.allclose(
                a,
                b,
                rtol=SCORE_RTOL,
                atol=SCORE_ATOL,
            )
        ),
    }


def compute_geometry_metrics(
    healthy,
    damaged,
    fixed_center,
    space_name,
    explained_variance_ratio_sum=np.nan,
):
    healthy = np.asarray(healthy, dtype=np.float64)
    damaged = np.asarray(damaged, dtype=np.float64)
    center = np.asarray(fixed_center, dtype=np.float64).reshape(-1)

    if healthy.ndim != 2 or damaged.ndim != 2:
        raise ValueError("healthy and damaged must be 2D arrays.")
    if healthy.shape[1] != damaged.shape[1]:
        raise ValueError("Healthy/damaged dimensionality mismatch.")
    if center.shape[0] != healthy.shape[1]:
        raise ValueError("Fixed-center dimensionality mismatch.")

    healthy_centroid = healthy.mean(axis=0)
    damaged_centroid = damaged.mean(axis=0)

    centroid_distance = float(
        np.linalg.norm(healthy_centroid - damaged_centroid)
    )

    healthy_radial = np.linalg.norm(
        healthy - center[None, :], axis=1
    )
    damaged_radial = np.linalg.norm(
        damaged - center[None, :], axis=1
    )

    X = np.vstack([healthy, damaged])
    y = np.concatenate([
        np.zeros(len(healthy), dtype=int),
        np.ones(len(damaged), dtype=int),
    ])

    return {
        "space": str(space_name),
        "dimension": int(healthy.shape[1]),
        "explained_variance_ratio_sum": (
            float(explained_variance_ratio_sum)
            if np.isfinite(explained_variance_ratio_sum)
            else np.nan
        ),
        "centroid_distance": centroid_distance,
        "mean_distance_to_fixed_center_healthy": float(
            healthy_radial.mean()
        ),
        "mean_distance_to_fixed_center_damaged": float(
            damaged_radial.mean()
        ),
        "median_distance_to_fixed_center_healthy": float(
            np.median(healthy_radial)
        ),
        "median_distance_to_fixed_center_damaged": float(
            np.median(damaged_radial)
        ),
        "silhouette_score": float(silhouette_score(X, y)),
        "davies_bouldin_score": float(
            davies_bouldin_score(X, y)
        ),
        "calinski_harabasz_score": float(
            calinski_harabasz_score(X, y)
        ),
    }


def configure_plot_style():
    plt.rcParams.update({
        "font.size": 15,
        "axes.titlesize": 18,
        "axes.labelsize": 17,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 13,
        "figure.titlesize": 18,
    })


def save_figure(fig, filename):
    RESULTS_FIGURES.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_FIGURES.mkdir(parents=True, exist_ok=True)

    result_path = RESULTS_FIGURES / filename
    manuscript_path = MANUSCRIPT_FIGURES / filename

    fig.savefig(result_path, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(result_path, manuscript_path)

    return result_path


def get_tf():
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

    import tensorflow as tf

    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

    return tf


def reset_tf(seed):
    tf = get_tf()
    tf.keras.backend.clear_session()
    gc.collect()
    tf.keras.utils.set_random_seed(int(seed))
    return tf


def build_svdd_encoder(k, seed):
    tf = reset_tf(seed)
    reg = tf.keras.regularizers.l2(SVDD_L2)

    inputs = tf.keras.Input(shape=(k,), name="input")

    x = tf.keras.layers.Dense(
        512,
        use_bias=False,
        kernel_regularizer=reg,
    )(inputs)
    x = tf.keras.layers.LeakyReLU(alpha=0.1)(x)

    x = tf.keras.layers.Dense(
        128,
        use_bias=False,
        kernel_regularizer=reg,
    )(x)
    x = tf.keras.layers.LeakyReLU(alpha=0.1)(x)

    outputs = tf.keras.layers.Dense(
        LATENT_DIM,
        use_bias=False,
        activation="linear",
        kernel_regularizer=reg,
        name="latent",
    )(x)

    return tf.keras.Model(
        inputs,
        outputs,
        name="deep_svdd_encoder",
    )


def load_inputs():
    feat_path = (
        PROCESSED_DIR
        / f"features_seed_{REPRESENTATIVE_SEED:03d}"
          "_top8192_standardized.h5"
    )
    split_path = (
        SPLITS_DIR
        / f"split_seed_{REPRESENTATIVE_SEED:03d}.npz"
    )

    run_dir = SOURCE_RUN / RUN_NAME
    scores_path = run_dir / "scores.npz"
    metrics_path = run_dir / "metrics.json"

    required = [
        feat_path,
        split_path,
        scores_path,
        metrics_path,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required files:\n" + "\n".join(missing)
        )

    with h5py.File(feat_path, "r") as f:
        X = np.asarray(
            f["X"][:, :PRIMARY_K],
            dtype=np.float32,
        )

    with np.load(split_path) as data:
        split = {
            "train_idx": data["train_idx"].astype(np.int64),
            "val_idx": data["val_idx"].astype(np.int64),
            "test_idx": data["test_idx"].astype(np.int64),
            "damage_idx": data["damage_idx"].astype(np.int64),
        }

    with np.load(scores_path) as data:
        saved_scores = {
            "val": data["val_scores"].astype(np.float64),
            "healthy_test": data[
                "healthy_test_scores"
            ].astype(np.float64),
            "damage": data["damage_scores"].astype(np.float64),
        }

    metrics = json.loads(
        metrics_path.read_text(encoding="utf-8")
    )

    return X, split, saved_scores, metrics


def retrain_exact_seed42(X, split):
    tf = get_tf()
    encoder = build_svdd_encoder(PRIMARY_K, REPRESENTATIVE_SEED)

    X_train = X[split["train_idx"]]
    X_val = X[split["val_idx"]]

    z0 = encoder.predict(
        X_train,
        batch_size=128,
        verbose=0,
    ).astype(np.float64)

    center_np = z0.mean(axis=0).astype(np.float32)
    center_tf = tf.constant(center_np, dtype=tf.float32)

    def svdd_loss(y_true, z):
        del y_true
        dist = tf.reduce_sum(
            tf.square(z - center_tf),
            axis=1,
        )
        return tf.reduce_mean(dist)

    encoder.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=SVDD_LR
        ),
        loss=svdd_loss,
    )

    callback = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=SVDD_PATIENCE,
        min_delta=SVDD_MIN_DELTA,
        restore_best_weights=True,
        verbose=0,
    )

    dummy_train = np.zeros(
        (len(X_train), 1),
        dtype=np.float32,
    )
    dummy_val = np.zeros(
        (len(X_val), 1),
        dtype=np.float32,
    )

    history = encoder.fit(
        X_train,
        dummy_train,
        validation_data=(X_val, dummy_val),
        epochs=SVDD_EPOCHS,
        batch_size=SVDD_BATCH,
        shuffle=True,
        callbacks=[callback],
        verbose=0,
    )

    history_df = pd.DataFrame(history.history)
    history_df.insert(
        0,
        "epoch_1based",
        np.arange(1, len(history_df) + 1),
    )

    return encoder, center_np, history_df


def embed_and_score(encoder, center, X):
    z = encoder.predict(
        X,
        batch_size=128,
        verbose=0,
    ).astype(np.float64)

    center64 = np.asarray(
        center,
        dtype=np.float64,
    ).reshape(1, -1)

    scores = np.sum(
        (z - center64) ** 2,
        axis=1,
    )

    return z, scores


def verify_reproduction(
    metrics,
    saved_scores,
    center_new,
    regenerated_scores,
):
    center_saved = np.asarray(
        metrics["model_meta"]["center"],
        dtype=np.float64,
    )

    center_ok = bool(
        np.allclose(
            center_saved,
            center_new,
            rtol=CENTER_RTOL,
            atol=CENTER_ATOL,
        )
    )

    diagnostics = {
        "center_allclose": center_ok,
        "center_max_abs_difference": float(
            np.max(
                np.abs(
                    center_saved
                    - np.asarray(
                        center_new,
                        dtype=np.float64,
                    )
                )
            )
        ),
    }

    score_ok = True

    for key in ("val", "healthy_test", "damage"):
        d = score_reproduction_diagnostics(
            saved_scores[key],
            regenerated_scores[key],
        )
        diagnostics[f"scores_{key}"] = d
        score_ok = score_ok and bool(d["allclose"])

    diagnostics["all_checks_passed"] = bool(
        center_ok and score_ok
    )

    return diagnostics


def make_pca_figures(
    z_train,
    z_healthy,
    z_damage,
    center,
):
    pca = PCA(n_components=3)
    pca.fit(z_train)

    healthy3 = pca.transform(z_healthy)
    damage3 = pca.transform(z_damage)
    center3 = pca.transform(
        np.asarray(center).reshape(1, -1)
    )[0]

    evr = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(7.4, 6.0))

    ax.scatter(
        healthy3[:, 0],
        healthy3[:, 1],
        s=36,
        alpha=0.78,
        c=HEALTHY_COLOR,
        edgecolors=EDGE_COLOR,
        linewidths=0.45,
        label="Healthy test",
    )
    ax.scatter(
        damage3[:, 0],
        damage3[:, 1],
        s=18,
        alpha=0.42,
        c=DAMAGE_COLOR,
        edgecolors="none",
        label="Damaged",
    )
    ax.scatter(
        center3[0],
        center3[1],
        s=190,
        marker="X",
        c=CENTER_COLOR,
        edgecolors="white",
        linewidths=1.2,
        label="Fixed healthy center",
        zorder=10,
    )

    ax.set_xlabel(
        f"PC1 ({100 * evr[0]:.1f}% variance)"
    )
    ax.set_ylabel(
        f"PC2 ({100 * evr[1]:.1f}% variance)"
    )
    ax.set_title(
        "Deep SVDD latent space — healthy-only PCA (seed 42)"
    )
    ax.grid(alpha=0.28, color=GRID_COLOR)
    ax.legend(frameon=False)

    out2d = save_figure(
        fig,
        "latent_pca_2d_seed042.pdf",
    )

    fig = plt.figure(figsize=(8.0, 6.7))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        healthy3[:, 0],
        healthy3[:, 1],
        healthy3[:, 2],
        s=28,
        alpha=0.75,
        c=HEALTHY_COLOR,
        edgecolors=EDGE_COLOR,
        linewidths=0.35,
        label="Healthy test",
    )
    ax.scatter(
        damage3[:, 0],
        damage3[:, 1],
        damage3[:, 2],
        s=14,
        alpha=0.30,
        c=DAMAGE_COLOR,
        edgecolors="none",
        label="Damaged",
    )
    ax.scatter(
        center3[0],
        center3[1],
        center3[2],
        s=180,
        marker="X",
        c=CENTER_COLOR,
        edgecolors="white",
        linewidths=1.2,
        label="Fixed healthy center",
    )

    ax.set_xlabel(
        f"PC1 ({100 * evr[0]:.1f}%)",
        labelpad=10,
    )
    ax.set_ylabel(
        f"PC2 ({100 * evr[1]:.1f}%)",
        labelpad=10,
    )
    ax.set_zlabel(
        f"PC3 ({100 * evr[2]:.1f}%)",
        labelpad=10,
    )
    ax.set_title(
        "Deep SVDD latent space — healthy-only PCA (seed 42)"
    )
    ax.legend(frameon=False, loc="upper right")

    out3d = save_figure(
        fig,
        "latent_pca_3d_seed042.pdf",
    )

    return (
        pca,
        healthy3,
        damage3,
        center3,
        out2d,
        out3d,
    )


def make_violin(saved_scores, threshold):
    healthy = np.asarray(
        saved_scores["healthy_test"],
        dtype=np.float64,
    )
    damage = np.asarray(
        saved_scores["damage"],
        dtype=np.float64,
    )

    eps = np.finfo(float).tiny
    log_healthy = np.log10(np.maximum(healthy, eps))
    log_damage = np.log10(np.maximum(damage, eps))
    log_threshold = float(
        np.log10(max(float(threshold), eps))
    )

    fig, ax = plt.subplots(figsize=(6.8, 5.8))

    vp = ax.violinplot(
        [log_healthy, log_damage],
        positions=[1, 2],
        widths=0.78,
        showmeans=False,
        showmedians=True,
        showextrema=True,
    )

    body_colors = [HEALTHY_COLOR, DAMAGE_COLOR]

    for body, color in zip(vp["bodies"], body_colors):
        body.set_facecolor(color)
        body.set_edgecolor(EDGE_COLOR)
        body.set_alpha(0.85)

    for key in ("cmedians", "cbars", "cmins", "cmaxes"):
        if key in vp:
            vp[key].set_color(CENTER_COLOR)
            vp[key].set_linewidth(1.4)

    ax.axhline(
        log_threshold,
        linestyle="--",
        linewidth=2.0,
        color=CENTER_COLOR,
        label=(
            "Healthy-only conformal threshold "
            r"($\alpha=0.05$)"
        ),
    )

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Healthy test", "Damaged"])
    ax.set_ylabel(
        r"$\log_{10}$ Deep SVDD anomaly score"
    )
    ax.set_title(
        "Deep SVDD anomaly-score distribution (seed 42)"
    )
    ax.grid(
        axis="y",
        alpha=0.28,
        color=GRID_COLOR,
    )
    ax.legend(frameon=False, loc="best")

    return save_figure(
        fig,
        "deep_svdd_score_violin_seed042.pdf",
    )


def write_geometry(
    z_healthy,
    z_damage,
    center,
    pca,
    healthy3,
    damage3,
    center3,
):
    rows = []

    rows.append(
        compute_geometry_metrics(
            z_healthy,
            z_damage,
            center,
            "Latent 64D",
        )
    )

    rows.append(
        compute_geometry_metrics(
            healthy3[:, :2],
            damage3[:, :2],
            center3[:2],
            "PCA 2D",
            explained_variance_ratio_sum=float(
                pca.explained_variance_ratio_[:2].sum()
            ),
        )
    )

    rows.append(
        compute_geometry_metrics(
            healthy3,
            damage3,
            center3,
            "PCA 3D",
            explained_variance_ratio_sum=float(
                pca.explained_variance_ratio_[:3].sum()
            ),
        )
    )

    df = pd.DataFrame(rows)

    RESULTS_TABLES.mkdir(
        parents=True,
        exist_ok=True,
    )
    out = RESULTS_TABLES / "latent_geometry_seed042.csv"
    df.to_csv(out, index=False)

    return df, out


def main():
    started = time.perf_counter()

    configure_plot_style()

    RUN_OUT.mkdir(parents=True, exist_ok=True)
    RESULTS_FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    FINAL_MODELS.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_FIGURES.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print("LATENT ANALYSIS V1 — DEEP SVDD STANDARD")
    print("=" * 96)
    print("Predefined representative seed: 42")
    print("Primary K: 4096")
    print("Primary alpha: 0.05")
    print()
    print(
        "Important: the overnight batch stored scores and center, "
        "but not network weights."
    )
    print(
        "This script retrains ONLY the predefined seed-42 standard "
        "Deep SVDD run, then verifies it against the stored scores "
        "before creating latent-space figures."
    )
    print("=" * 96)

    X, split, saved_scores, metrics = load_inputs()

    encoder, center, history_df = retrain_exact_seed42(
        X,
        split,
    )

    z_train, train_scores = embed_and_score(
        encoder,
        center,
        X[split["train_idx"]],
    )
    z_val, val_scores = embed_and_score(
        encoder,
        center,
        X[split["val_idx"]],
    )
    z_healthy, healthy_scores = embed_and_score(
        encoder,
        center,
        X[split["test_idx"]],
    )
    z_damage, damage_scores = embed_and_score(
        encoder,
        center,
        X[split["damage_idx"]],
    )

    regenerated_scores = {
        "val": val_scores,
        "healthy_test": healthy_scores,
        "damage": damage_scores,
    }

    diagnostics = verify_reproduction(
        metrics,
        saved_scores,
        center,
        regenerated_scores,
    )

    print()
    print("REPRODUCTION CHECK")
    print(json.dumps(diagnostics, indent=2))

    if not diagnostics["all_checks_passed"]:
        diagnostic_path = (
            RUN_OUT / "reproduction_diagnostics_FAILED.json"
        )
        diagnostic_path.write_text(
            json.dumps(
                diagnostics,
                indent=2,
            ),
            encoding="utf-8",
        )
        raise RuntimeError(
            "The retrained seed-42 model does not reproduce the "
            "stored overnight scores within the predefined tolerance. "
            "No latent-space manuscript figures were generated. "
            f"See: {diagnostic_path}"
        )

    # Save the now-verified model artifacts so future visualization
    # changes do not require another retraining.
    weights_path = (
        FINAL_MODELS
        / "deep_svdd_standard_seed042.weights.h5"
    )
    encoder.save_weights(weights_path)

    center_path = (
        RUN_OUT
        / "deep_svdd_center_seed042.npy"
    )
    np.save(center_path, center)

    embeddings_path = (
        RUN_OUT
        / "latent_embeddings_seed042.npz"
    )
    np.savez_compressed(
        embeddings_path,
        train_idx=split["train_idx"],
        train_z=z_train.astype(np.float32),
        val_idx=split["val_idx"],
        val_z=z_val.astype(np.float32),
        healthy_test_idx=split["test_idx"],
        healthy_test_z=z_healthy.astype(np.float32),
        damage_idx=split["damage_idx"],
        damage_z=z_damage.astype(np.float32),
        fixed_center=center.astype(np.float32),
        train_scores=train_scores.astype(np.float64),
        val_scores=val_scores.astype(np.float64),
        healthy_test_scores=healthy_scores.astype(np.float64),
        damage_scores=damage_scores.astype(np.float64),
    )

    history_df.to_csv(
        RUN_OUT / "retrained_history_seed042.csv",
        index=False,
    )

    (
        pca,
        healthy3,
        damage3,
        center3,
        pca2_path,
        pca3_path,
    ) = make_pca_figures(
        z_train,
        z_healthy,
        z_damage,
        center,
    )

    threshold = float(
        metrics["primary"]["threshold"]
    )

    violin_path = make_violin(
        saved_scores,
        threshold,
    )

    geometry_df, geometry_path = write_geometry(
        z_healthy,
        z_damage,
        center,
        pca,
        healthy3,
        damage3,
        center3,
    )

    manifest = {
        "analysis": "latent_analysis_v1",
        "model": "DeepSVDD",
        "variant": "standard",
        "representative_seed": REPRESENTATIVE_SEED,
        "representative_seed_selection": (
            "predefined seed 42; not selected from test performance"
        ),
        "primary_k": PRIMARY_K,
        "primary_alpha": PRIMARY_ALPHA,
        "pca_fit_data": (
            "healthy training latent embeddings only"
        ),
        "damage_used_for_pca_fit": False,
        "damage_used_for_model_training": False,
        "damage_used_for_threshold_calibration": False,
        "retrained_for_latent_recovery": True,
        "reason_for_retraining": (
            "overnight batch stored scores, center, and history but "
            "did not persist neural-network weights or latent embeddings"
        ),
        "reproduction_diagnostics": diagnostics,
        "outputs": {
            "pca_2d": str(pca2_path),
            "pca_3d": str(pca3_path),
            "score_violin": str(violin_path),
            "geometry_csv": str(geometry_path),
            "latent_embeddings": str(embeddings_path),
            "center": str(center_path),
            "weights": str(weights_path),
        },
        "elapsed_seconds": float(
            time.perf_counter() - started
        ),
    }

    (RUN_OUT / "MASTER_MANIFEST.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 96)
    print("LATENT ANALYSIS FINISHED")
    print("=" * 96)
    print("Geometry:")
    print(geometry_df.to_string(index=False))
    print()
    print("Generated manuscript figures:")
    print(" -", pca2_path)
    print(" -", pca3_path)
    print(" -", violin_path)
    print()
    print("Geometry table:")
    print(" -", geometry_path)
    print()
    print("Verified model artifacts:")
    print(" -", weights_path)
    print(" -", center_path)
    print(" -", embeddings_path)
    print()
    print("Manifest:")
    print(" -", RUN_OUT / "MASTER_MANIFEST.json")


if __name__ == "__main__":
    main()
