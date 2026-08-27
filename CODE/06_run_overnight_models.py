
from __future__ import annotations

import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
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


# =============================================================================
# PROJECT
# =============================================================================

PROJECT_ROOT = Path(
    r"C:\Users\Usuario\Documents\3. Unsupervised Structural Damage Detection"
)

PROCESSED_DIR = PROJECT_ROOT / "01_data" / "04_processed"
SPLITS_DIR = PROJECT_ROOT / "01_data" / "02_splits"

RUN_ROOT = PROJECT_ROOT / "04_runs" / "overnight_batch_v1"
RESULTS_DIR = PROJECT_ROOT / "05_results" / "tables"

SEEDS = (11, 22, 33, 42, 55, 66, 77, 88, 99, 111)
IF_K_VALUES = (1024, 2048, 4096, 8192)
DEEP_K = 4096

N_SAMPLES = 5740
MAX_K = 8192

# Healthy-only threshold policy.
PRIMARY_ALPHA = 0.05
SENSITIVITY_ALPHAS = (0.01, 0.05, 0.10)

# Isolation Forest.
IF_N_ESTIMATORS = 800

# Autoencoder.
AE_EPOCHS = 500
AE_BATCH = 32
AE_PATIENCE = 40
AE_MIN_DELTA = 1e-6
AE_LR = 1e-3

# Deep SVDD.
SVDD_EPOCHS = 500
SVDD_BATCH = 32
SVDD_PATIENCE = 50
SVDD_MIN_DELTA = 1e-7
SVDD_LR = 1e-3
SVDD_L2 = 1e-6
SVDD_GAMMA = 0.05

# Resume: completed jobs are skipped automatically.
OVERWRITE_COMPLETED = False


# =============================================================================
# GENERIC EVALUATION
# =============================================================================

def conformal_threshold(
    calibration_scores: np.ndarray,
    alpha: float = PRIMARY_ALPHA,
) -> dict:
    scores = np.asarray(calibration_scores, dtype=np.float64).reshape(-1)

    if scores.size == 0:
        raise ValueError("calibration_scores vacío.")
    if not np.isfinite(scores).all():
        raise ValueError("calibration_scores contiene NaN/Inf.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha debe estar entre 0 y 1.")

    n = scores.size
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)

    threshold = float(np.sort(scores)[k - 1])

    return {
        "alpha": float(alpha),
        "n_calibration": int(n),
        "order_statistic_1based": int(k),
        "threshold": threshold,
        "decision_rule": "anomaly if score > threshold",
    }


def evaluate_scores(
    healthy_test_scores: np.ndarray,
    damage_scores: np.ndarray,
    threshold: float,
) -> dict:
    healthy = np.asarray(healthy_test_scores, dtype=np.float64).reshape(-1)
    damage = np.asarray(damage_scores, dtype=np.float64).reshape(-1)

    y_true = np.concatenate([
        np.zeros(len(healthy), dtype=np.int64),
        np.ones(len(damage), dtype=np.int64),
    ])
    scores = np.concatenate([healthy, damage])
    y_pred = (scores > float(threshold)).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp)
    fpr = fp / (tn + fp)

    return {
        "threshold": float(threshold),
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
        "specificity": float(specificity),
        "false_positive_rate": float(fpr),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(
            average_precision_score(y_true, scores)
        ),
    }


def evaluate_alpha_grid(
    val_scores: np.ndarray,
    healthy_test_scores: np.ndarray,
    damage_scores: np.ndarray,
) -> list[dict]:
    rows = []

    for alpha in SENSITIVITY_ALPHAS:
        cal = conformal_threshold(val_scores, alpha)
        metrics = evaluate_scores(
            healthy_test_scores,
            damage_scores,
            cal["threshold"],
        )
        rows.append({**cal, **metrics})

    return rows


# =============================================================================
# EXPERIMENT GRID
# =============================================================================

def build_jobs() -> list[dict]:
    jobs = []

    for seed in SEEDS:
        for k in IF_K_VALUES:
            jobs.append({
                "model": "IsolationForest",
                "seed": seed,
                "k": k,
                "lambda_disp": None,
            })

        jobs.append({
            "model": "Autoencoder",
            "seed": seed,
            "k": DEEP_K,
            "lambda_disp": None,
        })

        jobs.append({
            "model": "DeepSVDD",
            "seed": seed,
            "k": DEEP_K,
            "lambda_disp": 0.0,
        })

        jobs.append({
            "model": "DeepSVDD",
            "seed": seed,
            "k": DEEP_K,
            "lambda_disp": 0.1,
        })

    return jobs


def job_name(job: dict) -> str:
    if job["model"] == "IsolationForest":
        return f"IF_seed{job['seed']:03d}_K{job['k']:04d}"
    if job["model"] == "Autoencoder":
        return f"AE_seed{job['seed']:03d}_K{job['k']:04d}"

    lam = job["lambda_disp"]
    label = "standard" if lam == 0.0 else "dispersion"
    return f"SVDD_{label}_seed{job['seed']:03d}_K{job['k']:04d}"


# =============================================================================
# INPUT
# =============================================================================

def load_split(seed: int) -> dict[str, np.ndarray]:
    path = SPLITS_DIR / f"split_seed_{seed:03d}.npz"

    if not path.exists():
        raise FileNotFoundError(f"No existe split: {path}")

    with np.load(path) as data:
        return {
            "train_idx": data["train_idx"].astype(np.int64),
            "val_idx": data["val_idx"].astype(np.int64),
            "test_idx": data["test_idx"].astype(np.int64),
            "damage_idx": data["damage_idx"].astype(np.int64),
        }


def load_processed(seed: int) -> np.ndarray:
    path = (
        PROCESSED_DIR
        / f"features_seed_{seed:03d}_top8192_standardized.h5"
    )

    if not path.exists():
        raise FileNotFoundError(f"No existe: {path}")

    with h5py.File(path, "r") as f:
        ds = f["X"]
        if ds.shape != (N_SAMPLES, MAX_K):
            raise ValueError(
                f"Shape inesperado {ds.shape} en seed={seed}."
            )
        X = np.asarray(ds[:, :], dtype=np.float32)

    if not np.isfinite(X).all():
        raise FloatingPointError(
            f"NaN/Inf en features seed={seed}."
        )

    return X


def preflight() -> None:
    missing = []

    for seed in SEEDS:
        split = SPLITS_DIR / f"split_seed_{seed:03d}.npz"
        feat = (
            PROCESSED_DIR
            / f"features_seed_{seed:03d}_top8192_standardized.h5"
        )
        if not split.exists():
            missing.append(str(split))
        if not feat.exists():
            missing.append(str(feat))

    if missing:
        raise FileNotFoundError(
            "Faltan archivos requeridos:\n" + "\n".join(missing)
        )

    # Fail early before leaving the PC unattended.
    try:
        import tensorflow as tf  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow no está disponible. Instálelo antes de ejecutar "
            "el lote nocturno."
        ) from exc


# =============================================================================
# TENSORFLOW
# =============================================================================

_TF = None


def get_tf():
    global _TF

    if _TF is None:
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

        _TF = tf

    return _TF


def reset_tf(seed: int):
    tf = get_tf()
    tf.keras.backend.clear_session()
    gc.collect()
    tf.keras.utils.set_random_seed(int(seed))
    return tf


# =============================================================================
# MODELS
# =============================================================================

def run_isolation_forest(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    X_damage: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    model = IsolationForest(
        n_estimators=IF_N_ESTIMATORS,
        max_samples="auto",
        contamination="auto",
        max_features=1.0,
        bootstrap=False,
        random_state=int(seed),
        n_jobs=-1,
    )

    t0 = time.perf_counter()
    model.fit(X_train)
    fit_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    val_scores = -model.score_samples(X_val)
    test_scores = -model.score_samples(X_test)
    damage_scores = -model.score_samples(X_damage)
    score_seconds = time.perf_counter() - t1

    return (
        val_scores,
        test_scores,
        damage_scores,
        {
            "fit_seconds": fit_seconds,
            "score_seconds": score_seconds,
            "parameters": {
                "n_estimators": IF_N_ESTIMATORS,
                "max_samples": "auto",
                "contamination": "auto",
                "max_features": 1.0,
                "bootstrap": False,
                "random_state": int(seed),
            },
            "score_definition": "-score_samples(X)",
        },
    )


def build_autoencoder(k: int, seed: int):
    tf = reset_tf(seed)

    inputs = tf.keras.Input(shape=(k,), name="input")
    x = tf.keras.layers.Dense(512, activation="relu")(inputs)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    z = tf.keras.layers.Dense(32, activation="relu", name="latent")(x)
    x = tf.keras.layers.Dense(128, activation="relu")(z)
    x = tf.keras.layers.Dense(512, activation="relu")(x)
    outputs = tf.keras.layers.Dense(k, activation="linear")(x)

    model = tf.keras.Model(inputs, outputs, name="autoencoder")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=AE_LR),
        loss="mse",
    )
    return model


def run_autoencoder(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    X_damage: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, pd.DataFrame]:
    tf = get_tf()
    model = build_autoencoder(X_train.shape[1], seed)

    callback = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=AE_PATIENCE,
        min_delta=AE_MIN_DELTA,
        restore_best_weights=True,
        verbose=0,
    )

    t0 = time.perf_counter()
    history = model.fit(
        X_train,
        X_train,
        validation_data=(X_val, X_val),
        epochs=AE_EPOCHS,
        batch_size=AE_BATCH,
        shuffle=True,
        callbacks=[callback],
        verbose=0,
    )
    fit_seconds = time.perf_counter() - t0

    def score(X):
        recon = model.predict(X, batch_size=128, verbose=0)
        return np.mean(
            (X.astype(np.float64) - recon.astype(np.float64)) ** 2,
            axis=1,
        )

    t1 = time.perf_counter()
    val_scores = score(X_val)
    test_scores = score(X_test)
    damage_scores = score(X_damage)
    score_seconds = time.perf_counter() - t1

    history_df = pd.DataFrame(history.history)
    history_df.insert(0, "epoch_1based", np.arange(1, len(history_df) + 1))

    meta = {
        "fit_seconds": fit_seconds,
        "score_seconds": score_seconds,
        "epochs_trained": int(len(history_df)),
        "parameters": {
            "architecture": "K-512-128-32-128-512-K",
            "learning_rate": AE_LR,
            "batch_size": AE_BATCH,
            "max_epochs": AE_EPOCHS,
            "patience": AE_PATIENCE,
            "min_delta": AE_MIN_DELTA,
        },
        "score_definition": "mean squared reconstruction error",
    }

    return val_scores, test_scores, damage_scores, meta, history_df


def build_svdd_encoder(k: int, seed: int):
    tf = reset_tf(seed)

    reg = tf.keras.regularizers.l2(SVDD_L2)

    inputs = tf.keras.Input(shape=(k,), name="input")
    x = tf.keras.layers.Dense(
        512,
        use_bias=False,
        kernel_regularizer=reg,
    )(inputs)
    x = tf.keras.layers.LeakyReLU(
        alpha=0.1
    )(x)
    x = tf.keras.layers.Dense(
        128,
        use_bias=False,
        kernel_regularizer=reg,
    )(x)
    x = tf.keras.layers.LeakyReLU(
        alpha=0.1
    )(x)
    outputs = tf.keras.layers.Dense(
        64,
        use_bias=False,
        activation="linear",
        kernel_regularizer=reg,
        name="latent",
    )(x)

    return tf.keras.Model(inputs, outputs, name="deep_svdd_encoder")


def run_deep_svdd(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    X_damage: np.ndarray,
    seed: int,
    lambda_disp: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, pd.DataFrame]:
    tf = get_tf()
    encoder = build_svdd_encoder(X_train.shape[1], seed)

    # Canonical fixed-center policy:
    # center is computed once from initial healthy-train embeddings,
    # then held fixed for BOTH optimization and anomaly scoring.
    z0 = encoder.predict(
        X_train,
        batch_size=128,
        verbose=0,
    ).astype(np.float64)

    center_np = np.mean(z0, axis=0).astype(np.float32)
    center = tf.constant(center_np, dtype=tf.float32)

    gamma = float(SVDD_GAMMA)
    lambda_disp = float(lambda_disp)

    def svdd_loss(y_true, z):
        del y_true
        dist = tf.reduce_sum(
            tf.square(z - center),
            axis=1,
        )
        base = tf.reduce_mean(dist)

        if lambda_disp > 0.0:
            std_z = tf.math.reduce_std(z, axis=0)
            dispersion = tf.reduce_mean(
                tf.nn.relu(gamma - std_z)
            )
            return base + lambda_disp * dispersion

        return base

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

    dummy_train = np.zeros((len(X_train), 1), dtype=np.float32)
    dummy_val = np.zeros((len(X_val), 1), dtype=np.float32)

    t0 = time.perf_counter()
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
    fit_seconds = time.perf_counter() - t0

    def score(X):
        z = encoder.predict(
            X,
            batch_size=128,
            verbose=0,
        ).astype(np.float64)
        return np.sum(
            (z - center_np.astype(np.float64)) ** 2,
            axis=1,
        )

    t1 = time.perf_counter()
    val_scores = score(X_val)
    test_scores = score(X_test)
    damage_scores = score(X_damage)
    score_seconds = time.perf_counter() - t1

    history_df = pd.DataFrame(history.history)
    history_df.insert(0, "epoch_1based", np.arange(1, len(history_df) + 1))

    meta = {
        "fit_seconds": fit_seconds,
        "score_seconds": score_seconds,
        "epochs_trained": int(len(history_df)),
        "parameters": {
            "architecture": "K-512-128-64",
            "use_bias": False,
            "leaky_relu_negative_slope": 0.1,
            "l2": SVDD_L2,
            "learning_rate": SVDD_LR,
            "batch_size": SVDD_BATCH,
            "max_epochs": SVDD_EPOCHS,
            "patience": SVDD_PATIENCE,
            "min_delta": SVDD_MIN_DELTA,
            "lambda_disp": lambda_disp,
            "gamma": SVDD_GAMMA,
            "center_policy": (
                "initial healthy-train latent mean, fixed during "
                "training and fixed for scoring"
            ),
        },
        "score_definition": (
            "squared Euclidean distance to fixed initial center"
        ),
        "center": center_np.tolist(),
    }

    return val_scores, test_scores, damage_scores, meta, history_df


# =============================================================================
# JOB EXECUTION / RESUME
# =============================================================================

def run_job(job: dict, X_all: np.ndarray, split: dict) -> dict:
    name = job_name(job)
    run_dir = RUN_ROOT / name
    run_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = run_dir / "metrics.json"

    if metrics_path.exists() and not OVERWRITE_COMPLETED:
        existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        print(f"[SKIP] {name} already completed.")
        return existing

    k = int(job["k"])
    Xk = X_all[:, :k]

    X_train = Xk[split["train_idx"]]
    X_val = Xk[split["val_idx"]]
    X_test = Xk[split["test_idx"]]
    X_damage = Xk[split["damage_idx"]]

    print(f"[RUN ] {name}")

    history_df = None

    if job["model"] == "IsolationForest":
        val_scores, test_scores, damage_scores, meta = (
            run_isolation_forest(
                X_train, X_val, X_test, X_damage, job["seed"]
            )
        )

    elif job["model"] == "Autoencoder":
        (
            val_scores,
            test_scores,
            damage_scores,
            meta,
            history_df,
        ) = run_autoencoder(
            X_train, X_val, X_test, X_damage, job["seed"]
        )

    elif job["model"] == "DeepSVDD":
        (
            val_scores,
            test_scores,
            damage_scores,
            meta,
            history_df,
        ) = run_deep_svdd(
            X_train,
            X_val,
            X_test,
            X_damage,
            job["seed"],
            job["lambda_disp"],
        )

    else:
        raise ValueError(f"Modelo desconocido: {job['model']}")

    rows = evaluate_alpha_grid(
        val_scores,
        test_scores,
        damage_scores,
    )

    primary = next(
        r for r in rows
        if np.isclose(r["alpha"], PRIMARY_ALPHA)
    )

    np.savez_compressed(
        run_dir / "scores.npz",
        val_idx=split["val_idx"],
        val_scores=np.asarray(val_scores, dtype=np.float64),
        healthy_test_idx=split["test_idx"],
        healthy_test_scores=np.asarray(test_scores, dtype=np.float64),
        damage_idx=split["damage_idx"],
        damage_scores=np.asarray(damage_scores, dtype=np.float64),
    )

    if history_df is not None:
        history_df.to_csv(
            run_dir / "training_history.csv",
            index=False,
        )

    record = {
        "job": job,
        "job_name": name,
        "threshold_policy": {
            "type": "healthy-only split-conformal upper threshold",
            "primary_alpha": PRIMARY_ALPHA,
            "sensitivity_alphas": list(SENSITIVITY_ALPHAS),
            "damage_used_for_threshold_calibration": False,
        },
        "model_meta": meta,
        "primary": primary,
        "sensitivity": rows,
        "scores_file": str(run_dir / "scores.npz"),
        "history_file": (
            str(run_dir / "training_history.csv")
            if history_df is not None else None
        ),
        "completed_at_unix": time.time(),
    }

    tmp = metrics_path.with_suffix(".partial.json")
    tmp.write_text(
        json.dumps(record, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(tmp, metrics_path)

    print(
        f"      AUC={primary['roc_auc']:.4f} | "
        f"AP={primary['average_precision']:.4f} | "
        f"FPR={primary['false_positive_rate']:.4f} | "
        f"Recall={primary['recall']:.4f} | "
        f"F1={primary['f1']:.4f} | "
        f"fit={meta['fit_seconds']:.1f}s"
    )

    return record


def collect_completed_results(jobs: list[dict]) -> pd.DataFrame:
    rows = []

    for job in jobs:
        path = RUN_ROOT / job_name(job) / "metrics.json"
        if not path.exists():
            continue

        rec = json.loads(path.read_text(encoding="utf-8"))
        p = rec["primary"]

        rows.append({
            "model": job["model"],
            "variant": (
                "standard"
                if job["model"] != "DeepSVDD"
                else (
                    "standard"
                    if job["lambda_disp"] == 0.0
                    else "dispersion"
                )
            ),
            "seed": job["seed"],
            "k": job["k"],
            "lambda_disp": job["lambda_disp"],
            "alpha": p["alpha"],
            "threshold": p["threshold"],
            "tn": p["tn"],
            "fp": p["fp"],
            "fn": p["fn"],
            "tp": p["tp"],
            "accuracy": p["accuracy"],
            "precision": p["precision"],
            "recall": p["recall"],
            "specificity": p["specificity"],
            "false_positive_rate": p["false_positive_rate"],
            "f1": p["f1"],
            "balanced_accuracy": p["balanced_accuracy"],
            "roc_auc": p["roc_auc"],
            "average_precision": p["average_precision"],
            "fit_seconds": rec["model_meta"]["fit_seconds"],
            "score_seconds": rec["model_meta"]["score_seconds"],
        })

    return pd.DataFrame(rows)


def write_summaries(jobs: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = collect_completed_results(jobs)

    all_csv = RESULTS_DIR / "overnight_batch_primary_results.csv"
    df.to_csv(all_csv, index=False)

    if len(df) == 0:
        return

    group_cols = ["model", "variant", "k"]

    summary = (
        df.groupby(group_cols, dropna=False)
        .agg(
            n_runs=("seed", "count"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            average_precision_mean=("average_precision", "mean"),
            average_precision_std=("average_precision", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            specificity_mean=("specificity", "mean"),
            specificity_std=("specificity", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_std=("balanced_accuracy", "std"),
            test_fpr_mean=("false_positive_rate", "mean"),
            test_fpr_std=("false_positive_rate", "std"),
            fit_seconds_mean=("fit_seconds", "mean"),
        )
        .reset_index()
    )

    summary.to_csv(
        RESULTS_DIR / "overnight_batch_summary.csv",
        index=False,
    )


def write_manifest(jobs: list[dict], started: float) -> None:
    completed = []
    pending = []

    for job in jobs:
        path = RUN_ROOT / job_name(job) / "metrics.json"
        if path.exists():
            completed.append(job_name(job))
        else:
            pending.append(job_name(job))

    manifest = {
        "batch": "overnight_batch_v1",
        "project_root": str(PROJECT_ROOT),
        "purpose": (
            "overnight baseline + primary Deep SVDD ablation"
        ),
        "jobs_total": len(jobs),
        "jobs_completed": len(completed),
        "jobs_pending": len(pending),
        "completed": completed,
        "pending": pending,
        "seeds": list(SEEDS),
        "if_k_values": list(IF_K_VALUES),
        "deep_k": DEEP_K,
        "threshold_primary_alpha": PRIMARY_ALPHA,
        "threshold_sensitivity_alphas": list(SENSITIVITY_ALPHAS),
        "deep_svdd_center_policy": (
            "initial healthy-train latent mean fixed for training and scoring"
        ),
        "elapsed_seconds_current_invocation": (
            time.perf_counter() - started
        ),
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    (RUN_ROOT / "MASTER_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# =============================================================================
# MAIN
# =============================================================================

def main():
    started = time.perf_counter()

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 104)
    print("OVERNIGHT BATCH V1")
    print("=" * 104)
    print("40 Isolation Forest fits: 10 seeds x 4 K")
    print("10 Autoencoder fits: K=4096")
    print("10 Deep SVDD standard fits: K=4096")
    print("10 Deep SVDD + dispersion fits: K=4096")
    print("TOTAL: 70 jobs")
    print()
    print(
        "Threshold: healthy validation only; "
        "primary alpha=0.05."
    )
    print("Resume is automatic: completed metrics.json files are skipped.")
    print("=" * 104)

    preflight()
    tf = get_tf()

    print("TensorFlow:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print()

    jobs = build_jobs()

    current_seed = None
    X_all = None
    split = None

    try:
        for i, job in enumerate(jobs, start=1):
            seed = int(job["seed"])

            if seed != current_seed:
                if X_all is not None:
                    del X_all
                    gc.collect()

                print()
                print("#" * 104)
                print(f"LOADING SEED {seed}  |  JOB {i}/{len(jobs)}")
                print("#" * 104)

                X_all = load_processed(seed)
                split = load_split(seed)
                current_seed = seed

            print(f"[{i:02d}/{len(jobs):02d}] ", end="")
            run_job(job, X_all, split)

            # Update recoverable summaries after every completed job.
            write_summaries(jobs)
            write_manifest(jobs, started)

    finally:
        write_summaries(jobs)
        write_manifest(jobs, started)

    print()
    print("=" * 104)
    print("OVERNIGHT BATCH FINISHED")
    print("=" * 104)
    print("Manifest:", RUN_ROOT / "MASTER_MANIFEST.json")
    print(
        "Summary:",
        RESULTS_DIR / "overnight_batch_summary.csv",
    )
    print(
        "Primary results:",
        RESULTS_DIR / "overnight_batch_primary_results.csv",
    )


if __name__ == "__main__":
    main()
