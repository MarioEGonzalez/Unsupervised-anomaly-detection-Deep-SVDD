
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(
    r"C:\Users\Usuario\Documents\3. Unsupervised Structural Damage Detection"
)

STFT_H5 = PROJECT_ROOT / "01_data" / "03_stft" / "stft_logpower_5740x52632.h5"
STFT_DATASET = "X_stft"

SPLITS_DIR = PROJECT_ROOT / "01_data" / "02_splits"
OUTPUT_DIR = PROJECT_ROOT / "01_data" / "04_processed"

SEEDS = (11, 22, 33, 42, 55, 66, 77, 88, 99, 111)
K_VALUES = (1024, 2048, 4096, 8192)
MAX_K = max(K_VALUES)

N_SAMPLES = 5740
N_FEATURES = 52632
N_HEALTHY = 2460
N_TRAIN = 1722

READ_ROW_BLOCK = 64
OUTPUT_ROW_BLOCK = 64

OUTPUT_DTYPE = np.float32
H5_COMPRESSION = "lzf"
OVERWRITE = False


def merge_batch_moments(
    count: int,
    mean: np.ndarray,
    m2: np.ndarray,
    batch: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray]:
    batch = np.asarray(batch, dtype=np.float64)

    if batch.ndim != 2:
        raise ValueError("batch debe ser una matriz 2D.")

    n_b = batch.shape[0]
    if n_b == 0:
        return count, mean, m2

    batch_mean = np.mean(batch, axis=0)
    centered = batch - batch_mean
    batch_m2 = np.sum(centered * centered, axis=0)

    if count == 0:
        return (
            n_b,
            batch_mean.astype(np.float64, copy=True),
            batch_m2.astype(np.float64, copy=True),
        )

    delta = batch_mean - mean
    new_count = count + n_b

    new_mean = mean + delta * (n_b / new_count)
    new_m2 = (
        m2
        + batch_m2
        + delta * delta * (count * n_b / new_count)
    )

    return new_count, new_mean, new_m2


def finalize_moments(
    count: int,
    mean: np.ndarray,
    m2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if count <= 0:
        raise ValueError("count debe ser positivo.")

    var = m2 / count
    var = np.maximum(var, 0.0)

    scale = np.sqrt(var)
    scale = np.where(scale == 0.0, 1.0, scale)

    return var, scale


def rank_features_by_variance(variance: np.ndarray) -> np.ndarray:
    variance = np.asarray(variance, dtype=np.float64)
    feature_idx = np.arange(variance.size, dtype=np.int64)

    # Primary key: descending variance.
    # Tie-break: ascending original feature index.
    ranking = np.lexsort((feature_idx, -variance))
    return ranking.astype(np.int64, copy=False)


def build_topk_indices(
    ranking: np.ndarray,
    ks: tuple[int, ...] = K_VALUES,
) -> dict[int, np.ndarray]:
    ranking = np.asarray(ranking, dtype=np.int64)

    result = {}
    for k in ks:
        if k <= 0 or k > ranking.size:
            raise ValueError(f"K inválido: {k}")
        result[int(k)] = ranking[:k].copy()

    return result


def select_rank_and_standardize(
    X_original_order: np.ndarray,
    ranked_idx: np.ndarray,
    mean_ranked: np.ndarray,
    scale_ranked: np.ndarray,
) -> np.ndarray:
    X_original_order = np.asarray(X_original_order)
    ranked_idx = np.asarray(ranked_idx, dtype=np.int64)

    if X_original_order.ndim != 2:
        raise ValueError("X_original_order debe ser 2D.")

    if ranked_idx.ndim != 1:
        raise ValueError("ranked_idx debe ser 1D.")

    sort_order = np.argsort(ranked_idx)
    sorted_cols = ranked_idx[sort_order]

    X_sorted = X_original_order[:, sorted_cols]

    inverse = np.argsort(sort_order)
    X_ranked = X_sorted[:, inverse]

    return (X_ranked - mean_ranked) / scale_ranked


def _load_split(seed: int) -> dict[str, np.ndarray]:
    split_path = SPLITS_DIR / f"split_seed_{seed:03d}.npz"

    if not split_path.exists():
        raise FileNotFoundError(f"No existe split: {split_path}")

    with np.load(split_path) as data:
        train_idx = data["train_idx"].astype(np.int64)
        val_idx = data["val_idx"].astype(np.int64)
        test_idx = data["test_idx"].astype(np.int64)
        damage_idx = data["damage_idx"].astype(np.int64)

    if len(train_idx) != N_TRAIN:
        raise ValueError(
            f"seed {seed}: train tiene {len(train_idx)} muestras; "
            f"esperado {N_TRAIN}."
        )

    if np.any(train_idx >= N_HEALTHY):
        raise ValueError(
            f"seed {seed}: train contiene índices no saludables."
        )

    if len(set(train_idx.tolist())) != len(train_idx):
        raise ValueError(
            f"seed {seed}: train contiene índices duplicados."
        )

    return {
        "train_idx": np.sort(train_idx),
        "val_idx": np.sort(val_idx),
        "test_idx": np.sort(test_idx),
        "damage_idx": np.sort(damage_idx),
    }


def _fit_train_moments(
    ds: h5py.Dataset,
    train_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_mask = np.zeros(N_HEALTHY, dtype=bool)
    train_mask[train_idx] = True

    count = 0
    mean = np.zeros(N_FEATURES, dtype=np.float64)
    m2 = np.zeros(N_FEATURES, dtype=np.float64)

    t0 = time.perf_counter()

    for row_lo in range(0, N_HEALTHY, READ_ROW_BLOCK):
        row_hi = min(row_lo + READ_ROW_BLOCK, N_HEALTHY)

        local_mask = train_mask[row_lo:row_hi]

        if not np.any(local_mask):
            continue

        block = np.asarray(
            ds[row_lo:row_hi, :],
            dtype=np.float64,
        )
        train_block = block[local_mask, :]

        count, mean, m2 = merge_batch_moments(
            count,
            mean,
            m2,
            train_block,
        )

        pct = 100.0 * row_hi / N_HEALTHY
        elapsed = time.perf_counter() - t0

        print(
            f"\r  fitting train stats: "
            f"{row_hi:4d}/{N_HEALTHY} "
            f"({pct:6.2f}%) "
            f"{elapsed:7.1f} s",
            end="",
            flush=True,
        )

    print()

    if count != len(train_idx):
        raise AssertionError(
            f"Se acumularon {count} filas train; "
            f"esperado {len(train_idx)}."
        )

    var, scale = finalize_moments(
        count,
        mean,
        m2,
    )

    return mean, var, scale


def _write_processed_h5(
    ds: h5py.Dataset,
    output_path: Path,
    ranked_idx: np.ndarray,
    mean_ranked: np.ndarray,
    scale_ranked: np.ndarray,
    seed: int,
) -> None:
    partial_path = output_path.with_suffix(".partial.h5")

    if partial_path.exists():
        partial_path.unlink()

    if output_path.exists() and not OVERWRITE:
        raise FileExistsError(
            f"Ya existe {output_path}. "
            "No se sobrescribe automáticamente."
        )

    ranked_idx = np.asarray(ranked_idx, dtype=np.int64)

    sort_order = np.argsort(ranked_idx)
    sorted_cols = ranked_idx[sort_order]
    inverse = np.argsort(sort_order)

    t0 = time.perf_counter()

    try:
        with h5py.File(partial_path, "w") as dst:
            out = dst.create_dataset(
                "X",
                shape=(N_SAMPLES, MAX_K),
                dtype=OUTPUT_DTYPE,
                chunks=(32, min(1024, MAX_K)),
                compression=H5_COMPRESSION,
                shuffle=True,
            )

            out.attrs["seed"] = int(seed)
            out.attrs["max_k"] = int(MAX_K)
            out.attrs["feature_order"] = (
                "descending healthy-train variance ranking"
            )
            out.attrs["scaler_fit"] = (
                "healthy_train_only; population variance ddof=0"
            )

            for row_lo in range(0, N_SAMPLES, OUTPUT_ROW_BLOCK):
                row_hi = min(row_lo + OUTPUT_ROW_BLOCK, N_SAMPLES)

                block_sorted = np.asarray(
                    ds[row_lo:row_hi, sorted_cols],
                    dtype=np.float64,
                )

                block_ranked = block_sorted[:, inverse]

                standardized = (
                    block_ranked - mean_ranked
                ) / scale_ranked

                if not np.isfinite(standardized).all():
                    raise FloatingPointError(
                        f"NaN/Inf al estandarizar filas "
                        f"{row_lo}:{row_hi}, seed={seed}."
                    )

                out[row_lo:row_hi, :] = standardized.astype(
                    OUTPUT_DTYPE,
                    copy=False,
                )

                pct = 100.0 * row_hi / N_SAMPLES
                elapsed = time.perf_counter() - t0

                print(
                    f"\r  writing processed H5: "
                    f"{row_hi:4d}/{N_SAMPLES} "
                    f"({pct:6.2f}%) "
                    f"{elapsed:7.1f} s",
                    end="",
                    flush=True,
                )

            print()

        os.replace(partial_path, output_path)

    except Exception:
        if partial_path.exists():
            partial_path.unlink()
        raise


def _verify_train_standardization(
    processed_h5: Path,
    train_idx: np.ndarray,
) -> dict:
    with h5py.File(processed_h5, "r") as f:
        ds = f["X"]

        # h5py requires increasing fancy indices.
        train_idx = np.sort(train_idx)
        X_train = np.asarray(
            ds[train_idx, :],
            dtype=np.float64,
        )

    mean_abs_max = float(
        np.max(np.abs(np.mean(X_train, axis=0)))
    )
    std = np.std(X_train, axis=0, ddof=0)

    nonconstant = std > 1e-10
    if np.any(nonconstant):
        std_abs_error_max = float(
            np.max(np.abs(std[nonconstant] - 1.0))
        )
    else:
        std_abs_error_max = 0.0

    return {
        "train_mean_abs_max": mean_abs_max,
        "train_std_abs_error_max_nonconstant": std_abs_error_max,
    }


def run() -> dict:
    if not STFT_H5.exists():
        raise FileNotFoundError(f"No existe STFT: {STFT_H5}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    free_gib = shutil.disk_usage(OUTPUT_DIR).free / (1024**3)

    print("=" * 96)
    print("LEAKAGE-SAFE TOP-K + STANDARDIZATION")
    print("=" * 96)
    print("STFT:", STFT_H5)
    print("Seeds:", SEEDS)
    print("K values:", K_VALUES)
    print("Max K:", MAX_K)
    print(f"Free disk: {free_gib:.2f} GiB")
    print()

    if free_gib < 3.0:
        raise OSError(
            "Hay menos de 3 GiB libres. "
            "No se inicia el preprocesamiento."
        )

    manifest = {
        "source_stft_h5": str(STFT_H5),
        "source_dataset": STFT_DATASET,
        "n_samples": N_SAMPLES,
        "n_original_features": N_FEATURES,
        "seeds": list(SEEDS),
        "k_values": list(K_VALUES),
        "max_k": MAX_K,
        "selection_rule": (
            "descending feature variance computed on healthy_train only"
        ),
        "scaling_rule": (
            "feature-wise StandardScaler equivalent fit on "
            "healthy_train only; ddof=0; zero-variance scale=1"
        ),
        "processed_feature_order": (
            "descending healthy-train variance ranking; "
            "first K columns correspond exactly to Top-K"
        ),
        "runs": [],
    }

    with h5py.File(STFT_H5, "r") as src:
        if STFT_DATASET not in src:
            raise KeyError(
                f"No existe dataset '{STFT_DATASET}' en {STFT_H5}."
            )

        ds = src[STFT_DATASET]

        if ds.shape != (N_SAMPLES, N_FEATURES):
            raise ValueError(
                f"Shape STFT inesperado: {ds.shape}; "
                f"esperado {(N_SAMPLES, N_FEATURES)}."
            )

        for seed in SEEDS:
            print()
            print("-" * 96)
            print(f"SEED {seed}")
            print("-" * 96)

            split = _load_split(seed)

            t_seed = time.perf_counter()

            mean_all, var_all, scale_all = _fit_train_moments(
                ds,
                split["train_idx"],
            )

            ranking = rank_features_by_variance(var_all)
            topk = build_topk_indices(ranking)

            ranked_idx = topk[MAX_K]
            mean_ranked = mean_all[ranked_idx]
            var_ranked = var_all[ranked_idx]
            scale_ranked = scale_all[ranked_idx]

            npz_path = (
                OUTPUT_DIR
                / f"preprocessing_seed_{seed:03d}.npz"
            )

            np.savez_compressed(
                npz_path,
                seed=np.array([seed], dtype=np.int64),
                ranking_all_features=ranking,
                variance_all_features=var_all,
                mean_all_features=mean_all,
                scale_all_features=scale_all,
                topk_1024_idx=topk[1024],
                topk_2048_idx=topk[2048],
                topk_4096_idx=topk[4096],
                topk_8192_idx=topk[8192],
                top8192_mean=mean_ranked,
                top8192_variance=var_ranked,
                top8192_scale=scale_ranked,
            )

            processed_h5 = (
                OUTPUT_DIR
                / f"features_seed_{seed:03d}_top8192_standardized.h5"
            )

            _write_processed_h5(
                ds=ds,
                output_path=processed_h5,
                ranked_idx=ranked_idx,
                mean_ranked=mean_ranked,
                scale_ranked=scale_ranked,
                seed=seed,
            )

            verification = _verify_train_standardization(
                processed_h5,
                split["train_idx"],
            )

            seed_elapsed = time.perf_counter() - t_seed

            print(
                "  verification | "
                f"max |train mean| = "
                f"{verification['train_mean_abs_max']:.3e} | "
                f"max |train std-1| = "
                f"{verification['train_std_abs_error_max_nonconstant']:.3e}"
            )
            print(f"  seed elapsed: {seed_elapsed:.2f} s")

            manifest["runs"].append(
                {
                    "seed": seed,
                    "split_npz": str(
                        SPLITS_DIR / f"split_seed_{seed:03d}.npz"
                    ),
                    "preprocessing_npz": str(npz_path),
                    "processed_h5": str(processed_h5),
                    "train_count": int(
                        len(split["train_idx"])
                    ),
                    "top_variance_feature_index_0based": int(
                        ranking[0]
                    ),
                    "top_feature_variance": float(
                        var_all[ranking[0]]
                    ),
                    "selected_feature_variance_min_top8192": float(
                        var_ranked[-1]
                    ),
                    "verification": verification,
                    "elapsed_seconds": float(seed_elapsed),
                }
            )

    manifest_path = OUTPUT_DIR / "preprocessing_manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("=" * 96)
    print("PREPROCESSING COMPLETE")
    print("=" * 96)
    print("Manifest:", manifest_path)
    print("Output dir:", OUTPUT_DIR)

    return manifest


if __name__ == "__main__":
    run()
