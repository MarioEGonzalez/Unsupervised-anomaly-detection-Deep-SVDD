
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(
    r"C:\Users\Usuario\Documents\3. Unsupervised Structural Damage Detection"
)

OUTPUT_METADATA_DIR = PROJECT_ROOT / "01_data" / "01_verified" / "metadata_final"
OUTPUT_SPLITS_DIR = PROJECT_ROOT / "01_data" / "02_splits"

SEEDS = (11, 22, 33, 42, 55, 66, 77, 88, 99, 111)

AMPLITUDES = (0.5, 1.0, 2.0, 3.0)

STRUCTURAL_BLOCKS = [
    ("healthy", 0, 2460, 615),
    ("crack_level_1", 2460, 3280, 205),
    ("crack_level_2", 3280, 4100, 205),
    ("crack_level_3", 4100, 4920, 205),
    ("crack_level_4", 4920, 5740, 205),
]

N_TOTAL = 5740
N_HEALTHY = 2460
N_DAMAGED = 3280


def build_reconstructed_metadata() -> pd.DataFrame:
    rows = []

    for state, start, end, n_per_amplitude in STRUCTURAL_BLOCKS:
        expected = n_per_amplitude * len(AMPLITUDES)

        if (end - start) != expected:
            raise ValueError(
                f"{state}: el bloque tiene {end-start} muestras, "
                f"pero se esperaban {expected}."
            )

        for block_position, amplitude in enumerate(AMPLITUDES, start=1):
            lo = start + (block_position - 1) * n_per_amplitude
            hi = start + block_position * n_per_amplitude

            for idx in range(lo, hi):
                rows.append(
                    {
                        "row_index_0based": idx,
                        "row_index_1based": idx + 1,
                        "structural_state": state,
                        "binary_state": 0 if state == "healthy" else 1,
                        "amplitude": float(amplitude),
                        "amplitude_block_position": block_position,
                        "amplitude_metadata_status": "RECONSTRUCTED",
                        "amplitude_metadata_basis": (
                            "documented counts per amplitude + "
                            "consistent monotonic block-level RMS audit"
                        ),
                    }
                )

    df = pd.DataFrame(rows).sort_values("row_index_0based").reset_index(drop=True)

    if len(df) != N_TOTAL:
        raise AssertionError(f"Se esperaban {N_TOTAL} filas, se obtuvieron {len(df)}.")

    if not np.array_equal(df["row_index_0based"].to_numpy(), np.arange(N_TOTAL)):
        raise AssertionError("Los índices reconstruidos no cubren exactamente 0..5739.")

    if int((df["binary_state"] == 0).sum()) != N_HEALTHY:
        raise AssertionError("Conteo sano incorrecto.")

    if int((df["binary_state"] == 1).sum()) != N_DAMAGED:
        raise AssertionError("Conteo dañado incorrecto.")

    return df


def create_one_split(metadata: pd.DataFrame, seed: int) -> dict:
    healthy = metadata[metadata["binary_state"] == 0].copy()

    healthy_idx = healthy["row_index_0based"].to_numpy(dtype=np.int64)
    healthy_amp = healthy["amplitude"].to_numpy(dtype=float)

    train_idx, temp_idx = train_test_split(
        healthy_idx,
        test_size=0.30,
        random_state=int(seed),
        shuffle=True,
        stratify=healthy_amp,
    )

    amp_by_index = metadata.set_index("row_index_0based")["amplitude"]

    temp_amp = amp_by_index.loc[temp_idx].to_numpy(dtype=float)

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=int(seed) + 10000,
        shuffle=True,
        stratify=temp_amp,
    )

    damage_idx = metadata.loc[
        metadata["binary_state"] == 1,
        "row_index_0based",
    ].to_numpy(dtype=np.int64)

    train_idx = np.sort(train_idx.astype(np.int64))
    val_idx = np.sort(val_idx.astype(np.int64))
    test_idx = np.sort(test_idx.astype(np.int64))
    damage_idx = np.sort(damage_idx.astype(np.int64))

    if len(train_idx) != 1722:
        raise AssertionError(f"Train esperado 1722, obtenido {len(train_idx)}.")

    if len(val_idx) != 369:
        raise AssertionError(f"Val esperado 369, obtenido {len(val_idx)}.")

    if len(test_idx) != 369:
        raise AssertionError(f"Test esperado 369, obtenido {len(test_idx)}.")

    if len(damage_idx) != 3280:
        raise AssertionError(f"Damage esperado 3280, obtenido {len(damage_idx)}.")

    sets = [set(train_idx), set(val_idx), set(test_idx)]

    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise AssertionError("Existe solapamiento entre train/val/test.")

    if np.any(train_idx >= N_HEALTHY):
        raise AssertionError("Train contiene muestras dañadas.")

    if np.any(val_idx >= N_HEALTHY):
        raise AssertionError("Validation contiene muestras dañadas.")

    if np.any(test_idx >= N_HEALTHY):
        raise AssertionError("Test sano contiene muestras dañadas.")

    if np.any(damage_idx < N_HEALTHY):
        raise AssertionError("El conjunto de daño contiene muestras sanas.")

    return {
        "seed": int(seed),
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "damage_idx": damage_idx,
    }


def _role_table_for_seed(
    metadata: pd.DataFrame,
    split: dict,
) -> pd.DataFrame:
    df = metadata.copy()
    df["split_role"] = "damage_final_evaluation"

    df.loc[split["train_idx"], "split_role"] = "healthy_train"
    df.loc[split["val_idx"], "split_role"] = "healthy_validation"
    df.loc[split["test_idx"], "split_role"] = "healthy_test"

    df["seed"] = int(split["seed"])

    return df


def _amplitude_counts(
    metadata: pd.DataFrame,
    indices: np.ndarray,
) -> dict:
    subset = metadata.set_index("row_index_0based").loc[indices]

    counts = (
        subset["amplitude"]
        .value_counts()
        .sort_index()
    )

    return {
        str(float(k)): int(v)
        for k, v in counts.items()
    }


def run() -> dict:
    OUTPUT_METADATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    metadata = build_reconstructed_metadata()

    metadata_path = OUTPUT_METADATA_DIR / "verified_reconstructed_metadata.csv"
    metadata.to_csv(metadata_path, index=False)

    splits_manifest = {
        "project_root": str(PROJECT_ROOT),
        "strategy": (
            "healthy-only 70/15/15 split, stratified by reconstructed "
            "excitation amplitude; all damaged samples excluded from "
            "train/validation/test calibration and reserved for final evaluation"
        ),
        "amplitude_metadata_status": "RECONSTRUCTED",
        "amplitudes": list(AMPLITUDES),
        "seeds": list(SEEDS),
        "expected_counts": {
            "healthy_total": N_HEALTHY,
            "healthy_train": 1722,
            "healthy_validation": 369,
            "healthy_test": 369,
            "damaged_final_evaluation": N_DAMAGED,
        },
        "runs": [],
    }

    print("=" * 90)
    print("CREATING LEAKAGE-SAFE STRATIFIED SPLITS")
    print("=" * 90)
    print("Metadata:", metadata_path)
    print()

    for seed in SEEDS:
        split = create_one_split(metadata, seed)

        npz_path = OUTPUT_SPLITS_DIR / f"split_seed_{seed:03d}.npz"
        np.savez_compressed(
            npz_path,
            seed=np.array([seed], dtype=np.int64),
            train_idx=split["train_idx"],
            val_idx=split["val_idx"],
            test_idx=split["test_idx"],
            damage_idx=split["damage_idx"],
        )

        csv_path = OUTPUT_SPLITS_DIR / f"split_seed_{seed:03d}.csv"
        role_table = _role_table_for_seed(metadata, split)
        role_table.to_csv(csv_path, index=False)

        summary = {
            "seed": seed,
            "npz": str(npz_path),
            "csv": str(csv_path),
            "counts": {
                "train": int(len(split["train_idx"])),
                "validation": int(len(split["val_idx"])),
                "healthy_test": int(len(split["test_idx"])),
                "damage_final_evaluation": int(len(split["damage_idx"])),
            },
            "amplitude_counts": {
                "train": _amplitude_counts(metadata, split["train_idx"]),
                "validation": _amplitude_counts(metadata, split["val_idx"]),
                "healthy_test": _amplitude_counts(metadata, split["test_idx"]),
            },
        }

        splits_manifest["runs"].append(summary)

        print(
            f"seed={seed:3d} | "
            f"train={len(split['train_idx'])} | "
            f"val={len(split['val_idx'])} | "
            f"healthy_test={len(split['test_idx'])} | "
            f"damage={len(split['damage_idx'])}"
        )
        print("   train amplitudes:", summary["amplitude_counts"]["train"])
        print("   val   amplitudes:", summary["amplitude_counts"]["validation"])
        print("   test  amplitudes:", summary["amplitude_counts"]["healthy_test"])

    manifest_path = OUTPUT_SPLITS_DIR / "splits_manifest.json"
    manifest_path.write_text(
        json.dumps(splits_manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("=" * 90)
    print("DONE")
    print("=" * 90)
    print("Manifest:", manifest_path)
    print("Splits:", OUTPUT_SPLITS_DIR)

    return splits_manifest


if __name__ == "__main__":
    run()
