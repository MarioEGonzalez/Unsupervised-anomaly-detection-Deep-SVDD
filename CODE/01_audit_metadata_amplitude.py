
from __future__ import annotations

import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(
    r"C:\Users\Usuario\Documents\3. Unsupervised Structural Damage Detection"
)

MAT_PATH = PROJECT_ROOT / "01_data" / "00_raw" / "datacompletos_sin_escalar.mat"
OUTPUT_DIR = PROJECT_ROOT / "01_data" / "01_verified" / "metadata_audit"

EXPECTED_SAMPLES = 5740
EXPECTED_FEATURES = 58008

AMPLITUDES = (0.5, 1.0, 2.0, 3.0)

STRUCTURAL_BLOCKS = [
    ("healthy", 0, 2460, 615),
    ("damage_block_1", 2460, 3280, 205),
    ("damage_block_2", 3280, 4100, 205),
    ("damage_block_3", 4100, 4920, 205),
    ("damage_block_4", 4920, 5740, 205),
]

ROW_BLOCK_SIZE = 1024


def equal_contiguous_blocks(start: int, n_samples: int, n_blocks: int = 4):
    if n_samples % n_blocks != 0:
        raise ValueError(
            f"{n_samples} samples no puede dividirse exactamente en {n_blocks} bloques."
        )
    block_size = n_samples // n_blocks
    return [
        (start + i * block_size, start + (i + 1) * block_size)
        for i in range(n_blocks)
    ]


def infer_block_amplitude_mapping(
    block_summaries: list[dict],
    amplitudes: tuple[float, ...] = AMPLITUDES,
) -> dict[int, float]:
    if len(block_summaries) != len(amplitudes):
        raise ValueError("Debe existir un bloque por cada amplitud.")

    ranked_blocks = sorted(
        block_summaries,
        key=lambda x: float(x["median_rms"]),
    )
    ranked_amplitudes = sorted(float(a) for a in amplitudes)

    return {
        int(block["block_position"]): amp
        for block, amp in zip(ranked_blocks, ranked_amplitudes)
    }


def _mad(x: np.ndarray) -> float:
    med = np.median(x)
    return float(np.median(np.abs(x - med)))


def _fit_origin_r2(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    denom = float(np.dot(x, x))
    if denom <= 0:
        return 0.0

    beta = float(np.dot(x, y) / denom)
    y_hat = beta * x

    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))

    if ss_tot <= 0:
        return 1.0 if ss_res <= 1e-12 else 0.0

    return float(1.0 - ss_res / ss_tot)


def _nearest_centroid_labels(
    values: np.ndarray,
    centroids_by_amplitude: dict[float, float],
) -> np.ndarray:
    amplitudes = np.array(sorted(centroids_by_amplitude.keys()), dtype=float)
    centroids = np.array(
        [centroids_by_amplitude[a] for a in amplitudes],
        dtype=float,
    )

    safe_values = np.maximum(values, 1e-15)
    safe_centroids = np.maximum(centroids, 1e-15)

    distances = np.abs(
        np.log(safe_values[:, None]) - np.log(safe_centroids[None, :])
    )
    nearest = np.argmin(distances, axis=1)

    return amplitudes[nearest]


def audit_structural_block_from_rms(
    rms_values: np.ndarray,
    global_start: int,
    structural_state: str,
    n_per_amplitude: int,
    amplitudes: tuple[float, ...] = AMPLITUDES,
) -> dict:
    rms_values = np.asarray(rms_values, dtype=float)
    expected = n_per_amplitude * len(amplitudes)

    if rms_values.size != expected:
        raise ValueError(
            f"{structural_state}: se esperaban {expected} valores RMS, "
            f"se recibieron {rms_values.size}."
        )

    block_summaries = []

    for i in range(len(amplitudes)):
        lo = i * n_per_amplitude
        hi = (i + 1) * n_per_amplitude
        x = rms_values[lo:hi]

        block_summaries.append({
            "block_position": i + 1,
            "global_start_index": int(global_start + lo),
            "global_end_index_exclusive": int(global_start + hi),
            "n_samples": int(x.size),
            "median_rms": float(np.median(x)),
            "mean_rms": float(np.mean(x)),
            "std_rms": float(np.std(x, ddof=1)),
            "q25_rms": float(np.percentile(x, 25.0)),
            "q75_rms": float(np.percentile(x, 75.0)),
            "mad_rms": _mad(x),
        })

    mapping = infer_block_amplitude_mapping(block_summaries, amplitudes)

    centroids_by_amplitude = {
        float(mapping[int(s["block_position"])]): float(s["median_rms"])
        for s in block_summaries
    }

    expected_labels = np.concatenate([
        np.full(n_per_amplitude, mapping[i + 1], dtype=float)
        for i in range(len(amplitudes))
    ])

    nearest_labels = _nearest_centroid_labels(
        rms_values,
        centroids_by_amplitude,
    )

    agreement = float(np.mean(nearest_labels == expected_labels))

    sorted_pairs = sorted(
        (
            float(mapping[int(s["block_position"])]),
            float(s["median_rms"]),
        )
        for s in block_summaries
    )

    x_amp = np.array([p[0] for p in sorted_pairs], dtype=float)
    y_med = np.array([p[1] for p in sorted_pairs], dtype=float)

    linear_r2 = _fit_origin_r2(x_amp, y_med)

    sorted_medians = np.sort(y_med)
    adjacent_ratios = sorted_medians[1:] / np.maximum(sorted_medians[:-1], 1e-15)
    min_adjacent_ratio = float(np.min(adjacent_ratios))

    supported = bool(
        agreement >= 0.90
        and linear_r2 >= 0.95
        and min_adjacent_ratio >= 1.25
    )

    return {
        "structural_state": structural_state,
        "global_start_index": int(global_start),
        "n_samples": int(rms_values.size),
        "n_per_amplitude": int(n_per_amplitude),
        "block_summaries": block_summaries,
        "block_to_amplitude": {
            str(k): float(v)
            for k, v in sorted(mapping.items())
        },
        "nearest_centroid_block_agreement": agreement,
        "linear_amplitude_r2": linear_r2,
        "minimum_adjacent_median_ratio": min_adjacent_ratio,
        "contiguous_amplitude_blocks_supported": supported,
    }


def build_global_recommendation(class_results: list[dict]) -> dict:
    mappings = [
        tuple(sorted(r["block_to_amplitude"].items()))
        for r in class_results
    ]

    mapping_consistent = len(set(mappings)) == 1
    all_supported = all(
        bool(r["contiguous_amplitude_blocks_supported"])
        for r in class_results
    )

    min_agreement = min(
        float(r["nearest_centroid_block_agreement"])
        for r in class_results
    )
    min_r2 = min(
        float(r["linear_amplitude_r2"])
        for r in class_results
    )

    if mapping_consistent and all_supported:
        decision = "ACCEPT_CONTIGUOUS_AMPLITUDE_BLOCKS"
        reason = (
            "Los cinco bloques estructurales muestran cuatro grupos contiguos "
            "con separación energética clara, relación aproximadamente lineal "
            "con la amplitud y el mismo orden de bloques."
        )
    else:
        decision = "INCONCLUSIVE"
        reason = (
            "La evidencia no es suficientemente consistente para asignar "
            "amplitudes por posición de fila sin revisión adicional."
        )

    return {
        "decision": decision,
        "mapping_consistent_across_structural_blocks": mapping_consistent,
        "all_structural_blocks_supported": all_supported,
        "minimum_nearest_centroid_block_agreement": min_agreement,
        "minimum_linear_amplitude_r2": min_r2,
        "reason": reason,
    }


def compute_sample_energy_metrics(
    mat_path: Path,
    expected_samples: int = EXPECTED_SAMPLES,
    expected_features: int = EXPECTED_FEATURES,
    row_block_size: int = ROW_BLOCK_SIZE,
    show_progress: bool = True,
):
    if not mat_path.exists():
        raise FileNotFoundError(f"No existe: {mat_path}")

    sum_sq = np.zeros(expected_samples, dtype=np.float64)
    sum_abs = np.zeros(expected_samples, dtype=np.float64)

    with h5py.File(mat_path, "r") as f:
        if "datacompleto" not in f:
            raise KeyError("No existe la variable 'datacompleto'.")

        ds = f["datacompleto"]

        if ds.shape == (expected_features, expected_samples):
            orientation = "features_x_samples"

            total_blocks = int(np.ceil(expected_features / row_block_size))
            t0 = time.perf_counter()

            for block_id, start in enumerate(
                range(0, expected_features, row_block_size),
                start=1,
            ):
                end = min(start + row_block_size, expected_features)

                block = np.asarray(
                    ds[start:end, :],
                    dtype=np.float64,
                )

                sum_sq += np.sum(block * block, axis=0)
                sum_abs += np.sum(np.abs(block), axis=0)

                if show_progress:
                    elapsed = time.perf_counter() - t0
                    pct = 100.0 * end / expected_features
                    print(
                        f"\rLeyendo filas {start:5d}:{end:5d} / "
                        f"{expected_features}  "
                        f"({pct:6.2f}%)  "
                        f"bloque {block_id}/{total_blocks}  "
                        f"{elapsed:7.1f} s",
                        end="",
                        flush=True,
                    )

            if show_progress:
                print()

        elif ds.shape == (expected_samples, expected_features):
            orientation = "samples_x_features"

            total_blocks = int(np.ceil(expected_features / row_block_size))
            t0 = time.perf_counter()

            for block_id, start in enumerate(
                range(0, expected_features, row_block_size),
                start=1,
            ):
                end = min(start + row_block_size, expected_features)

                block = np.asarray(
                    ds[:, start:end],
                    dtype=np.float64,
                )

                sum_sq += np.sum(block * block, axis=1)
                sum_abs += np.sum(np.abs(block), axis=1)

                if show_progress:
                    elapsed = time.perf_counter() - t0
                    pct = 100.0 * end / expected_features
                    print(
                        f"\rLeyendo columnas {start:5d}:{end:5d} / "
                        f"{expected_features} "
                        f"({pct:6.2f}%) "
                        f"bloque {block_id}/{total_blocks} "
                        f"{elapsed:7.1f} s",
                        end="",
                        flush=True,
                    )

            if show_progress:
                print()

        else:
            raise ValueError(
                f"Forma inesperada de datacompleto: {ds.shape}"
            )

    rms = np.sqrt(sum_sq / expected_features)
    mean_abs = sum_abs / expected_features

    return rms, mean_abs, orientation


def _build_candidate_metadata(
    rms: np.ndarray,
    mean_abs: np.ndarray,
    class_results: list[dict],
) -> pd.DataFrame:
    rows = []

    result_map = {
        r["structural_state"]: r
        for r in class_results
    }

    for state, start, end, n_per_amp in STRUCTURAL_BLOCKS:
        result = result_map[state]
        mapping = {
            int(k): float(v)
            for k, v in result["block_to_amplitude"].items()
        }

        for idx in range(start, end):
            local = idx - start
            block_position = local // n_per_amp + 1

            rows.append({
                "row_index_0based": idx,
                "row_index_1based": idx + 1,
                "structural_state_hypothesis": state,
                "amplitude_block_position": int(block_position),
                "amplitude_candidate": mapping[int(block_position)],
                "rms_all_58008_values": float(rms[idx]),
                "mean_abs_all_58008_values": float(mean_abs[idx]),
                "amplitude_assignment_status": (
                    "SUPPORTED_BY_AUDIT"
                    if result["contiguous_amplitude_blocks_supported"]
                    else "UNCONFIRMED"
                ),
            })

    return pd.DataFrame(rows)


def _save_energy_plot(
    rms: np.ndarray,
    output_dir: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(np.arange(rms.size), rms, linewidth=0.6)

    for state, start, end, n_per_amp in STRUCTURAL_BLOCKS:
        ax.axvline(start, linewidth=0.8, linestyle="--")
        for k in range(1, 4):
            ax.axvline(start + k * n_per_amp, linewidth=0.5, linestyle=":")

    ax.set_yscale("log")
    ax.set_xlabel("Row index")
    ax.set_ylabel("Global RMS of 58,008 values")
    ax.set_title("Energy audit for excitation-amplitude blocks")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        output_dir / "rms_by_row_with_expected_boundaries.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)


def run_audit() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 92)
    print("AMPLITUDE / METADATA AUDIT - OPTIMIZED HDF5 READER")
    print("=" * 92)
    print("Archivo:", MAT_PATH)
    print("Leyendo el HDF5 por filas para respetar chunks=(1, 5740)...")
    print()

    t0 = time.perf_counter()

    rms, mean_abs, orientation = compute_sample_energy_metrics(
        MAT_PATH,
        expected_samples=EXPECTED_SAMPLES,
        expected_features=EXPECTED_FEATURES,
        row_block_size=ROW_BLOCK_SIZE,
        show_progress=True,
    )

    read_time = time.perf_counter() - t0

    class_results = []

    for state, start, end, n_per_amp in STRUCTURAL_BLOCKS:
        result = audit_structural_block_from_rms(
            rms_values=rms[start:end],
            global_start=start,
            structural_state=state,
            n_per_amplitude=n_per_amp,
            amplitudes=AMPLITUDES,
        )
        class_results.append(result)

    global_recommendation = build_global_recommendation(class_results)

    metadata = _build_candidate_metadata(
        rms=rms,
        mean_abs=mean_abs,
        class_results=class_results,
    )

    metadata.to_csv(
        OUTPUT_DIR / "sample_level_metadata_candidate.csv",
        index=False,
    )

    pd.DataFrame([
        {
            "structural_state": r["structural_state"],
            "block_to_amplitude": json.dumps(r["block_to_amplitude"]),
            "nearest_centroid_block_agreement": r[
                "nearest_centroid_block_agreement"
            ],
            "linear_amplitude_r2": r["linear_amplitude_r2"],
            "minimum_adjacent_median_ratio": r[
                "minimum_adjacent_median_ratio"
            ],
            "contiguous_amplitude_blocks_supported": r[
                "contiguous_amplitude_blocks_supported"
            ],
        }
        for r in class_results
    ]).to_csv(
        OUTPUT_DIR / "amplitude_block_audit_summary.csv",
        index=False,
    )

    _save_energy_plot(
        rms=rms,
        output_dir=OUTPUT_DIR,
    )

    report = {
        "source_file": str(MAT_PATH),
        "detected_hdf5_orientation": orientation,
        "hdf5_read_strategy": "feature_row_blocks",
        "row_block_size": ROW_BLOCK_SIZE,
        "energy_read_elapsed_seconds": float(read_time),
        "expected_samples": EXPECTED_SAMPLES,
        "expected_features": EXPECTED_FEATURES,
        "amplitudes_under_test": list(AMPLITUDES),
        "structural_block_hypothesis": [
            {
                "structural_state": state,
                "start_index": start,
                "end_index_exclusive": end,
                "n_samples": end - start,
                "n_per_amplitude": n_per_amp,
            }
            for state, start, end, n_per_amp in STRUCTURAL_BLOCKS
        ],
        "class_results": class_results,
        "global_recommendation": global_recommendation,
        "important_note": (
            "Las etiquetas de amplitud se infieren de la estructura de bloques "
            "y de la energía de respuesta. No deben darse por confirmadas si "
            "la decisión global es INCONCLUSIVE."
        ),
    }

    (OUTPUT_DIR / "metadata_amplitude_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("=" * 92)
    print("RESULTADOS")
    print("=" * 92)
    print(f"Tiempo de lectura/energía: {read_time:.2f} s")
    print("Orientación:", orientation)
    print()

    for r in class_results:
        print(f"[{r['structural_state']}]")
        print("  mapping:", r["block_to_amplitude"])
        print(
            "  agreement:",
            f"{r['nearest_centroid_block_agreement']:.4f}",
        )
        print(
            "  linear R2:",
            f"{r['linear_amplitude_r2']:.4f}",
        )
        print(
            "  min adjacent median ratio:",
            f"{r['minimum_adjacent_median_ratio']:.4f}",
        )
        print(
            "  supported:",
            r["contiguous_amplitude_blocks_supported"],
        )
        print()

    print("GLOBAL DECISION:")
    print(" ", global_recommendation["decision"])
    print(" ", global_recommendation["reason"])
    print()
    print("Resultados guardados en:")
    print(OUTPUT_DIR)

    return report


if __name__ == "__main__":
    run_audit()
