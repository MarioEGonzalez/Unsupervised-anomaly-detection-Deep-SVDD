
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy
from scipy import signal


PROJECT_ROOT = Path(
    r"C:\Users\Usuario\Documents\3. Unsupervised Structural Damage Detection"
)

SOURCE_MAT = PROJECT_ROOT / "01_data" / "00_raw" / "datacompletos_sin_escalar.mat"
OUTPUT_DIR = PROJECT_ROOT / "01_data" / "03_stft"

OUTPUT_H5 = OUTPUT_DIR / "stft_logpower_5740x52632.h5"
OUTPUT_META = OUTPUT_DIR / "stft_metadata.json"
OUTPUT_FEATURE_MAP = OUTPUT_DIR / "stft_feature_map.csv"
OUTPUT_FREQS = OUTPUT_DIR / "stft_frequencies_hz.npy"
OUTPUT_TIMES = OUTPUT_DIR / "stft_times_s.npy"

EXPECTED_SOURCE_SHA256 = (
    "9ad3945ecf1c2b780a8c5275193a8f01e8cb34f3d148d863bbbe8b7925e45f51"
)

N_SAMPLES = 5740
N_CHANNELS = 24
LENGTH = 2417
N_RAW_FEATURES = LENGTH * N_CHANNELS

FS = 275.0
WINDOW = "hann"
NPERSEG = 256
NOVERLAP = 128
NFFT = 256
EPS = 1e-12

BATCH_SIZE = 128
OUTPUT_DTYPE = np.float32
H5_COMPRESSION = "lzf"
H5_SHUFFLE = True

VERIFY_SOURCE_SHA256 = True
OVERWRITE = False


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def expected_dimensions(
    length: int,
    n_channels: int,
    nperseg: int,
    noverlap: int,
    nfft: int,
) -> tuple[int, int, int, int]:
    hop = nperseg - noverlap
    if hop <= 0:
        raise ValueError("nperseg debe ser mayor que noverlap.")
    if length < nperseg:
        raise ValueError("La longitud debe ser >= nperseg.")

    n_freq = nfft // 2 + 1
    n_time = 1 + (length - nperseg) // hop
    per_channel = n_freq * n_time
    total = n_channels * per_channel

    return n_freq, n_time, per_channel, total


def extract_sensor_block_from_array(
    X_features_by_samples: np.ndarray,
    sensor_index: int,
    length: int = LENGTH,
) -> np.ndarray:
    lo = sensor_index * length
    hi = (sensor_index + 1) * length
    return np.asarray(X_features_by_samples[lo:hi, :]).T


def compute_log_power_stft_batch(
    X_time: np.ndarray,
    fs: float = FS,
    window: str = WINDOW,
    nperseg: int = NPERSEG,
    noverlap: int = NOVERLAP,
    nfft: int = NFFT,
    eps: float = EPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_time = np.asarray(X_time, dtype=np.float64)

    freqs, times, zxx = signal.stft(
        X_time,
        fs=fs,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=False,
        return_onesided=True,
        boundary=None,
        padded=False,
        axis=-1,
    )

    log_power = np.log10(np.abs(zxx) ** 2 + eps)
    features = log_power.reshape(log_power.shape[0], -1)

    return features, freqs, times


def build_feature_map(
    n_channels: int,
    freqs: np.ndarray,
    times: np.ndarray,
) -> pd.DataFrame:
    rows = []
    feature_index = 0

    for channel in range(1, n_channels + 1):
        for f_idx, f_hz in enumerate(freqs):
            for t_idx, t_s in enumerate(times):
                rows.append(
                    {
                        "feature_index_0based": feature_index,
                        "feature_index_1based": feature_index + 1,
                        "channel_1based": channel,
                        "frequency_bin_0based": f_idx,
                        "frequency_hz": float(f_hz),
                        "time_frame_0based": t_idx,
                        "time_s": float(t_s),
                    }
                )
                feature_index += 1

    return pd.DataFrame(rows)


def validate_source_layout(ds: h5py.Dataset) -> None:
    expected_shape = (N_RAW_FEATURES, N_SAMPLES)

    if ds.shape != expected_shape:
        raise ValueError(
            f"Forma HDF5 inesperada: {ds.shape}. "
            f"Se esperaba {expected_shape} = features x samples."
        )

    if ds.dtype != np.dtype("float64"):
        print(
            f"Advertencia: dtype fuente={ds.dtype}; "
            "el dataset auditado previamente era float64."
        )


def _safe_prepare_output() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_H5.exists() and not OVERWRITE:
        raise FileExistsError(
            f"Ya existe el resultado final:\n{OUTPUT_H5}\n"
            "No se sobrescribe automáticamente. "
            "Si realmente desea regenerarlo, cambie OVERWRITE=True."
        )

    partial = OUTPUT_H5.with_suffix(".partial.h5")

    if partial.exists():
        partial.unlink()

    return partial


def run() -> dict:
    if not SOURCE_MAT.exists():
        raise FileNotFoundError(f"No existe el archivo fuente:\n{SOURCE_MAT}")

    n_freq, n_time, per_channel, total_features = expected_dimensions(
        LENGTH,
        N_CHANNELS,
        NPERSEG,
        NOVERLAP,
        NFFT,
    )

    if total_features != 52632:
        raise AssertionError(
            f"Se esperaban 52,632 características STFT, "
            f"se calcularon {total_features}."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print("STFT LOG-POWER FEATURE GENERATION")
    print("=" * 96)
    print("Fuente:", SOURCE_MAT)
    print("Salida:", OUTPUT_H5)
    print()
    print("Parámetros:")
    print(f"  fs         = {FS} Hz")
    print(f"  window     = {WINDOW}")
    print(f"  nperseg    = {NPERSEG}")
    print(f"  noverlap   = {NOVERLAP}")
    print(f"  hop        = {NPERSEG - NOVERLAP}")
    print(f"  nfft       = {NFFT}")
    print(f"  boundary   = None")
    print(f"  padded     = False")
    print(f"  detrend    = False")
    print(f"  epsilon    = {EPS}")
    print(f"  transform  = log10(|STFT|^2 + epsilon)")
    print()
    print(
        f"Dimensión: {N_SAMPLES} x "
        f"({N_CHANNELS} x {n_freq} x {n_time}) "
        f"= {N_SAMPLES} x {total_features}"
    )
    print()

    if VERIFY_SOURCE_SHA256:
        print("Verificando SHA-256 del .mat fuente...")
        t_hash = time.perf_counter()
        source_sha256 = sha256_file(SOURCE_MAT)
        hash_elapsed = time.perf_counter() - t_hash
        print(f"  SHA-256: {source_sha256}")
        print(f"  Tiempo:  {hash_elapsed:.2f} s")

        if source_sha256 != EXPECTED_SOURCE_SHA256:
            raise ValueError(
                "El SHA-256 del archivo fuente NO coincide con el archivo "
                "auditado previamente. Se detiene la ejecución."
            )
    else:
        source_sha256 = None
        hash_elapsed = None

    free_bytes = shutil.disk_usage(OUTPUT_DIR).free
    print(f"Espacio libre: {free_bytes / (1024**3):.2f} GiB")

    if free_bytes < 2 * 1024**3:
        raise OSError(
            "Hay menos de 2 GiB libres. No se inicia la generación STFT."
        )

    partial_path = _safe_prepare_output()

    start_total = time.perf_counter()
    global_min = np.inf
    global_max = -np.inf

    freqs_reference = None
    times_reference = None

    try:
        with h5py.File(SOURCE_MAT, "r") as src, h5py.File(
            partial_path, "w"
        ) as dst:
            if "datacompleto" not in src:
                raise KeyError("No existe la variable 'datacompleto'.")

            raw = src["datacompleto"]
            validate_source_layout(raw)

            out = dst.create_dataset(
                "X_stft",
                shape=(N_SAMPLES, total_features),
                dtype=OUTPUT_DTYPE,
                chunks=(32, per_channel),
                compression=H5_COMPRESSION,
                shuffle=H5_SHUFFLE,
            )

            out.attrs["representation"] = "log10(abs(STFT)^2 + eps)"
            out.attrs["feature_order"] = (
                "channel-major; within each channel: "
                "frequency-major, time-frame-minor"
            )
            out.attrs["fs_hz"] = FS
            out.attrs["window"] = WINDOW
            out.attrs["nperseg"] = NPERSEG
            out.attrs["noverlap"] = NOVERLAP
            out.attrs["nfft"] = NFFT
            out.attrs["eps"] = EPS
            out.attrs["n_channels"] = N_CHANNELS
            out.attrs["raw_length_per_channel"] = LENGTH

            for ch in range(N_CHANNELS):
                ch_start = time.perf_counter()

                raw_lo = ch * LENGTH
                raw_hi = (ch + 1) * LENGTH

                # El dataset fuente está almacenado como:
                # [2417 valores sensor 1, 2417 sensor 2, ..., sensor 24]
                # x 5740 experimentos.
                sensor_data = np.asarray(
                    raw[raw_lo:raw_hi, :],
                    dtype=np.float64,
                ).T

                if sensor_data.shape != (N_SAMPLES, LENGTH):
                    raise AssertionError(
                        f"Canal {ch+1}: forma inesperada "
                        f"{sensor_data.shape}."
                    )

                out_lo = ch * per_channel
                out_hi = (ch + 1) * per_channel

                for batch_lo in range(0, N_SAMPLES, BATCH_SIZE):
                    batch_hi = min(batch_lo + BATCH_SIZE, N_SAMPLES)

                    batch_features, freqs, times = (
                        compute_log_power_stft_batch(
                            sensor_data[batch_lo:batch_hi, :]
                        )
                    )

                    if batch_features.shape != (
                        batch_hi - batch_lo,
                        per_channel,
                    ):
                        raise AssertionError(
                            f"Forma STFT inesperada: "
                            f"{batch_features.shape}."
                        )

                    if not np.isfinite(batch_features).all():
                        raise FloatingPointError(
                            f"Se detectaron NaN/Inf en canal {ch+1}, "
                            f"muestras {batch_lo}:{batch_hi}."
                        )

                    if freqs_reference is None:
                        freqs_reference = freqs.copy()
                        times_reference = times.copy()
                    else:
                        if not np.array_equal(freqs_reference, freqs):
                            raise AssertionError(
                                "El eje de frecuencia cambió entre lotes."
                            )
                        if not np.array_equal(times_reference, times):
                            raise AssertionError(
                                "El eje temporal cambió entre lotes."
                            )

                    global_min = min(
                        global_min,
                        float(np.min(batch_features)),
                    )
                    global_max = max(
                        global_max,
                        float(np.max(batch_features)),
                    )

                    out[
                        batch_lo:batch_hi,
                        out_lo:out_hi,
                    ] = batch_features.astype(
                        OUTPUT_DTYPE,
                        copy=False,
                    )

                ch_elapsed = time.perf_counter() - ch_start
                total_elapsed = time.perf_counter() - start_total

                print(
                    f"Canal {ch+1:02d}/{N_CHANNELS} terminado | "
                    f"{ch_elapsed:7.2f} s | "
                    f"total {total_elapsed:8.2f} s"
                )

            dst.attrs["source_mat"] = str(SOURCE_MAT)
            dst.attrs["source_sha256"] = (
                source_sha256 if source_sha256 is not None else "not_checked"
            )

        os.replace(partial_path, OUTPUT_H5)

    except Exception:
        if partial_path.exists():
            partial_path.unlink()
        raise

    total_elapsed = time.perf_counter() - start_total

    if freqs_reference is None or times_reference is None:
        raise RuntimeError("No se generaron ejes STFT.")

    np.save(OUTPUT_FREQS, freqs_reference)
    np.save(OUTPUT_TIMES, times_reference)

    feature_map = build_feature_map(
        N_CHANNELS,
        freqs_reference,
        times_reference,
    )

    if len(feature_map) != total_features:
        raise AssertionError(
            "El mapa de características no coincide con la dimensión STFT."
        )

    feature_map.to_csv(OUTPUT_FEATURE_MAP, index=False)

    with h5py.File(OUTPUT_H5, "r") as f:
        ds = f["X_stft"]
        final_shape = tuple(ds.shape)
        final_dtype = str(ds.dtype)
        final_chunks = tuple(ds.chunks) if ds.chunks is not None else None

    if final_shape != (N_SAMPLES, total_features):
        raise AssertionError(
            f"Archivo final con forma incorrecta: {final_shape}."
        )

    metadata = {
        "source_mat": str(SOURCE_MAT),
        "source_sha256": source_sha256,
        "source_layout": (
            "features_x_samples; sensor-major raw unfolding: "
            "2417 consecutive values per sensor"
        ),
        "output_h5": str(OUTPUT_H5),
        "output_dataset": "X_stft",
        "output_shape": list(final_shape),
        "output_dtype": final_dtype,
        "output_chunks": list(final_chunks) if final_chunks else None,
        "output_compression": H5_COMPRESSION,
        "n_samples": N_SAMPLES,
        "n_channels": N_CHANNELS,
        "raw_samples_per_channel": LENGTH,
        "stft": {
            "fs_hz": FS,
            "window": WINDOW,
            "nperseg": NPERSEG,
            "noverlap": NOVERLAP,
            "hop": NPERSEG - NOVERLAP,
            "nfft": NFFT,
            "detrend": False,
            "return_onesided": True,
            "boundary": None,
            "padded": False,
            "epsilon": EPS,
            "representation": "log10(abs(STFT)^2 + epsilon)",
        },
        "dimensions": {
            "frequency_bins": int(n_freq),
            "time_frames": int(n_time),
            "features_per_channel": int(per_channel),
            "total_features": int(total_features),
        },
        "feature_order": (
            "channel-major; within each channel: "
            "frequency-major, time-frame-minor"
        ),
        "frequency_axis_file": str(OUTPUT_FREQS),
        "time_axis_file": str(OUTPUT_TIMES),
        "feature_map_file": str(OUTPUT_FEATURE_MAP),
        "global_feature_min_before_float32_storage": float(global_min),
        "global_feature_max_before_float32_storage": float(global_max),
        "timing_seconds": {
            "sha256": hash_elapsed,
            "stft_and_write": float(total_elapsed),
        },
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "h5py": h5py.__version__,
            "pandas": pd.__version__,
        },
    }

    OUTPUT_META.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("=" * 96)
    print("STFT GENERATION COMPLETE")
    print("=" * 96)
    print("HDF5:", OUTPUT_H5)
    print("Shape:", final_shape)
    print("Dtype:", final_dtype)
    print("Feature map:", OUTPUT_FEATURE_MAP)
    print("Metadata:", OUTPUT_META)
    print(f"Tiempo STFT + escritura: {total_elapsed:.2f} s")
    print(
        f"Rango log-power: [{global_min:.6f}, {global_max:.6f}]"
    )

    return metadata


if __name__ == "__main__":
    run()
