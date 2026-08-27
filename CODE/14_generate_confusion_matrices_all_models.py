
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from sklearn.metrics import confusion_matrix


PROJECT_ROOT = Path(
    r"C:\Users\Usuario\Documents\3. Unsupervised Structural Damage Detection"
)

SOURCE_RUN = PROJECT_ROOT / "04_runs" / "overnight_batch_v1"

RESULTS_FIGURES = PROJECT_ROOT / "05_results" / "figures"
MANUSCRIPT_FIGURES = PROJECT_ROOT / "06_manuscript" / "figures"

REPRESENTATIVE_SEED = 42
PRIMARY_K = 4096
PRIMARY_ALPHA = 0.05

MODELS = (
    ("IsolationForest", "standard", "Isolation Forest", "if"),
    ("Autoencoder", "standard", "Autoencoder", "ae"),
    ("DeepSVDD", "standard", "Deep SVDD", "svdd"),
    (
        "DeepSVDD",
        "dispersion",
        "Deep SVDD + dispersion",
        "svdd_dispersion",
    ),
)

# Light/pastel blue palette.
PASTEL_BLUES = LinearSegmentedColormap.from_list(
    "pastel_blues",
    [
        "#F8FBFF",
        "#E5F1FA",
        "#CCE4F3",
        "#A9D1E8",
        "#7FB9D8",
    ],
)

TEXT_COLOR = "#17365D"
GRID_COLOR = "#FFFFFF"


def expected_output_names():
    names = []

    for _, _, _, short in MODELS:
        names.extend([
            f"confusion_matrix_seed042_{short}.pdf",
            f"confusion_matrix_seed042_{short}.png",
        ])

    names.extend([
        "confusion_matrices_seed042_all_models.pdf",
        "confusion_matrices_seed042_all_models.png",
    ])

    return names


def model_run_name(model, variant):
    seed = REPRESENTATIVE_SEED

    if model == "IsolationForest":
        return f"IF_seed{seed:03d}_K{PRIMARY_K}"

    if model == "Autoencoder":
        return f"AE_seed{seed:03d}_K{PRIMARY_K}"

    if model == "DeepSVDD" and variant == "standard":
        return f"SVDD_standard_seed{seed:03d}_K{PRIMARY_K}"

    if model == "DeepSVDD" and variant == "dispersion":
        return f"SVDD_dispersion_seed{seed:03d}_K{PRIMARY_K}"

    raise ValueError(
        f"Unknown model/variant: {model}/{variant}"
    )


def row_normalize(cm):
    cm = np.asarray(
        cm,
        dtype=np.float64,
    )

    row_sums = cm.sum(
        axis=1,
        keepdims=True,
    )

    out = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm),
        where=row_sums != 0,
    )

    return out


def format_cell(count, fraction):
    return (
        f"{int(count)}\n"
        f"({100.0 * float(fraction):.1f}%)"
    )


def load_model_confusion(
    model,
    variant,
):
    run_dir = (
        SOURCE_RUN
        / model_run_name(
            model,
            variant,
        )
    )

    scores_path = (
        run_dir
        / "scores.npz"
    )

    metrics_path = (
        run_dir
        / "metrics.json"
    )

    if not scores_path.exists():
        raise FileNotFoundError(
            scores_path
        )

    if not metrics_path.exists():
        raise FileNotFoundError(
            metrics_path
        )

    with np.load(scores_path) as data:
        healthy_scores = data[
            "healthy_test_scores"
        ].astype(np.float64)

        damage_scores = data[
            "damage_scores"
        ].astype(np.float64)

    metrics = json.loads(
        metrics_path.read_text(
            encoding="utf-8"
        )
    )

    threshold = float(
        metrics["primary"]["threshold"]
    )

    stored_alpha = float(
        metrics["primary"].get(
            "alpha",
            PRIMARY_ALPHA,
        )
    )

    if not np.isclose(
        stored_alpha,
        PRIMARY_ALPHA,
    ):
        raise RuntimeError(
            f"Primary alpha mismatch in {metrics_path}: "
            f"{stored_alpha} != {PRIMARY_ALPHA}"
        )

    y_true = np.concatenate([
        np.zeros(
            len(healthy_scores),
            dtype=np.int64,
        ),
        np.ones(
            len(damage_scores),
            dtype=np.int64,
        ),
    ])

    scores = np.concatenate([
        healthy_scores,
        damage_scores,
    ])

    y_pred = (
        scores > threshold
    ).astype(np.int64)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    return cm, threshold


def configure_style():
    plt.rcParams.update({
        "font.size": 15,
        "axes.titlesize": 18,
        "axes.labelsize": 17,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
    })


def draw_matrix(
    ax,
    cm,
    title,
    panel_label=None,
    annotation_fontsize=20,
):
    norm = row_normalize(
        cm
    )

    ax.imshow(
        norm,
        cmap=PASTEL_BLUES,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )

    # White cell separators.
    ax.set_xticks(
        np.arange(-0.5, 2, 1),
        minor=True,
    )
    ax.set_yticks(
        np.arange(-0.5, 2, 1),
        minor=True,
    )

    ax.grid(
        which="minor",
        color=GRID_COLOR,
        linestyle="-",
        linewidth=2.4,
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False,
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
            "Damage",
        ],
    )

    ax.set_xlabel(
        "Predicted class"
    )

    ax.set_ylabel(
        "True class"
    )

    if panel_label is None:
        ax.set_title(
            title,
            pad=12,
        )
    else:
        ax.set_title(
            f"({panel_label}) {title}",
            pad=12,
        )

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                format_cell(
                    cm[i, j],
                    norm[i, j],
                ),
                ha="center",
                va="center",
                fontsize=annotation_fontsize,
                fontweight="bold",
                color=TEXT_COLOR,
            )

    return norm


def save_figure_pair(
    fig,
    stem,
):
    RESULTS_FIGURES.mkdir(
        parents=True,
        exist_ok=True,
    )

    MANUSCRIPT_FIGURES.mkdir(
        parents=True,
        exist_ok=True,
    )

    pdf_path = (
        RESULTS_FIGURES
        / f"{stem}.pdf"
    )

    png_path = (
        RESULTS_FIGURES
        / f"{stem}.png"
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    shutil.copy2(
        pdf_path,
        MANUSCRIPT_FIGURES
        / pdf_path.name,
    )

    shutil.copy2(
        png_path,
        MANUSCRIPT_FIGURES
        / png_path.name,
    )

    return pdf_path, png_path


def generate_individual_figures(
    confusion_data,
):
    outputs = []

    for (
        model,
        variant,
        label,
        short,
    ) in MODELS:

        cm = confusion_data[
            (model, variant)
        ]["cm"]

        fig, ax = plt.subplots(
            figsize=(5.6, 5.1)
        )

        draw_matrix(
            ax,
            cm,
            title=label,
            panel_label=None,
            annotation_fontsize=23,
        )

        fig.text(
            0.5,
            0.015,
            (
                "Cell text: count and "
                "row-normalized percentage"
            ),
            ha="center",
            fontsize=11,
            color="#555555",
        )

        stem = (
            f"confusion_matrix_seed042_{short}"
        )

        outputs.extend(
            save_figure_pair(
                fig,
                stem,
            )
        )

    return outputs


def generate_composite_figure(
    confusion_data,
):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.8, 10.2),
    )

    panel_labels = (
        "a",
        "b",
        "c",
        "d",
    )

    for (
        ax,
        (
            model,
            variant,
            label,
            short,
        ),
        panel,
    ) in zip(
        axes.flat,
        MODELS,
        panel_labels,
    ):

        cm = confusion_data[
            (model, variant)
        ]["cm"]

        draw_matrix(
            ax,
            cm,
            title=label,
            panel_label=panel,
            annotation_fontsize=20,
        )

    fig.suptitle(
        (
            "Confusion matrices at the "
            "predefined healthy-only operating point "
            r"($\alpha=0.05$, seed 42)"
        ),
        fontsize=19,
        y=0.995,
    )

    fig.text(
        0.5,
        0.015,
        (
            "Cell text reports absolute count and "
            "percentage normalized by the corresponding true class."
        ),
        ha="center",
        fontsize=12,
        color="#555555",
    )

    fig.subplots_adjust(
        wspace=0.25,
        hspace=0.30,
        top=0.92,
        bottom=0.07,
    )

    return save_figure_pair(
        fig,
        "confusion_matrices_seed042_all_models",
    )


def main():
    configure_style()

    print("=" * 96)
    print(
        "CONFUSION MATRICES — ALL PRIMARY MODELS"
    )
    print("=" * 96)
    print(
        f"Seed: {REPRESENTATIVE_SEED}"
    )
    print(
        f"K: {PRIMARY_K}"
    )
    print(
        f"Healthy-only alpha: {PRIMARY_ALPHA}"
    )
    print(
        "No model retraining."
    )
    print(
        "Color intensity is normalized within each true class."
    )
    print("=" * 96)

    confusion_data = {}

    for (
        model,
        variant,
        label,
        short,
    ) in MODELS:

        cm, threshold = (
            load_model_confusion(
                model,
                variant,
            )
        )

        confusion_data[
            (model, variant)
        ] = {
            "cm": cm,
            "threshold": threshold,
        }

        norm = row_normalize(
            cm
        )

        print()
        print(label)
        print(
            "CM:"
        )
        print(cm)

        print(
            "Row-normalized:"
        )
        print(
            np.round(
                100.0 * norm,
                2,
            )
        )

    individual = (
        generate_individual_figures(
            confusion_data
        )
    )

    composite = (
        generate_composite_figure(
            confusion_data
        )
    )

    print()
    print("=" * 96)
    print(
        "FIGURES GENERATED"
    )
    print("=" * 96)

    for path in (
        individual
        + list(composite)
    ):
        print(
            " -",
            path,
        )

    print()
    print(
        "The same files were copied to:"
    )
    print(
        MANUSCRIPT_FIGURES
    )


if __name__ == "__main__":
    main()
