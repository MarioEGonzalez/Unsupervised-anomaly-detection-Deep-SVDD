
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

PROJECT_ROOT = Path(
    r"C:\Users\Usuario\Documents\3. Unsupervised Structural Damage Detection"
)

LATENT_FILE = (
    PROJECT_ROOT
    / "04_runs"
    / "latent_analysis_v1"
    / "latent_embeddings_seed042.npz"
)

RESULTS_FIGURES = PROJECT_ROOT / "05_results" / "figures"
RESULTS_TABLES = PROJECT_ROOT / "05_results" / "tables"
MANUSCRIPT_FIGURES = PROJECT_ROOT / "06_manuscript" / "figures"

DIMS_2D = (53, 20)
DIMS_3D = (54, 53, 20)

HEALTHY_COLOR = "#143BFF"
DAMAGE_COLOR = "#D90000"
HEALTHY_EDGE = "#111111"
DAMAGE_EDGE = "#6B0000"
GRID_COLOR = "#B5B5B5"
BACKGROUND = "#F4F4F4"

SIZE_DAMAGE_2D = 56
SIZE_HEALTHY_2D = 64

SIZE_DAMAGE_3D = 56
SIZE_HEALTHY_HALO_3D = 94
SIZE_HEALTHY_3D = 68

ALPHA_DAMAGE = 0.82


def output_names():
    return [
        "deep_svdd_latent_2d_seed042.pdf",
        "deep_svdd_latent_2d_seed042.png",
        "deep_svdd_latent_3d_seed042.pdf",
        "deep_svdd_latent_3d_seed042.png",
        "latent_geometry_selected_seed042.csv",
    ]


def configure_style():
    plt.rcParams.update({
        "font.size": 16,
        "axes.titlesize": 18,
        "axes.labelsize": 18,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
    })


def load_latent():
    if not LATENT_FILE.exists():
        raise FileNotFoundError(
            f"No existe:\n{LATENT_FILE}\n\n"
            "Primero ejecuta 10_generate_latent_analysis.py"
        )

    with np.load(LATENT_FILE) as data:
        healthy = data["healthy_test_z"].astype(np.float64)
        damage = data["damage_z"].astype(np.float64)
        center = data["fixed_center"].astype(np.float64)

    return healthy, damage, center


def geometry_metrics(healthy, damage, center, label):
    healthy = np.asarray(healthy, dtype=np.float64)
    damage = np.asarray(damage, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64).reshape(-1)

    healthy_centroid = healthy.mean(axis=0)
    damage_centroid = damage.mean(axis=0)

    hdist = np.linalg.norm(
        healthy - center[None, :],
        axis=1,
    )
    ddist = np.linalg.norm(
        damage - center[None, :],
        axis=1,
    )

    X = np.vstack([healthy, damage])
    y = np.concatenate([
        np.zeros(len(healthy), dtype=int),
        np.ones(len(damage), dtype=int),
    ])

    mean_h = float(hdist.mean())
    mean_d = float(ddist.mean())

    return {
        "space": label,
        "dimension": int(healthy.shape[1]),
        "centroid_distance": float(
            np.linalg.norm(
                healthy_centroid
                - damage_centroid
            )
        ),
        "mean_distance_to_fixed_center_healthy": mean_h,
        "mean_distance_to_fixed_center_damaged": mean_d,
        "mean_radial_distance_ratio_damage_to_healthy": (
            mean_d / mean_h
            if mean_h > 0
            else np.nan
        ),
        "median_distance_to_fixed_center_healthy": float(
            np.median(hdist)
        ),
        "median_distance_to_fixed_center_damaged": float(
            np.median(ddist)
        ),
        "silhouette_score": float(
            silhouette_score(X, y)
        ),
        "davies_bouldin_score": float(
            davies_bouldin_score(X, y)
        ),
        "calinski_harabasz_score": float(
            calinski_harabasz_score(X, y)
        ),
    }


def save_pair(fig, stem):
    RESULTS_FIGURES.mkdir(
        parents=True,
        exist_ok=True,
    )
    MANUSCRIPT_FIGURES.mkdir(
        parents=True,
        exist_ok=True,
    )

    pdf = RESULTS_FIGURES / f"{stem}.pdf"
    png = RESULTS_FIGURES / f"{stem}.png"

    fig.savefig(
        pdf,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        png,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    shutil.copy2(
        pdf,
        MANUSCRIPT_FIGURES / pdf.name,
    )
    shutil.copy2(
        png,
        MANUSCRIPT_FIGURES / png.name,
    )

    return pdf, png


def plot_2d(healthy, damage):
    x1, x2 = DIMS_2D

    fig, ax = plt.subplots(
        figsize=(8.8, 7.1)
    )

    ax.set_facecolor(BACKGROUND)

    ax.scatter(
        damage[:, x1],
        damage[:, x2],
        s=SIZE_DAMAGE_2D,
        c=DAMAGE_COLOR,
        edgecolors=DAMAGE_EDGE,
        linewidths=0.35,
        alpha=ALPHA_DAMAGE,
        label=f"Damaged (n={len(damage)})",
        zorder=1,
    )

    ax.scatter(
        healthy[:, x1],
        healthy[:, x2],
        s=SIZE_HEALTHY_2D,
        c=HEALTHY_COLOR,
        edgecolors=HEALTHY_EDGE,
        linewidths=0.75,
        alpha=1.0,
        label=f"Healthy test (n={len(healthy)})",
        zorder=20,
    )

    ax.set_xlabel(r"$z_{53}$")
    ax.set_ylabel(r"$z_{20}$")

    ax.grid(
        True,
        color=GRID_COLOR,
        alpha=0.75,
        linewidth=0.8,
    )

    handles, labels = (
        ax.get_legend_handles_labels()
    )

    handles = [handles[1], handles[0]]
    labels = [labels[1], labels[0]]

    legend = ax.legend(
        handles,
        labels,
        loc="upper right",
        frameon=True,
        fancybox=True,
        framealpha=0.96,
    )

    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#BBBBBB")

    return save_pair(
        fig,
        "deep_svdd_latent_2d_seed042",
    )


def create_3d_axes(fig):
    try:
        ax = fig.add_subplot(
            111,
            projection="3d",
            computed_zorder=False,
        )
    except TypeError:
        ax = fig.add_subplot(
            111,
            projection="3d",
        )
        if hasattr(ax, "computed_zorder"):
            ax.computed_zorder = False

    return ax


def style_3d_axes(ax):
    try:
        pane = (
            0.95,
            0.95,
            0.95,
            1.0,
        )

        ax.xaxis.pane.set_facecolor(pane)
        ax.yaxis.pane.set_facecolor(pane)
        ax.zaxis.pane.set_facecolor(pane)

        ax.xaxis.pane.set_edgecolor("#D0D0D0")
        ax.yaxis.pane.set_edgecolor("#D0D0D0")
        ax.zaxis.pane.set_edgecolor("#D0D0D0")

    except Exception:
        pass

    try:
        for axis in (
            ax.xaxis,
            ax.yaxis,
            ax.zaxis,
        ):
            axis._axinfo["grid"]["color"] = GRID_COLOR
            axis._axinfo["grid"]["linewidth"] = 0.75
    except Exception:
        pass


def plot_3d(healthy, damage):
    x1, x2, x3 = DIMS_3D

    fig = plt.figure(
        figsize=(9.8, 8.8)
    )

    ax = create_3d_axes(fig)
    style_3d_axes(ax)

    ax.scatter(
        damage[:, x1],
        damage[:, x2],
        damage[:, x3],
        s=SIZE_DAMAGE_3D,
        c=DAMAGE_COLOR,
        edgecolors=DAMAGE_EDGE,
        linewidths=0.30,
        alpha=ALPHA_DAMAGE,
        depthshade=False,
        zorder=1,
        label=f"Damaged (n={len(damage)})",
    )

    ax.scatter(
        healthy[:, x1],
        healthy[:, x2],
        healthy[:, x3],
        s=SIZE_HEALTHY_HALO_3D,
        c=HEALTHY_EDGE,
        edgecolors=HEALTHY_EDGE,
        linewidths=0.0,
        alpha=1.0,
        depthshade=False,
        zorder=19,
    )

    ax.scatter(
        healthy[:, x1],
        healthy[:, x2],
        healthy[:, x3],
        s=SIZE_HEALTHY_3D,
        c=HEALTHY_COLOR,
        edgecolors=HEALTHY_EDGE,
        linewidths=0.65,
        alpha=1.0,
        depthshade=False,
        zorder=20,
        label=f"Healthy test (n={len(healthy)})",
    )

    ax.set_xlabel(
        r"$z_{54}$",
        labelpad=11,
    )
    ax.set_ylabel(
        r"$z_{53}$",
        labelpad=11,
    )
    ax.set_zlabel(
        r"$z_{20}$",
        labelpad=11,
    )

    # Same view as the selected candidate.
    ax.view_init(
        elev=30,
        azim=105,
    )

    handles, labels = (
        ax.get_legend_handles_labels()
    )

    handles = [handles[-1], handles[0]]
    labels = [labels[-1], labels[0]]

    legend = ax.legend(
        handles,
        labels,
        loc="upper left",
        frameon=True,
        fancybox=True,
        framealpha=0.96,
    )

    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#BBBBBB")

    return save_pair(
        fig,
        "deep_svdd_latent_3d_seed042",
    )


def build_geometry_table(
    healthy,
    damage,
    center,
):
    full64 = geometry_metrics(
        healthy,
        damage,
        center,
        "Latent 64D",
    )

    h2 = healthy[:, DIMS_2D]
    d2 = damage[:, DIMS_2D]
    c2 = center[list(DIMS_2D)]

    selected2 = geometry_metrics(
        h2,
        d2,
        c2,
        "Selected 2D: z53-z20",
    )

    h3 = healthy[:, DIMS_3D]
    d3 = damage[:, DIMS_3D]
    c3 = center[list(DIMS_3D)]

    selected3 = geometry_metrics(
        h3,
        d3,
        c3,
        "Selected 3D: z54-z53-z20",
    )

    return pd.DataFrame([
        full64,
        selected2,
        selected3,
    ])


def main():
    configure_style()

    healthy, damage, center = (
        load_latent()
    )

    print("=" * 90)
    print("FINAL SELECTED LATENT-SPACE FIGURES")
    print("=" * 90)
    print("2D coordinates : z53, z20")
    print("3D coordinates : z54, z53, z20")
    print("No model retraining.")
    print("No damaged data are used to modify the detector.")
    print("=" * 90)

    pdf2, png2 = plot_2d(
        healthy,
        damage,
    )

    pdf3, png3 = plot_3d(
        healthy,
        damage,
    )

    df = build_geometry_table(
        healthy,
        damage,
        center,
    )

    RESULTS_TABLES.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        RESULTS_TABLES
        / "latent_geometry_selected_seed042.csv"
    )

    df.to_csv(
        csv_path,
        index=False,
    )

    print()
    print(df.to_string(index=False))

    print()
    print("Generated:")
    print(" -", pdf2)
    print(" -", png2)
    print(" -", pdf3)
    print(" -", png3)
    print(" -", csv_path)

    print()
    print(
        "Figures copied also to:"
    )
    print(
        MANUSCRIPT_FIGURES
    )


if __name__ == "__main__":
    main()
