"""Generate 300-DPI IEEE publication figures (PNG + PDF) for paper/figures/.

Produces:
  1. fig_convergence.png / .pdf      - Evolutionary fitness & travel-time convergence curve
  2. fig_runtime_scaling.png / .pdf  - Wall-clock runtime & solution quality scaling (N=100..1000)
  3. fig_transfer_ablation.png / .pdf - Asymmetric Cairo-evolved vs. Euclidean-evolved transfer bar chart
  4. fig_cairo_clusters.png / .pdf   - Spatial cluster & route visualization across Greater Cairo & Giza

Usage:
    python -m src.experiments.plot_figures
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_pipeline.cairo_osrm_generator import NILE_LONGITUDE_DIVIDER
from src.data_pipeline.instance_schema import ensure_project_directories, load_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _configure_ieee_style() -> None:
    """Configure crisp IEEE two-column publication matplotlib defaults."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "lines.linewidth": 1.8,
            "lines.markersize": 5.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
        }
    )


def _save_fig(fig: plt.Figure, figures_dir: Path, stem: str) -> None:
    png_path = figures_dir / f"{stem}.png"
    pdf_path = figures_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    logger.info("Saved figure: %s (.png & .pdf)", stem)


def plot_convergence(processed_dir: Path, figures_dir: Path) -> None:
    """Plot evolutionary fitness convergence (best & population mean) across generations."""
    hist_path = processed_dir / "evolution_history_cairo_osrm.json"
    if not hist_path.exists():
        logger.warning("Missing %s; skipping convergence figure.", hist_path)
        return

    with hist_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    hist = data["history"]
    gens = [h["generation"] for h in hist]
    best_fit = [h["best_fitness"] / 1000.0 for h in hist]
    mean_fit = [h["mean_fitness"] / 1000.0 for h in hist]
    worst_fit = [h["worst_fitness"] / 1000.0 for h in hist]

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.fill_between(gens, best_fit, worst_fit, color="#4C72B0", alpha=0.14, label="Population Range (Min–Max)")
    ax.plot(gens, mean_fit, linestyle="--", marker="s", color="#DD8452", label="Population Mean Fitness")
    ax.plot(gens, best_fit, linestyle="-", marker="o", color="#1F4E79", linewidth=2.2, label="Elite Best Fitness")

    ax.set_title("LLM-Driven Evolutionary Convergence on Greater Cairo–OSRM")
    ax.set_xlabel("Evolutionary Generation")
    ax.set_ylabel("Validation Fitness Score ($\\times 10^3$)")
    ax.set_xticks(gens)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right")

    _save_fig(fig, figures_dir, "fig_convergence")


def plot_scaling(df: pd.DataFrame, figures_dir: Path) -> None:
    """Plot side-by-side Cairo-OSRM runtime scaling & travel-time scaling across N=100..1000."""
    df_cairo = df[df["domain"] == "cairo_osrm"]
    scales = sorted(df_cairo["scale"].unique())

    methods = [
        ("Monolithic_OR-Tools", "Monolithic OR-Tools", "#C44E52", "^", "--"),
        ("Monolithic_PyVRP_HGS", "Monolithic PyVRP (HGS)", "#8172B3", "P", "--"),
        ("Random_Partition", "Random + OR-Tools", "#8C8C8C", "x", ":"),
        ("KMeans_Spatial", "K-Means Spatial", "#DD8452", "s", "-."),
        ("Temporal_Greedy", "Temporal-Greedy", "#55A868", "D", "-."),
        ("Ours_LLM_Asymmetric", "Ours (ABSM + OR-Tools)", "#1F4E79", "o", "-"),
        ("Ours_ABSM_PyVRP", "Ours (ABSM + PyVRP)", "#17BECF", "*", "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2))

    for m_key, label, color, marker, ls in methods:
        sub = df_cairo[df_cairo["method_name"] == m_key]
        if sub.empty:
            continue
        grp = sub.groupby("scale")
        x = [s for s in scales if s in grp.groups]
        y_time = [float(grp.get_group(s)["total_travel_time"].mean()) / 1000.0 for s in x]
        y_rt = [float(grp.get_group(s)["runtime_sec"].mean()) for s in x]
        lw = 2.2 if m_key in ("Ours_LLM_Asymmetric", "Ours_ABSM_PyVRP") else 1.5

        ax1.plot(x, y_time, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw)
        ax2.plot(x, y_rt, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw)

    ax1.set_title("(a) Total Asymmetric Travel Time vs. Scale")
    ax1.set_xlabel("Number of Customer Orders ($N$)")
    ax1.set_ylabel("Total Travel Time ($\\times 10^3$ s)")
    ax1.set_xticks(scales)

    ax2.set_title("(b) Wall-Clock Solver Runtime vs. Scale")
    ax2.set_xlabel("Number of Customer Orders ($N$)")
    ax2.set_ylabel("Wall-Clock Runtime (s)")
    ax2.set_xticks(scales)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.17),
        frameon=True,
        facecolor="white",
        fontsize=7.6,
    )
    fig.tight_layout()
    _save_fig(fig, figures_dir, "fig_runtime_scaling")


def plot_transfer_ablation(df: pd.DataFrame, figures_dir: Path) -> None:
    """Plot cross-domain transfer bar chart: Euclidean-evolved vs Cairo-evolved on Cairo-OSRM."""
    df_cairo = df[df["domain"] == "cairo_osrm"]
    scales = sorted(df_cairo["scale"].unique())

    euc_vals: list[float] = []
    cairo_vals: list[float] = []
    valid_scales: list[int] = []

    for s in scales:
        sub = df_cairo[df_cairo["scale"] == s]
        euc_df = sub[sub["method_name"] == "LLM_Euclidean_Transfer"]
        ours_df = sub[sub["method_name"] == "Ours_LLM_Asymmetric"]
        if not euc_df.empty and not ours_df.empty:
            valid_scales.append(s)
            euc_vals.append(float(euc_df["total_travel_time"].mean()) / 1000.0)
            cairo_vals.append(float(ours_df["total_travel_time"].mean()) / 1000.0)

    if not valid_scales:
        logger.warning("Transfer ablation data missing; skipping transfer bar chart.")
        return

    x = np.arange(len(valid_scales))
    width = 0.36

    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    bars_euc = ax.bar(
        x - width / 2,
        euc_vals,
        width,
        label="Evolved on Euclidean $(X, Y)$",
        color="#DD8452",
        edgecolor="black",
        linewidth=0.6,
    )
    bars_cairo = ax.bar(
        x + width / 2,
        cairo_vals,
        width,
        label="Evolved on Cairo–OSRM Asymmetric",
        color="#1F4E79",
        edgecolor="black",
        linewidth=0.6,
    )

    for idx, (b_e, b_c) in enumerate(zip(bars_euc, bars_cairo)):
        red = ((euc_vals[idx] - cairo_vals[idx]) / max(euc_vals[idx], 1e-6)) * 100.0
        top_y = max(b_e.get_height(), b_c.get_height())
        ax.text(
            x[idx],
            top_y * 1.025,
            f"{red:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#1F4E79",
        )

    ax.set_title("Cross-Domain Transfer Ablation on Cairo–OSRM Instances")
    ax.set_xlabel("Instance Scale ($N$ Customer Orders)")
    ax.set_ylabel("Mean Total Travel Time ($\\times 10^3$ s)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in valid_scales])
    ax.set_ylim(0, max(max(euc_vals), max(cairo_vals)) * 1.16)
    ax.legend(frameon=True, facecolor="white", loc="upper left")

    _save_fig(fig, figures_dir, "fig_transfer_ablation")


def plot_cairo_spatial_clusters(processed_dir: Path, figures_dir: Path) -> None:
    """Visualize Greater Cairo & Giza asymmetric cluster decomposition & sample routes."""
    viz_path = processed_dir / "sample_cairo_clusters.json"
    if not viz_path.exists():
        logger.warning("Missing %s; skipping spatial cluster map.", viz_path)
        return

    with viz_path.open("r", encoding="utf-8") as handle:
        viz = json.load(handle)

    coords = np.asarray(viz["coords"], dtype=np.float64)
    clusters: list[list[int]] = viz["clusters"]
    routes: list[list[int]] = viz["routes"]

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    palette = sns.color_palette("tab10", n_colors=max(10, len(clusters)))

    # Approximate Nile River north-south spine divider for geographic orientation
    lat_min, lat_max = float(np.min(coords[:, 0])) - 0.015, float(np.max(coords[:, 0])) + 0.015
    nile_lats = np.linspace(lat_min, lat_max, 50)
    nile_lons = NILE_LONGITUDE_DIVIDER + 0.008 * np.sin((nile_lats - 30.0) * 18.0)
    ax.plot(nile_lons, nile_lats, color="#6BAED6", linewidth=3.2, alpha=0.55, label="Nile River Corridor")

    # Draw subtle directed routes inside clusters
    for r_idx, route in enumerate(routes):
        pts = coords[route]
        ax.plot(pts[:, 1], pts[:, 0], color="#444444", alpha=0.22, linewidth=0.8, zorder=2)

    # Scatter customers colored by evolved asymmetric cluster
    for c_idx, cluster in enumerate(clusters):
        c_pts = coords[cluster]
        ax.scatter(
            c_pts[:, 1],
            c_pts[:, 0],
            s=22,
            color=palette[c_idx % len(palette)],
            edgecolor="white",
            linewidth=0.35,
            alpha=0.92,
            zorder=3,
            label=f"Cluster {c_idx + 1} (n={len(cluster)})" if c_idx < 6 else None,
        )

    # Highlight central logistics depot
    ax.scatter(
        [coords[0, 1]],
        [coords[0, 0]],
        s=110,
        marker="*",
        color="#D62728",
        edgecolor="black",
        linewidth=0.8,
        zorder=5,
        label="Central Depot",
    )

    # Annotate key Greater Cairo landmarks
    landmarks = [
        ("6th of October", 30.943, 29.972),
        ("Mohandessin / Dokki", 31.195, 30.068),
        ("Downtown", 31.240, 30.046),
        ("Nasr City", 31.366, 30.062),
        ("Maadi", 31.262, 29.950),
        ("New Cairo / Ring Rd", 31.425, 30.018),
    ]
    for name, lon, lat in landmarks:
        ax.annotate(
            name,
            xy=(lon, lat),
            fontsize=7,
            fontweight="bold",
            color="#222222",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.72, "edgecolor": "none"},
            ha="center",
        )

    ax.set_title(
        f"Evolved Asymmetric Decomposition on Greater Cairo\n"
        f"({viz['instance_id']}, {len(clusters)} Clusters, {viz['num_vehicles']} Vehicles)",
        fontsize=9.2,
        pad=6,
    )
    ax.set_xlabel("Longitude ($^\\circ$E)")
    ax.set_ylabel("Latitude ($^\\circ$N)")
    ax.legend(loc="lower left", fontsize=7, ncol=2, frameon=True, facecolor="white", framealpha=0.9)

    _save_fig(fig, figures_dir, "fig_cairo_clusters")


def main() -> None:
    _configure_ieee_style()
    settings = load_settings()
    dirs = ensure_project_directories(settings)
    processed_dir = dirs["processed_dir"]
    figures_dir = dirs["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    results_path = processed_dir / "benchmark_results.json"
    if not results_path.exists():
        raise FileNotFoundError(
            f"Benchmark results not found at {results_path}. Run `python -m src.experiments.run_benchmarks` first."
        )

    with results_path.open("r", encoding="utf-8") as handle:
        df = pd.DataFrame(json.load(handle)["records"])

    plot_convergence(processed_dir, figures_dir)
    plot_scaling(df, figures_dir)
    plot_transfer_ablation(df, figures_dir)
    plot_cairo_spatial_clusters(processed_dir, figures_dir)
    logger.info("All 300-DPI IEEE figures generated in %s", figures_dir)


if __name__ == "__main__":
    main()
