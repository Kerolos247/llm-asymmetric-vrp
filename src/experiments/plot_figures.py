"""Generate 300-DPI IEEE publication figures (PNG + PDF) for paper/figures/.

Produces:
  1. fig_convergence.png / .pdf      - 12-generation pure live evolutionary convergence curve
  2. fig_runtime_scaling.png / .pdf  - (a) Optimality gap (%) vs. Monolithic PyVRP across n=100..1000
                                       (b) Multi-thread wall-clock scaling (W in {1, 4, 8, 16}) at n=1000
  3. fig_transfer_ablation.png / .pdf - Cross-domain Cairo-evolved vs. Euclidean-evolved bar chart
  4. fig_cairo_clusters.png / .pdf   - Spatial cluster & route map across Greater Cairo (all clusters + exact Nile divider)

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
            "axes.titlesize": 9.8,
            "axes.labelsize": 9,
            "legend.fontsize": 7.6,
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
    """Plot 12-generation multi-seed (Mean +/- SD) live evolutionary convergence + ReEvo baseline."""
    seed_files = [
        processed_dir / f"evolution_history_cairo_seed{sd}.json"
        for sd in (42, 102, 202)
    ]
    reevo_path = processed_dir / "evolution_history_cairo_reevo_baseline.json"

    if all(p.exists() for p in seed_files):
        seed_datas = [json.loads(p.read_text(encoding="utf-8")) for p in seed_files]
        gens = [h["generation"] for h in seed_datas[0]["history"]]
        elite_mat = np.array(
            [[h["best_fitness"] / 1000.0 for h in d["history"]] for d in seed_datas],
            dtype=np.float64,
        )
        pop_mean_mat = np.array(
            [[h["mean_fitness"] / 1000.0 for h in d["history"]] for d in seed_datas],
            dtype=np.float64,
        )
        elite_mean = elite_mat.mean(axis=0)
        elite_sd = elite_mat.std(axis=0, ddof=1)
        pop_mean = pop_mean_mat.mean(axis=0)
        pop_sd = pop_mean_mat.std(axis=0, ddof=1)

        # Best overall seed trajectory (seed=102)
        best_idx = int(np.argmin([d["winner"]["fitness"] for d in seed_datas]))
        best_data = seed_datas[best_idx]
        best_curve = elite_mat[best_idx]

        fig, ax = plt.subplots(figsize=(5.4, 3.35))
        # Population Mean +/- SD band
        ax.fill_between(
            gens,
            pop_mean - pop_sd,
            pop_mean + pop_sd,
            color="#DD8452",
            alpha=0.14,
        )
        ax.plot(
            gens,
            pop_mean,
            linestyle="--",
            marker="s",
            markersize=4.5,
            color="#DD8452",
            linewidth=1.5,
            label="Ours Pop. Mean (3-Seed Mean ± SD)",
        )
        # Elite Best +/- SD band across 3 seeds
        ax.fill_between(
            gens,
            elite_mean - elite_sd,
            elite_mean + elite_sd,
            color="#1F4E79",
            alpha=0.20,
            label="Ours Elite ± 1 SD (3 Live Seeds)",
        )
        ax.plot(
            gens,
            elite_mean,
            linestyle="-",
            marker="o",
            markersize=4.8,
            color="#1F4E79",
            linewidth=2.1,
            label="Ours Elite Mean (OR Diagnostics)",
        )
        ax.plot(
            gens,
            best_curve,
            linestyle=":",
            marker="^",
            markersize=4.2,
            color="#17BECF",
            linewidth=1.7,
            label=f"Best Seed (Seed {best_data.get('seed', 102)}: ADSM)",
        )

        # Overlay ReEvo-style (scalar-only reflection, no OR diagnostics) baseline
        if reevo_path.exists():
            reevo_data = json.loads(reevo_path.read_text(encoding="utf-8"))
            reevo_best = [h["best_fitness"] / 1000.0 for h in reevo_data["history"]]
            ax.plot(
                gens,
                reevo_best,
                linestyle="-.",
                marker="D",
                markersize=4.2,
                color="#C44E52",
                linewidth=1.7,
                label="ReEvo-Style Elite (No OR Diagnostics)",
            )

        # Gen-0 Symmetric PAM baseline reference line
        pam_vals = []
        for d in seed_datas:
            for ind in d["history"][0]["individuals"]:
                if ind["name"] == "seed_symmetric_pam":
                    pam_vals.append(ind["fitness"] / 1000.0)
        if pam_vals:
            pam_ref = float(np.mean(pam_vals))
            ax.axhline(
                pam_ref,
                color="#555555",
                linestyle=":",
                linewidth=1.1,
                label=f"Gen-0 Symmetric PAM ({pam_ref:.1f}k)",
            )

        win_gen = int(best_data["winner"]["generation"])
        win_val = float(best_data["winner"]["fitness"]) / 1000.0
        y_top = float(np.max(pop_mean + pop_sd))
        y_bot = min(win_val, float(np.min(elite_mean - elite_sd)))
        span = y_top - y_bot

        ax.annotate(
            f"ADSM Winner (Gen {win_gen}): {win_val:.1f}k",
            xy=(win_gen, win_val),
            xytext=(max(0.4, win_gen - 4.1), win_val + span * 0.25),
            arrowprops={"arrowstyle": "->", "color": "#1F4E79", "lw": 1.1},
            fontsize=7.3,
            fontweight="bold",
            color="#1F4E79",
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "white",
                "alpha": 0.90,
                "edgecolor": "#1F4E79",
                "lw": 0.6,
            },
        )

        ax.set_title("Multi-Seed Live Evolution (3 Seeds, $n \\in \\{100..600\\}$) vs. ReEvo")
        ax.set_xlabel("Evolutionary Generation ($g$)")
        ax.set_ylabel("Validation Fitness Score ($\\times 10^3$)")
        ax.set_xticks(gens)
        ax.set_ylim(y_bot - span * 0.08, y_top + span * 0.08)
        ax.legend(frameon=True, facecolor="white", framealpha=0.93, loc="upper right", fontsize=6.7)
        _save_fig(fig, figures_dir, "fig_convergence")
        return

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

    fig, ax = plt.subplots(figsize=(5.3, 3.2))
    ax.fill_between(gens, best_fit, worst_fit, color="#4C72B0", alpha=0.13, label="Valid Population Range (Min–Max)")
    ax.plot(gens, mean_fit, linestyle="--", marker="s", color="#DD8452", label="Population Mean Fitness")
    ax.plot(gens, best_fit, linestyle="-", marker="o", color="#1F4E79", linewidth=2.2, label="Elite Best Fitness")
    ax.set_title("Pure Live 12-Generation Evolutionary Convergence (Cairo–OSRM)")
    ax.set_xlabel("Evolutionary Generation ($g$)")
    ax.set_ylabel("Validation Fitness Score ($\\times 10^3$)")
    ax.set_xticks(gens)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right")
    _save_fig(fig, figures_dir, "fig_convergence")


def plot_scaling(df: pd.DataFrame, processed_dir: Path, figures_dir: Path) -> None:
    """Plot (a) Optimality gap (%) vs. Monolithic PyVRP (EqWall) and (b) Multi-thread scaling at n=1000."""
    df_cairo = df[df["domain"] == "cairo_osrm"]
    scales = sorted(df_cairo["scale"].unique())

    # Reference Monolithic PyVRP (EqWall) mean travel time per scale
    ref_by_scale = (
        df_cairo[df_cairo["method_name"] == "Monolithic_PyVRP_HGS"]
        .groupby("scale")["total_travel_time"]
        .mean()
        .to_dict()
    )

    methods = [
        ("Monolithic_OR-Tools", "Mono. OR-Tools (EqWall)", "#C44E52", "^", "--"),
        ("Monolithic_OR-Tools_EqualCPU", "Mono. OR-Tools (EqCPU)", "#E377C2", "v", ":"),
        ("KMeans_Spatial", "K-Means Spatial + OR", "#DD8452", "s", "-."),
        ("Temporal_Greedy", "Temporal-Greedy + OR", "#55A868", "D", "-."),
        ("Symmetric_PAM", "Symmetric PAM + OR", "#8172B3", "P", "--"),
        ("Ours_LLM_Asymmetric", "Ours (ADSM + OR)", "#1F4E79", "o", "-"),
        ("Ours_ABSM_PyVRP", "Ours (ADSM + PyVRP)", "#17BECF", "*", "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.35))

    for m_key, label, color, marker, ls in methods:
        sub = df_cairo[df_cairo["method_name"] == m_key]
        if sub.empty:
            continue
        grp = sub.groupby("scale")
        x = [s for s in scales if s in grp.groups and s in ref_by_scale]
        y_gap = [
            (float(grp.get_group(s)["total_travel_time"].mean()) - ref_by_scale[s]) / ref_by_scale[s] * 100.0
            for s in x
        ]
        lw = 2.2 if m_key in ("Ours_LLM_Asymmetric", "Ours_ABSM_PyVRP") else 1.5
        ax1.plot(x, y_gap, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw)

    ax1.axhline(0.0, color="#444444", linestyle=":", linewidth=1.1, label="Mono. PyVRP (EqWall, 0%)")
    ax1.set_title("(a) Gap vs. Monolithic PyVRP (EqWall)")
    ax1.set_xlabel("Number of Customer Orders ($n$)")
    ax1.set_ylabel("Travel-Time Gap vs. PyVRP (%)")
    ax1.set_xticks(scales)
    ax1.set_ylim(-1.5, 34.5)
    ax1.legend(loc="upper left", fontsize=6.2, ncol=2, frameon=True, facecolor="white", framealpha=0.92, columnspacing=0.8)

    # Panel (b): Multi-thread parallel scaling at n=1000 from ablation_results.json (fallback to wall-clock curve)
    ab_path = processed_dir / "ablation_results.json"
    plotted_threads = False
    if ab_path.exists():
        ab_data = json.loads(ab_path.read_text(encoding="utf-8"))
        thr_recs = ab_data.get("thread_scaling", [])
        if thr_recs:
            df_thr = pd.DataFrame(thr_recs)
            threads = sorted(df_thr["threads"].unique())
            for b_key, label, color, marker in [
                ("ortools", "Ours (ADSM + OR-Tools)", "#1F4E79", "o"),
                ("pyvrp", "Ours (ADSM + PyVRP)", "#17BECF", "*"),
            ]:
                sub_b = df_thr[df_thr["backend"] == b_key].groupby("threads")["runtime_sec"].mean()
                ys = [float(sub_b.loc[w]) for w in threads if w in sub_b.index]
                ax2.plot(threads, ys, label=label, color=color, marker=marker, linewidth=2.1)
                for w_val, y_val in zip(threads, ys):
                    if w_val == 1:
                        # Separate almost-identical W=1 runtimes cleanly to the right of the steep drop
                        x_txt = 1.65
                        y_txt = y_val + 1.35 if b_key == "ortools" else y_val - 1.55
                        ha = "left"
                    elif w_val == 4:
                        # Keep 7.5s cleanly above the 8.2s PyVRP dashed line and 6.9s cleanly below
                        x_txt = 4.35 if b_key == "ortools" else 4.10
                        y_txt = y_val + 1.75 if b_key == "ortools" else y_val - 2.25
                        ha = "left" if b_key == "ortools" else "center"
                    else:
                        x_txt = w_val
                        y_txt = y_val + 1.35 if b_key == "ortools" else max(0.45, y_val - 1.95)
                        ha = "center"
                    ax2.annotate(
                        f"{y_val:.1f}s",
                        xy=(w_val, y_val),
                        xytext=(x_txt, y_txt),
                        ha=ha,
                        fontsize=6.8,
                        color=color,
                        fontweight="bold",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.4),
                    )

            mono_pv_1000 = float(
                df_cairo[(df_cairo["scale"] == 1000) & (df_cairo["method_name"] == "Monolithic_PyVRP_HGS")][
                    "runtime_sec"
                ].mean()
            )
            ax2.axhline(
                mono_pv_1000,
                color="#8172B3",
                linestyle="--",
                linewidth=1.4,
                label=f"Mono. PyVRP (1 thread, {mono_pv_1000:.1f}s)",
            )
            ax2.set_title("(b) Parallel Wall-Clock Scaling at $n=1{,}000$")
            ax2.set_xlabel("Parallel Worker Threads ($W$)")
            ax2.set_ylabel("Wall-Clock Runtime (s)")
            ax2.set_xticks(threads)
            ax2.set_ylim(0, max(df_thr["runtime_sec"].max() * 1.12, 26.0))
            ax2.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92)
            plotted_threads = True

    if not plotted_threads:
        for m_key, label, color, marker, ls in methods:
            sub = df_cairo[df_cairo["method_name"] == m_key]
            if sub.empty:
                continue
            grp = sub.groupby("scale")
            x = [s for s in scales if s in grp.groups]
            y_rt = [float(grp.get_group(s)["runtime_sec"].mean()) for s in x]
            ax2.plot(x, y_rt, label=label, color=color, marker=marker, linestyle=ls, linewidth=1.6)
        ax2.set_title("(b) Wall-Clock Solver Runtime vs. Scale")
        ax2.set_xlabel("Number of Customer Orders ($n$)")
        ax2.set_ylabel("Wall-Clock Runtime (s)")
        ax2.set_xticks(scales)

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
        label="Evolved on SINTEF Euclidean",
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
    ax.set_xlabel("Instance Scale ($n$ Customer Orders)")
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

    fig, ax = plt.subplots(figsize=(5.8, 4.35))
    palette_name = "tab10" if len(clusters) <= 10 else "tab20"
    palette = sns.color_palette(palette_name, n_colors=max(10, len(clusters)))

    # Exact model Nile longitude divider (lon = 31.2240 E) matching Section III
    lat_min, lat_max = float(np.min(coords[:, 0])) - 0.015, float(np.max(coords[:, 0])) + 0.015
    ax.axvline(
        NILE_LONGITUDE_DIVIDER,
        color="#2B8CBE",
        linestyle="--",
        linewidth=2.2,
        alpha=0.75,
        label=f"Nile Divider ({NILE_LONGITUDE_DIVIDER:.4f}°E)",
    )

    # Draw subtle directed routes inside clusters
    for route in routes:
        pts = coords[route]
        ax.plot(pts[:, 1], pts[:, 0], color="#444444", alpha=0.20, linewidth=0.75, zorder=2)

    # Scatter ALL customers colored by evolved asymmetric cluster (include EVERY cluster in legend)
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
            label=f"C{c_idx + 1} (n={len(cluster)})",
        )

    # Highlight central logistics depot
    ax.scatter(
        [coords[0, 1]],
        [coords[0, 0]],
        s=115,
        marker="*",
        color="#D62728",
        edgecolor="black",
        linewidth=0.8,
        zorder=5,
        label="Central Depot",
    )

    landmarks = [
        ("6th of October", 30.943, 29.972),
        ("Mohandessin / Dokki", 31.185, 30.072),
        ("Downtown", 31.252, 30.046),
        ("Nasr City", 31.366, 30.062),
        ("Maadi", 31.262, 29.946),
        ("New Cairo / Ring Rd", 31.425, 30.018),
    ]
    for name, lon, lat in landmarks:
        ax.annotate(
            name,
            xy=(lon, lat),
            fontsize=6.8,
            fontweight="bold",
            color="#222222",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.78, "edgecolor": "none"},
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
    ax.set_ylim(lat_min - 0.018, lat_max)
    ax.legend(loc="lower left", fontsize=6.5, ncol=2, frameon=True, facecolor="white", framealpha=0.92)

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
    plot_scaling(df, processed_dir, figures_dir)
    plot_transfer_ablation(df, figures_dir)
    plot_cairo_spatial_clusters(processed_dir, figures_dir)
    logger.info("All 300-DPI IEEE figures generated in %s", figures_dir)


if __name__ == "__main__":
    main()
