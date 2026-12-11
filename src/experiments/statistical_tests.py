"""Paired Wilcoxon signed-rank tests, optimality gap analysis, and LaTeX table exporter.

Reads data/processed/benchmark_results.json and exports publication-ready .tex tables to
paper/tables/:
  - table_cairo_results.tex       (Main Cairo-OSRM multi-scale comparison N=100..1000)
  - table_gh_results.tex          (Standard Gehring-Homberger comparison N=100..1000)
  - table_transfer_ablation.tex   (Cross-domain Euclidean vs. Cairo-OSRM transfer gap)
  - table_wilcoxon_stats.tex      (Paired Wilcoxon signed-rank p-values & Win/Tie/Loss)

Usage:
    python -m src.experiments.statistical_tests
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.data_pipeline.instance_schema import ensure_project_directories, load_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


METHOD_DISPLAY: dict[str, str] = {
    "Monolithic_OR-Tools": "Monolithic OR-Tools",
    "Monolithic_PyVRP_HGS": "Monolithic PyVRP (HGS)",
    "Random_Partition": "Random + OR-Tools",
    "KMeans_Spatial": "K-Means Spatial + OR-Tools",
    "Temporal_Greedy": "Temporal-Greedy + OR-Tools",
    "LLM_Euclidean_Transfer": "LLM-Evolved (Euclidean)",
    "Ours_LLM_Asymmetric": "\\textbf{Ours (ABSM + OR-Tools)}",
    "Ours_ABSM_PyVRP": "\\textbf{Ours (ABSM + PyVRP)}",
}

PRIMARY_METHODS: list[str] = [
    "Monolithic_OR-Tools",
    "Monolithic_PyVRP_HGS",
    "Random_Partition",
    "KMeans_Spatial",
    "Temporal_Greedy",
    "Ours_LLM_Asymmetric",
    "Ours_ABSM_PyVRP",
]


def _fmt_num(val: float, decimals: int = 1) -> str:
    return f"{val:,.{decimals}f}"


def _fmt_math_num(val: float, decimals: int = 1) -> str:
    """Format a number for LaTeX math mode with tight thousands commas ({,})."""
    return f"{val:,.{decimals}f}".replace(",", "{,}")


def _fmt_pval(p: float) -> str:
    if np.isnan(p):
        return "--"
    if p < 0.001:
        return "$<0.001$"
    return f"${p:.4f}$"


def _build_domain_table(df_domain: pd.DataFrame, domain_label: str, unit_label: str) -> str:
    """Build an IEEE booktabs LaTeX table across scales N in {100..1000}."""
    scales = sorted(df_domain["scale"].unique())
    lines: list[str] = [
        "\\begin{table*}[t!]",
        "\\centering",
        f"\\caption{{Multi-scale performance comparison on {domain_label} benchmarks ($N \\in \\{{100, 200, 400, 600, 1000\\}}$). "
        f"Travel time ({unit_label}), fleet size (Veh.), wall-clock runtime (s), and gap vs. best feasible method (\\%). Best travel time per scale is bolded.}}",
        f"\\label{{tab:{'cairo_main' if 'Cairo' in domain_label else 'gh_main'}}}",
        "\\scriptsize",
        "\\renewcommand{\\arraystretch}{0.92}",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll@{\\hspace{18pt}}rrrrr}",
        "\\toprule",
        f"Scale ($N$) & Method & Travel Time ({unit_label}) & Vehicles & Runtime (s) & Feas. (\\%) & Gap (\\%) \\\\",
        "\\midrule",
    ]

    for s_idx, scale in enumerate(scales):
        sub = df_domain[df_domain["scale"] == scale]
        # Determine best feasible mean travel time at this scale
        method_means: dict[str, float] = {}
        for m in PRIMARY_METHODS:
            m_df = sub[sub["method_name"] == m]
            if not m_df.empty:
                method_means[m] = float(m_df["total_travel_time"].mean())
        best_time = min(method_means.values()) if method_means else 1.0

        for m_idx, m in enumerate(PRIMARY_METHODS):
            m_df = sub[sub["method_name"] == m]
            if m_df.empty:
                continue
            mean_t = float(m_df["total_travel_time"].mean())
            std_t = float(m_df["total_travel_time"].std(ddof=0))
            mean_v = float(m_df["num_vehicles"].mean())
            mean_rt = float(m_df["runtime_sec"].mean())
            feas_pct = float(m_df["is_feasible"].mean()) * 100.0
            gap_pct = ((mean_t - best_time) / max(best_time, 1e-6)) * 100.0

            scale_col = f"{scale}" if m_idx == 0 else ""
            disp = METHOD_DISPLAY.get(m, m.replace("_", "\\_"))
            mean_math = _fmt_math_num(mean_t, 1)
            std_math = _fmt_math_num(std_t, 1)
            if abs(mean_t - best_time) < 1e-6:
                t_str = f"$\\mathbf{{{mean_math} \\pm {std_math}}}$"
                gap_str = f"$\\mathbf{{{gap_pct:+.2f}}}$"
            else:
                t_str = f"${mean_math} \\pm {std_math}$"
                gap_str = f"${gap_pct:+.2f}$"

            lines.append(
                f"{scale_col} & {disp} & {t_str} & {mean_v:.1f} & {mean_rt:.2f} & {feas_pct:.0f}\\% & {gap_str} \\\\"
            )
        if s_idx < len(scales) - 1:
            lines.append("\\midrule")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def _build_transfer_ablation_table(df: pd.DataFrame) -> str:
    """Build cross-domain transfer ablation table comparing Euclidean-evolved vs Cairo-evolved heuristics."""
    df_cairo = df[df["domain"] == "cairo_osrm"]
    scales = sorted(df_cairo["scale"].unique())

    lines: list[str] = [
        "\\begin{table}[t!]",
        "\\centering",
        "\\caption{Cross-domain transfer ablation on Greater Cairo--OSRM asymmetric instances: "
        "heuristic evolved strictly on Euclidean $(X, Y)$ benchmarks vs. heuristic evolved directly on asymmetric road matrices.}",
        "\\label{tab:transfer_ablation}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{rrrrr}",
        "\\toprule",
        "Scale & Euclidean-Evolved & Cairo-Evolved & Reduction & Veh. $\\Delta$ \\\\",
        "($N$) & Travel Time (s) & Travel Time (s) & (\\%) & (Ours$-$Euc) \\\\",
        "\\midrule",
    ]

    euc_all: list[float] = []
    cairo_all: list[float] = []
    veh_deltas: list[float] = []

    for scale in scales:
        sub = df_cairo[df_cairo["scale"] == scale]
        euc_df = sub[sub["method_name"] == "LLM_Euclidean_Transfer"]
        ours_df = sub[sub["method_name"] == "Ours_LLM_Asymmetric"]
        if euc_df.empty or ours_df.empty:
            continue
        t_euc = float(euc_df["total_travel_time"].mean())
        t_ours = float(ours_df["total_travel_time"].mean())
        v_delta = float(ours_df["num_vehicles"].mean() - euc_df["num_vehicles"].mean())
        red_pct = ((t_euc - t_ours) / max(t_euc, 1e-6)) * 100.0

        euc_all.append(t_euc)
        cairo_all.append(t_ours)
        veh_deltas.append(v_delta)

        lines.append(
            f"{scale} & {_fmt_num(t_euc, 1)} & \\textbf{{{_fmt_num(t_ours, 1)}}} & "
            f"\\textbf{{{red_pct:+.2f}\\%}} & {v_delta:+.1f} \\\\"
        )

    if euc_all:
        avg_euc = float(np.mean(euc_all))
        avg_cairo = float(np.mean(cairo_all))
        avg_red = ((avg_euc - avg_cairo) / max(avg_euc, 1e-6)) * 100.0
        avg_vd = float(np.mean(veh_deltas))
        lines.extend(
            [
                "\\midrule",
                f"Mean & {_fmt_num(avg_euc, 1)} & \\textbf{{{_fmt_num(avg_cairo, 1)}}} & "
                f"\\textbf{{{avg_red:+.2f}\\%}} & {avg_vd:+.1f} \\\\",
            ]
        )

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"


def _build_wilcoxon_table(df: pd.DataFrame) -> tuple[str, dict[str, Any]]:
    """Compute paired Wilcoxon signed-rank tests on Greater Cairo-OSRM instances."""
    df_cairo = df[df["domain"] == "cairo_osrm"]
    ours_ortools = df_cairo[df_cairo["method_name"] == "Ours_LLM_Asymmetric"].set_index("instance_id")
    ours_pyvrp = df_cairo[df_cairo["method_name"] == "Ours_ABSM_PyVRP"].set_index("instance_id")
    n_instances = len(ours_ortools)

    # Primary comparisons for Ours (ABSM + OR-Tools) against OR-Tools baselines, Euclidean transfer, and Monolithic PyVRP
    # Plus solver-agnostic check: Ours (ABSM + PyVRP) vs. Monolithic PyVRP (HGS)
    pair_specs: list[tuple[str, pd.DataFrame, str, str]] = [
        ("Ours_OR_vs_Mono_OR", ours_ortools, "Monolithic_OR-Tools", "ABSM+OR vs. Mono. OR-Tools"),
        ("Ours_OR_vs_Random", ours_ortools, "Random_Partition", "ABSM+OR vs. Random + OR"),
        ("Ours_OR_vs_KMeans", ours_ortools, "KMeans_Spatial", "ABSM+OR vs. K-Means + OR"),
        ("Ours_OR_vs_TempGreedy", ours_ortools, "Temporal_Greedy", "ABSM+OR vs. Temp.-Greedy"),
        ("Ours_OR_vs_EucTransfer", ours_ortools, "LLM_Euclidean_Transfer", "ABSM+OR vs. LLM (Euclidean)"),
        ("Ours_OR_vs_Mono_PyVRP", ours_ortools, "Monolithic_PyVRP_HGS", "ABSM+OR vs. Mono. PyVRP"),
        ("Ours_PyVRP_vs_Mono_PyVRP", ours_pyvrp, "Monolithic_PyVRP_HGS", "ABSM+PyVRP vs. Mono. PyVRP"),
        ("Ours_PyVRP_vs_Mono_OR", ours_pyvrp, "Monolithic_OR-Tools", "ABSM+PyVRP vs. Mono. OR-Tools"),
    ]
    stats_summary: dict[str, Any] = {}

    lines: list[str] = [
        "\\begin{table}[t!]",
        "\\centering",
        f"\\caption{{Paired Wilcoxon signed-rank tests across all $n={n_instances}$ held-out live Greater Cairo--OSRM instances ($5$ instances per scale across $N \\in \\{{100, 200, 400, 600, 1000\\}}$). Positive $\\Delta$ denotes travel-time reduction by the first method.}}",
        "\\label{tab:wilcoxon_stats}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Comparison & Mean $\\Delta$ (\\%) & Std (\\%) & W / T / L & $p$-value \\\\",
        "\\midrule",
    ]

    for stat_key, ref_rows, comp_name, display_label in pair_specs:
        if ref_rows.empty:
            continue
        comp_rows = df_cairo[df_cairo["method_name"] == comp_name].set_index("instance_id")
        common_ids = sorted(set(ref_rows.index).intersection(set(comp_rows.index)))
        if not common_ids:
            continue

        ours_vals = np.array([float(ref_rows.loc[i, "total_travel_time"]) for i in common_ids])
        comp_vals = np.array([float(comp_rows.loc[i, "total_travel_time"]) for i in common_ids])
        rel_imp = ((comp_vals - ours_vals) / np.maximum(comp_vals, 1e-6)) * 100.0
        diffs = comp_vals - ours_vals

        wins = int(np.sum(diffs > 1e-6))
        ties = int(np.sum(np.abs(diffs) <= 1e-6))
        losses = int(np.sum(diffs < -1e-6))

        if np.all(np.abs(diffs) <= 1e-9):
            p_val = 1.0
            stat_val = 0.0
        else:
            res = wilcoxon(ours_vals, comp_vals, alternative="two-sided", zero_method="wilcox")
            stat_val = float(res.statistic)
            p_val = float(res.pvalue)

        stats_summary[stat_key] = {
            "n_pairs": len(common_ids),
            "mean_rel_improvement_pct": round(float(np.mean(rel_imp)), 3),
            "std_rel_improvement_pct": round(float(np.std(rel_imp, ddof=0)), 3),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "wilcoxon_statistic": round(stat_val, 4),
            "p_value": round(p_val, 6),
        }

        if stat_key == "Ours_PyVRP_vs_Mono_PyVRP":
            lines.append("\\midrule")
        lines.append(
            f"{display_label} & ${float(np.mean(rel_imp)):+.2f}\\%$ & ${float(np.std(rel_imp, ddof=0)):.2f}\\%$ & "
            f"{wins} / {ties} / {losses} & {_fmt_pval(p_val)} \\\\"
        )

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
        ]
    )
    return "\n".join(lines) + "\n", stats_summary


def main() -> None:
    settings = load_settings()
    dirs = ensure_project_directories(settings)
    results_path = dirs["processed_dir"] / "benchmark_results.json"
    if not results_path.exists():
        raise FileNotFoundError(
            f"Benchmark results not found at {results_path}. Run `python -m src.experiments.run_benchmarks` first."
        )

    with results_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    df = pd.DataFrame(payload["records"])
    tables_dir = dirs["tables_dir"]
    tables_dir.mkdir(parents=True, exist_ok=True)

    df_cairo = df[df["domain"] == "cairo_osrm"]
    df_gh = df[df["domain"] == "euclidean"]

    cairo_tex = _build_domain_table(df_cairo, "Greater Cairo--OSRM Asymmetric TD-CVRPTW", "s")
    gh_tex = _build_domain_table(df_gh, "Standard Gehring--Homberger Euclidean CVRPTW", "units")
    transfer_tex = _build_transfer_ablation_table(df)
    wilcoxon_tex, stats_summary = _build_wilcoxon_table(df)

    (tables_dir / "table_cairo_results.tex").write_text(cairo_tex, encoding="utf-8")
    (tables_dir / "table_gh_results.tex").write_text(gh_tex, encoding="utf-8")
    (tables_dir / "table_transfer_ablation.tex").write_text(transfer_tex, encoding="utf-8")
    (tables_dir / "table_wilcoxon_stats.tex").write_text(wilcoxon_tex, encoding="utf-8")

    # Save structured statistical summary JSON for manuscript reporting & verification
    summary_path = dirs["processed_dir"] / "statistical_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(stats_summary, handle, indent=2)

    logger.info("Exported 4 LaTeX tables to %s", tables_dir)
    for comp, info in stats_summary.items():
        logger.info(
            "  Wilcoxon Ours vs %-24s | mean_imp=%+6.2f%% | W/T/L=%d/%d/%d | p=%.4f",
            comp,
            info["mean_rel_improvement_pct"],
            info["wins"],
            info["ties"],
            info["losses"],
            info["p_value"],
        )


if __name__ == "__main__":
    main()
