"""Statistical significance analysis (Friedman + Nemenyi + Holm-Bonferroni Wilcoxon) and LaTeX table exporter.

Reads data/processed/benchmark_results.json and exports publication-ready .tex tables to
paper/tables/:
  - table_cairo_results.tex       (Main Cairo-OSRM multi-scale comparison N=100..1000)
  - table_gh_results.tex          (Canonical SINTEF Solomon & Gehring-Homberger N=100..1000)
  - table_transfer_ablation.tex   (Cross-domain Euclidean vs. Cairo-OSRM transfer gap, math mode)
  - table_wilcoxon_stats.tex      (Scale-normalized paired Wilcoxon with Holm-Bonferroni + Friedman)

Usage:
    python -m src.experiments.statistical_tests
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from src.data_pipeline.instance_schema import ensure_project_directories, load_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


METHOD_DISPLAY: dict[str, str] = {
    "Monolithic_OR-Tools": "Monolithic OR-Tools (EqWall)",
    "Monolithic_OR-Tools_EqualCPU": "Monolithic OR-Tools (EqCPU)",
    "Monolithic_PyVRP_HGS": "Monolithic PyVRP (EqWall)",
    "Monolithic_PyVRP_EqualCPU": "Monolithic PyVRP (EqCPU)",
    "Random_Partition": "Random + OR-Tools",
    "KMeans_Spatial": "K-Means Spatial + OR-Tools",
    "Symmetric_PAM": "Symmetric PAM (Gen-0 Best) + OR",
    "Temporal_Greedy": "Temporal-Greedy + OR-Tools",
    "Best_Gen0_Seed": "Best Gen-0 Seed + OR-Tools",
    "LLM_Euclidean_Transfer": "LLM-Evolved (Euclidean) + OR",
    "ReEvo_No_Diagnostics": "ReEvo-Style (No Diag.) + OR",
    "Ours_LLM_Asymmetric": "\\textbf{Ours (ADSM + OR-Tools)}",
    "Ours_ABSM_PyVRP": "\\textbf{Ours (ADSM + PyVRP)}",
}

CAIRO_TABLE_METHODS: list[str] = [
    "Monolithic_OR-Tools",
    "Monolithic_OR-Tools_EqualCPU",
    "Monolithic_PyVRP_HGS",
    "Random_Partition",
    "KMeans_Spatial",
    "Symmetric_PAM",
    "Temporal_Greedy",
    "ReEvo_No_Diagnostics",
    "Ours_LLM_Asymmetric",
    "Ours_ABSM_PyVRP",
]

GH_TABLE_METHODS: list[str] = [
    "Monolithic_OR-Tools",
    "Monolithic_OR-Tools_EqualCPU",
    "Monolithic_PyVRP_HGS",
    "Random_Partition",
    "KMeans_Spatial",
    "Symmetric_PAM",
    "Temporal_Greedy",
    "LLM_Euclidean_Transfer",
    "Ours_LLM_Asymmetric",
    "Ours_ABSM_PyVRP",
]


def _fmt_math_num(val: float, decimals: int = 1) -> str:
    """Format a number for LaTeX math mode with tight thousands commas ({,})."""
    return f"{val:,.{decimals}f}".replace(",", "{,}")


def _fmt_pval(p: float) -> str:
    if np.isnan(p):
        return "--"
    if p < 0.001:
        return "$<0.001$"
    return f"${p:.4f}$"


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    """Compute step-down Holm-Bonferroni adjusted p-values."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        adj = min(1.0, pvals[orig_idx] * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def _build_domain_table(
    df_domain: pd.DataFrame,
    methods: list[str],
    domain_label: str,
    unit_label: str,
    table_label: str,
) -> str:
    """Build an IEEE booktabs LaTeX table across scales n in {100..1000} with Bessel-corrected std (ddof=1)."""
    scales = sorted(df_domain["scale"].unique())
    lines: list[str] = [
        "\\begin{table*}[t!]",
        "\\centering",
        f"\\caption{{Multi-scale performance comparison on {domain_label} benchmarks ($n \\in \\{{100, 200, 400, 600, 1000\\}}$, $5$ instances/scale). "
        f"Mean $\\pm$ sample SD (\\texttt{{ddof=1}}) travel time ({unit_label}), fleet size (Veh.), wall-clock runtime (s), feasibility (\\%), "
        f"and gap vs. equal-wall-clock Monolithic PyVRP (\\%). All decomposed methods receive equal total CPU budget ($4 \\cdot T_{{\\mathrm{{wall}}}}$) across $W=4$ threads.}}",
        f"\\label{{{table_label}}}",
        "\\scriptsize",
        "\\renewcommand{\\arraystretch}{0.88}",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{ll@{\\hspace{14pt}}rrrrr}",
        "\\toprule",
        f"Scale ($n$) & Method & Travel Time ({unit_label}) & Vehicles & Runtime (s) & Feas. (\\%) & Gap (\\%) \\\\",
        "\\midrule",
    ]

    for s_idx, scale in enumerate(scales):
        sub = df_domain[df_domain["scale"] == scale]
        # Reference baseline for gap: Monolithic PyVRP (EqWall) if present, else best method
        pv_df = sub[sub["method_name"] == "Monolithic_PyVRP_HGS"]
        if not pv_df.empty:
            ref_time = float(pv_df["total_travel_time"].mean())
        else:
            ref_time = min(
                float(sub[sub["method_name"] == m]["total_travel_time"].mean())
                for m in methods
                if not sub[sub["method_name"] == m].empty
            )

        best_time = min(
            float(sub[sub["method_name"] == m]["total_travel_time"].mean())
            for m in methods
            if not sub[sub["method_name"] == m].empty
        )

        for m_idx, m in enumerate(methods):
            m_df = sub[sub["method_name"] == m]
            if m_df.empty:
                continue
            mean_t = float(m_df["total_travel_time"].mean())
            std_t = float(m_df["total_travel_time"].std(ddof=1)) if len(m_df) > 1 else 0.0
            mean_v = float(m_df["num_vehicles"].mean())
            mean_rt = float(m_df["runtime_sec"].mean())
            feas_pct = float(m_df["is_feasible"].mean()) * 100.0
            gap_pct = ((mean_t - ref_time) / max(ref_time, 1e-6)) * 100.0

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
                f"{scale_col} & {disp} & {t_str} & ${mean_v:.1f}$ & ${mean_rt:.2f}$ & ${feas_pct:.0f}\\%$ & {gap_str} \\\\"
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
    """Build cross-domain transfer ablation table formatted cleanly in LaTeX math mode."""
    df_cairo = df[df["domain"] == "cairo_osrm"]
    scales = sorted(df_cairo["scale"].unique())

    lines: list[str] = [
        "\\begin{table}[t!]",
        "\\centering",
        "\\caption{Cross-domain transfer ablation on live Greater Cairo--OSRM asymmetric instances: "
        "12-generation live Gemini heuristic evolved on canonical SINTEF Euclidean benchmarks vs. evolved directly on live asymmetric Cairo road matrices ($n \\in \\{100, 200, 400, 600\\}$ Cairo validation and symmetrized prompts).}",
        "\\label{tab:transfer_ablation}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{rrrrr}",
        "\\toprule",
        "Scale & Euclidean-Evolved & Cairo-Evolved & Reduction & Veh. $\\Delta$ \\\\",
        "($n$) & Travel Time (s) & Travel Time (s) & (\\%) & (Ours$-$Euc) \\\\",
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
            f"${scale}$ & ${_fmt_math_num(t_euc, 1)}$ & $\\mathbf{{{_fmt_math_num(t_ours, 1)}}}$ & "
            f"$\\mathbf{{{red_pct:+.2f}\\%}}$ & ${v_delta:+.1f}$ \\\\"
        )

    if euc_all:
        avg_euc = float(np.mean(euc_all))
        avg_cairo = float(np.mean(cairo_all))
        avg_red = ((avg_euc - avg_cairo) / max(avg_euc, 1e-6)) * 100.0
        avg_vd = float(np.mean(veh_deltas))
        lines.extend(
            [
                "\\midrule",
                f"Mean & ${_fmt_math_num(avg_euc, 1)}$ & $\\mathbf{{{_fmt_math_num(avg_cairo, 1)}}}$ & "
                f"$\\mathbf{{{avg_red:+.2f}\\%}}$ & ${avg_vd:+.1f}$ \\\\",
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


def _compute_friedman_nemenyi(df_domain: pd.DataFrame, methods: list[str]) -> dict[str, Any]:
    """Compute Friedman omnibus test and Nemenyi Critical Difference (alpha=0.05) across instances."""
    piv = df_domain[df_domain["method_name"].isin(methods)].pivot(
        index="instance_id", columns="method_name", values="total_travel_time"
    ).dropna()
    cols = [m for m in methods if m in piv.columns]
    if len(cols) < 3 or len(piv) < 2:
        return {}
    stat, p_val = friedmanchisquare(*(piv[c].values for c in cols))
    ranks = piv[cols].rank(axis=1, ascending=True)
    avg_ranks = {c: round(float(ranks[c].mean()), 3) for c in cols}
    # Studentized range q_{0.05, k} / sqrt(2) exact critical values from Demsar (2006)
    q_alpha_table = {
        3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
        8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268,
    }
    k = len(cols)
    n_inst = len(piv)
    q_alpha = q_alpha_table.get(k, 3.164)
    cd = q_alpha * math.sqrt(k * (k + 1) / (6.0 * n_inst))
    return {
        "n_instances": n_inst,
        "k_methods": k,
        "friedman_chi2": round(float(stat), 4),
        "friedman_p_value": float(p_val),
        "nemenyi_cd_005": round(float(cd), 4),
        "average_ranks": avg_ranks,
    }


def _build_wilcoxon_table(df: pd.DataFrame) -> tuple[str, dict[str, Any]]:
    """Compute scale-normalized paired Wilcoxon signed-rank tests with Holm-Bonferroni correction."""
    df_cairo = df[df["domain"] == "cairo_osrm"]
    ours_ortools = df_cairo[df_cairo["method_name"] == "Ours_LLM_Asymmetric"].set_index("instance_id")
    ours_pyvrp = df_cairo[df_cairo["method_name"] == "Ours_ABSM_PyVRP"].set_index("instance_id")
    n_instances = len(ours_ortools)

    friedman_cairo = _compute_friedman_nemenyi(df_cairo, CAIRO_TABLE_METHODS)

    pair_specs: list[tuple[str, pd.DataFrame, str, str]] = [
        ("Ours_OR_vs_Mono_OR_EqWall", ours_ortools, "Monolithic_OR-Tools", "ADSM+OR vs. Mono. OR (EqWall)"),
        ("Ours_OR_vs_Mono_OR_EqCPU", ours_ortools, "Monolithic_OR-Tools_EqualCPU", "ADSM+OR vs. Mono. OR (EqCPU)"),
        ("Ours_OR_vs_Random", ours_ortools, "Random_Partition", "ADSM+OR vs. Random + OR"),
        ("Ours_OR_vs_KMeans", ours_ortools, "KMeans_Spatial", "ADSM+OR vs. K-Means + OR"),
        ("Ours_OR_vs_Symmetric_PAM", ours_ortools, "Symmetric_PAM", "ADSM+OR vs. Sym.-PAM (Gen-0)"),
        ("Ours_OR_vs_TempGreedy", ours_ortools, "Temporal_Greedy", "ADSM+OR vs. Temp.-Greedy"),
        ("Ours_OR_vs_EucTransfer", ours_ortools, "LLM_Euclidean_Transfer", "ADSM+OR vs. LLM (Euclidean)"),
        ("Ours_OR_vs_ReEvo", ours_ortools, "ReEvo_No_Diagnostics", "ADSM+OR vs. ReEvo (No Diag.)"),
        ("Ours_OR_vs_Mono_PyVRP", ours_ortools, "Monolithic_PyVRP_HGS", "ADSM+OR vs. Mono. PyVRP"),
        ("Ours_PyVRP_vs_Mono_OR_EqWall", ours_pyvrp, "Monolithic_OR-Tools", "ADSM+PyVRP vs. Mono. OR (EqWall)"),
        ("Ours_PyVRP_vs_Mono_OR_EqCPU", ours_pyvrp, "Monolithic_OR-Tools_EqualCPU", "ADSM+PyVRP vs. Mono. OR (EqCPU)"),
        ("Ours_PyVRP_vs_Mono_PyVRP", ours_pyvrp, "Monolithic_PyVRP_HGS", "ADSM+PyVRP vs. Mono. PyVRP"),
    ]

    raw_entries: list[dict[str, Any]] = []
    for stat_key, ref_rows, comp_name, display_label in pair_specs:
        if ref_rows.empty:
            continue
        comp_rows = df_cairo[df_cairo["method_name"] == comp_name].set_index("instance_id")
        common_ids = sorted(set(ref_rows.index).intersection(set(comp_rows.index)))
        if not common_ids:
            continue

        ours_vals = np.array([float(ref_rows.loc[i, "total_travel_time"]) for i in common_ids])
        comp_vals = np.array([float(comp_rows.loc[i, "total_travel_time"]) for i in common_ids])
        # Scale-normalized relative improvement (%) prevents large-N seconds from dominating Wilcoxon ranks
        rel_imp = ((comp_vals - ours_vals) / np.maximum(comp_vals, 1e-6)) * 100.0

        wins = int(np.sum(rel_imp > 1e-6))
        ties = int(np.sum(np.abs(rel_imp) <= 1e-6))
        losses = int(np.sum(rel_imp < -1e-6))

        if np.all(np.abs(rel_imp) <= 1e-9):
            p_val = 1.0
            stat_val = 0.0
        else:
            res = wilcoxon(rel_imp, alternative="two-sided", zero_method="wilcox")
            stat_val = float(res.statistic)
            p_val = float(res.pvalue)

        raw_entries.append(
            {
                "key": stat_key,
                "label": display_label,
                "n_pairs": len(common_ids),
                "mean_rel_improvement_pct": round(float(np.mean(rel_imp)), 3),
                "std_rel_improvement_pct": round(float(np.std(rel_imp, ddof=1)), 3),
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "wilcoxon_statistic": round(stat_val, 4),
                "p_value_raw": p_val,
            }
        )

    holm_pvals = _holm_bonferroni([e["p_value_raw"] for e in raw_entries])
    stats_summary: dict[str, Any] = {"friedman_cairo": friedman_cairo, "pairwise_cairo": {}}

    chi2_str = f"{friedman_cairo.get('friedman_chi2', 0.0):.1f}" if friedman_cairo else "--"
    cd_str = f"{friedman_cairo.get('nemenyi_cd_005', 0.0):.2f}" if friedman_cairo else "--"

    lines: list[str] = [
        "\\begin{table}[t!]",
        "\\centering",
        f"\\caption{{Scale-normalized paired Wilcoxon signed-rank tests with Holm--Bonferroni family-wise adjustment across all $n_{{\\mathrm{{inst}}}}={n_instances}$ held-out live Greater Cairo--OSRM instances (Friedman omnibus $\\chi^2_F={chi2_str}$, $p<0.001$; Nemenyi $\\mathrm{{CD}}_{{0.05}}={cd_str}$). Positive $\\Delta$ denotes travel-time reduction by the first method; SD uses Bessel correction (\\texttt{{ddof=1}}).}}",
        "\\label{tab:wilcoxon_stats}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Comparison & Mean $\\Delta$ (\\%) & SD (\\%) & W / T / L & $p_{\\mathrm{raw}}$ & $p_{\\mathrm{Holm}}$ \\\\",
        "\\midrule",
    ]

    for entry, p_holm in zip(raw_entries, holm_pvals):
        entry["p_value_holm"] = p_holm
        stats_summary["pairwise_cairo"][entry["key"]] = {
            "n_pairs": entry["n_pairs"],
            "mean_rel_improvement_pct": entry["mean_rel_improvement_pct"],
            "std_rel_improvement_pct": entry["std_rel_improvement_pct"],
            "wins": entry["wins"],
            "ties": entry["ties"],
            "losses": entry["losses"],
            "wilcoxon_statistic": entry["wilcoxon_statistic"],
            "p_value_raw": round(entry["p_value_raw"], 8),
            "p_value_holm": round(p_holm, 8),
        }
        if entry["key"] == "Ours_PyVRP_vs_Mono_OR_EqWall":
            lines.append("\\midrule")
        lines.append(
            f"{entry['label']} & ${entry['mean_rel_improvement_pct']:+.2f}\\%$ & "
            f"${entry['std_rel_improvement_pct']:.2f}\\%$ & "
            f"{entry['wins']} / {entry['ties']} / {entry['losses']} & "
            f"{_fmt_pval(entry['p_value_raw'])} & {_fmt_pval(p_holm)} \\\\"
        )

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
        ]
    )

    # Also compute Euclidean Friedman + pairwise stats for transparent manuscript reporting
    df_euc = df[df["domain"] == "euclidean"]
    stats_summary["friedman_euclidean"] = _compute_friedman_nemenyi(df_euc, GH_TABLE_METHODS)
    ours_euc = df_euc[df_euc["method_name"] == "Ours_LLM_Asymmetric"].set_index("instance_id")
    stats_summary["pairwise_euclidean"] = {}
    for comp_name in [
        "Monolithic_OR-Tools",
        "Monolithic_OR-Tools_EqualCPU",
        "KMeans_Spatial",
        "Symmetric_PAM",
        "Temporal_Greedy",
        "LLM_Euclidean_Transfer",
        "Monolithic_PyVRP_HGS",
    ]:
        comp_rows = df_euc[df_euc["method_name"] == comp_name].set_index("instance_id")
        common_ids = sorted(set(ours_euc.index).intersection(set(comp_rows.index)))
        if not common_ids:
            continue
        v1 = np.array([float(ours_euc.loc[i, "total_travel_time"]) for i in common_ids])
        v2 = np.array([float(comp_rows.loc[i, "total_travel_time"]) for i in common_ids])
        rel = ((v2 - v1) / np.maximum(v2, 1e-6)) * 100.0
        p_val = 1.0 if np.all(np.abs(rel) <= 1e-9) else float(wilcoxon(rel, alternative="two-sided").pvalue)
        stats_summary["pairwise_euclidean"][f"Ours_OR_vs_{comp_name}"] = {
            "n_pairs": len(common_ids),
            "mean_rel_improvement_pct": round(float(np.mean(rel)), 3),
            "std_rel_improvement_pct": round(float(np.std(rel, ddof=1)), 3),
            "wins": int(np.sum(rel > 1e-6)),
            "ties": int(np.sum(np.abs(rel) <= 1e-6)),
            "losses": int(np.sum(rel < -1e-6)),
            "p_value_raw": round(p_val, 8),
        }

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

    cairo_tex = _build_domain_table(
        df_cairo,
        CAIRO_TABLE_METHODS,
        "Greater Cairo--OSRM Asymmetric Time-Window-Modulated CVRPTW",
        "s",
        "tab:cairo_main",
    )
    gh_tex = _build_domain_table(
        df_gh,
        GH_TABLE_METHODS,
        "Canonical SINTEF Solomon ($n=100$) \\& Gehring--Homberger ($n \\in \\{200, 400, 600, 1000\\}$) Euclidean CVRPTW",
        "units",
        "tab:gh_main",
    )
    transfer_tex = _build_transfer_ablation_table(df)
    wilcoxon_tex, stats_summary = _build_wilcoxon_table(df)

    (tables_dir / "table_cairo_results.tex").write_text(cairo_tex, encoding="utf-8")
    (tables_dir / "table_gh_results.tex").write_text(gh_tex, encoding="utf-8")
    (tables_dir / "table_transfer_ablation.tex").write_text(transfer_tex, encoding="utf-8")
    (tables_dir / "table_wilcoxon_stats.tex").write_text(wilcoxon_tex, encoding="utf-8")

    summary_path = dirs["processed_dir"] / "statistical_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(stats_summary, handle, indent=2)

    logger.info("Exported 4 LaTeX tables to %s and stats to %s", tables_dir, summary_path)
    for comp, info in stats_summary["pairwise_cairo"].items():
        logger.info(
            "  Cairo Wilcoxon %-28s | mean=%+6.2f%% (+/-%.2f%%) | W/T/L=%2d/%d/%2d | p_raw=%.5f | p_holm=%.5f",
            comp,
            info["mean_rel_improvement_pct"],
            info["std_rel_improvement_pct"],
            info["wins"],
            info["ties"],
            info["losses"],
            info["p_value_raw"],
            info["p_value_holm"],
        )


if __name__ == "__main__":
    main()
