"""Full multi-scale benchmark evaluation (N=100..1000) and cross-domain transfer ablation.

Compares:
  (1) Monolithic OR-Tools
  (2) Random Partition + OR-Tools
  (3) K-Means Spatial + OR-Tools
  (4) Temporal-Greedy + OR-Tools
  (5) Ours (LLM-Evolved Asymmetric Heuristic + OR-Tools)
  (6) Transfer Control (LLM-Evolved Euclidean Heuristic + OR-Tools)

Usage:
    python -m src.experiments.run_benchmarks
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.data_pipeline.cairo_osrm_generator import load_or_generate_cairo_suite
from src.data_pipeline.instance_schema import (
    VRPInstance,
    VRPSolution,
    ensure_project_directories,
    load_settings,
)
from src.data_pipeline.standard_loader import load_or_generate_standard_suite
from src.evolution.sandbox import load_heuristic_callable
from src.solver.baseline_heuristics import (
    get_generation_zero_seeds,
    kmeans_spatial_decompose,
    random_partition,
    symmetric_pam_decompose,
    temporal_greedy_decompose,
)
from src.solver.ortools_subsolver import solve_decomposed, solve_monolithic
from src.solver.pyvrp_subsolver import solve_decomposed_pyvrp, solve_monolithic_pyvrp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _load_artifact_callable(artifact_path: Path) -> Callable[..., list[list[int]]]:
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Evolved heuristic artifact not found at {artifact_path}. "
            "Run `python -m src.experiments.run_evolution --mock-evolution` first."
        )
    code = artifact_path.read_text(encoding="utf-8")
    return load_heuristic_callable(code)


def _load_best_gen0_seed(processed_dir: Path) -> tuple[str, Callable[..., list[list[int]]]]:
    """Select the highest-fitness Generation-0 seed from Cairo evolution history."""
    seeds = dict(get_generation_zero_seeds())
    best_name = "seed_temporal_greedy"
    hist_path = processed_dir / "evolution_history_cairo_osrm.json"
    if hist_path.exists():
        try:
            data = json.loads(hist_path.read_text(encoding="utf-8"))
            gen0_inds = data.get("history", [{}])[0].get("individuals", [])
            seed_inds = [
                ind for ind in gen0_inds
                if ind.get("operator") == "seed" and ind.get("is_valid") and ind.get("name") in seeds
            ]
            if seed_inds:
                seed_inds.sort(key=lambda x: float(x.get("fitness", 1e12)))
                best_name = str(seed_inds[0]["name"])
        except Exception as exc:
            logger.warning("Could not parse Gen-0 seed ranking from %s (%s); defaulting to %s.", hist_path, exc, best_name)
    return best_name, load_heuristic_callable(seeds[best_name])


def _evaluate_method_on_instance(
    instance: VRPInstance,
    method_name: str,
    heuristic_fn: Callable[..., list[list[int]]] | None,
    backend: str,
    mono_limit: float,
    max_workers: int,
    seed: int,
    settings: dict[str, Any],
    equal_cpu_monolithic: bool = False,
) -> VRPSolution:
    if heuristic_fn is None:
        budget = mono_limit * max_workers if equal_cpu_monolithic else mono_limit
        if backend == "pyvrp":
            sol = solve_monolithic_pyvrp(
                instance=instance,
                time_limit_sec=budget,
                seed=seed,
                settings=settings,
            )
        else:
            sol = solve_monolithic(instance=instance, time_limit_sec=budget, settings=settings)
        sol.method_name = method_name
        return sol

    t0 = time.perf_counter()
    clusters = heuristic_fn(
        instance.num_nodes,
        instance.demands.copy(),
        int(instance.vehicle_capacity),
        instance.time_windows.copy(),
        instance.service_times.copy(),
        instance.travel_time_matrix.copy(),
    )
    decomp_time = time.perf_counter() - t0
    num_clusters = max(1, len(clusters))
    # Fair equal-compute per-cluster budget:
    # Given wall-clock budget T_wall across W threads and M clusters, allocate
    # t_sub = max(0.1, ((T_wall - t_decomp) * W) / M) so total CPU-seconds <= W * T_wall
    # and heuristics producing more clusters never receive extra compute.
    fair_sub_limit = max(0.1, ((mono_limit - decomp_time) * max_workers) / num_clusters)

    if backend == "pyvrp":
        return solve_decomposed_pyvrp(
            instance=instance,
            clusters=clusters,
            method_name=method_name,
            time_limit_per_cluster=fair_sub_limit,
            max_workers=max_workers,
            decomposition_runtime_sec=decomp_time,
            seed=seed,
            settings=settings,
        )
    return solve_decomposed(
        instance=instance,
        clusters=clusters,
        method_name=method_name,
        time_limit_per_cluster=fair_sub_limit,
        max_workers=max_workers,
        decomposition_runtime_sec=decomp_time,
        settings=settings,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full multi-scale CVRPTW benchmarks and cross-domain transfer ablation."
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=None,
        help="Override benchmark scales (default: 100 200 400 600 1000).",
    )
    parser.add_argument(
        "--instances-per-scale",
        type=int,
        default=None,
        help="Override number of test instances per scale.",
    )
    parser.add_argument(
        "--no-live-osrm",
        action="store_true",
        help="Use synthetic Cairo road-network fallback without probing OSRM.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_settings()
    dirs = ensure_project_directories(settings)
    bench_cfg = settings.get("benchmarks", {})
    solver_cfg = settings.get("solver", {})

    scales: list[int] = args.scales or list(bench_cfg.get("scales", [100, 200, 400, 600, 1000]))
    instances_per_scale: int = int(
        args.instances_per_scale
        or bench_cfg.get("test_instances_per_scale", bench_cfg.get("instances_per_scale", 5))
    )
    max_workers: int = int(solver_cfg.get("max_workers", 4))
    seed: int = int(settings.get("project", {}).get("random_seed", 42))

    mono_limits: dict[int, float] = {
        int(k): float(v) for k, v in bench_cfg.get("monolithic_time_limit_by_scale", {}).items()
    }

    cairo_heuristic_fn = _load_artifact_callable(
        dirs["evolved_artifacts_dir"] / "best_cairo_heuristic.py"
    )
    euc_artifact_path = dirs["evolved_artifacts_dir"] / "best_euclidean_heuristic.py"
    euc_heuristic_fn = (
        _load_artifact_callable(euc_artifact_path) if euc_artifact_path.exists() else None
    )
    reevo_artifact_path = dirs["evolved_artifacts_dir"] / "best_reevo_baseline.py"
    reevo_heuristic_fn = (
        _load_artifact_callable(reevo_artifact_path) if reevo_artifact_path.exists() else None
    )
    best_gen0_name, best_gen0_fn = _load_best_gen0_seed(dirs["processed_dir"])
    logger.info("Best Gen-0 seed selected for held-out test comparison: %s", best_gen0_name)

    # Tuple: (method_name, heuristic_fn_or_None, backend, equal_cpu_monolithic)
    methods: list[tuple[str, Callable[..., list[list[int]]] | None, str, bool]] = [
        ("Monolithic_OR-Tools", None, "ortools", False),
        ("Monolithic_OR-Tools_EqualCPU", None, "ortools", True),
        ("Monolithic_PyVRP_HGS", None, "pyvrp", False),
        ("Monolithic_PyVRP_EqualCPU", None, "pyvrp", True),
        ("Random_Partition", random_partition, "ortools", False),
        ("KMeans_Spatial", kmeans_spatial_decompose, "ortools", False),
        ("Symmetric_PAM", symmetric_pam_decompose, "ortools", False),
        ("Temporal_Greedy", temporal_greedy_decompose, "ortools", False),
        ("Best_Gen0_Seed", best_gen0_fn, "ortools", False),
        ("Ours_LLM_Asymmetric", cairo_heuristic_fn, "ortools", False),
        ("Ours_ABSM_PyVRP", cairo_heuristic_fn, "pyvrp", False),
    ]
    if euc_heuristic_fn is not None:
        methods.append(("LLM_Euclidean_Transfer", euc_heuristic_fn, "ortools", False))
    if reevo_heuristic_fn is not None:
        methods.append(("ReEvo_No_Diagnostics", reevo_heuristic_fn, "ortools", False))

    use_live = False if args.no_live_osrm else None
    cairo_suite = load_or_generate_cairo_suite(
        scales=scales,
        instances_per_scale=instances_per_scale,
        seed=seed,
        use_live_osrm=use_live,
        settings=settings,
    )
    gh_suite = load_or_generate_standard_suite(
        scales=scales,
        instances_per_scale=instances_per_scale,
        seed=seed,
        save_dir=dirs["benchmarks_dir"],
    )

    all_records: list[dict[str, Any]] = []
    sample_cairo_viz: dict[str, Any] | None = None

    for suite_label, suite in [("cairo_osrm", cairo_suite), ("euclidean", gh_suite)]:
        logger.info("=== Benchmarking Suite: %s (%d instances) ===", suite_label, len(suite))
        for inst in suite:
            n_cust = inst.num_customers
            mono_limit = mono_limits.get(n_cust, 4.0)
            asym_stats = inst.compute_asymmetry_stats()

            for method_name, fn, backend, eq_cpu in methods:
                if method_name == "ReEvo_No_Diagnostics" and suite_label != "cairo_osrm":
                    continue
                sol = _evaluate_method_on_instance(
                    instance=inst,
                    method_name=method_name,
                    heuristic_fn=fn,
                    backend=backend,
                    mono_limit=mono_limit,
                    max_workers=max_workers,
                    seed=seed,
                    settings=settings,
                    equal_cpu_monolithic=eq_cpu,
                )
                rec = sol.to_summary_dict()
                rec["domain"] = suite_label
                rec["scale"] = n_cust
                rec["matrix_source"] = inst.metadata.get("matrix_source", "unknown")
                rec["benchmark_origin"] = inst.metadata.get("benchmark_origin", inst.metadata.get("matrix_source", "unknown"))
                rec["mean_rel_asymmetry"] = round(asym_stats["mean_rel_asymmetry"], 4)
                rec["wall_budget_sec"] = mono_limit * max_workers if eq_cpu else mono_limit
                rec["cpu_budget_sec"] = mono_limit * max_workers if (fn is not None or eq_cpu) else mono_limit
                rec["max_workers"] = max_workers if fn is not None else 1
                if method_name == "Best_Gen0_Seed":
                    rec["gen0_seed_name"] = best_gen0_name
                all_records.append(rec)

                logger.info(
                    "  [%s | N=%4d | %s] %-23s time=%10.1f veh=%3d drop=%2d feas=%-5s rt=%.2fs",
                    suite_label,
                    n_cust,
                    inst.instance_id,
                    method_name,
                    sol.total_travel_time,
                    sol.num_vehicles,
                    len(sol.dropped_nodes),
                    str(sol.is_feasible),
                    sol.runtime_sec,
                )

                # Save one representative N=200 Cairo spatial clustering & route snapshot for IEEE figure
                if (
                    suite_label == "cairo_osrm"
                    and n_cust == 200
                    and method_name == "Ours_LLM_Asymmetric"
                    and sample_cairo_viz is None
                ):
                    sample_cairo_viz = {
                        "instance_id": inst.instance_id,
                        "coords": inst.coords.tolist(),
                        "districts": inst.metadata.get("districts", []),
                        "clusters": sol.clusters,
                        "routes": sol.routes,
                        "total_travel_time": sol.total_travel_time,
                        "num_vehicles": sol.num_vehicles,
                        "runtime_sec": sol.runtime_sec,
                    }

    # Save complete benchmark results JSON
    out_results = dirs["processed_dir"] / "benchmark_results.json"
    with out_results.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "scales": scales,
                "instances_per_scale": instances_per_scale,
                "records": all_records,
            },
            handle,
            indent=2,
        )
    logger.info("Saved %d benchmark evaluations to %s", len(all_records), out_results)

    if sample_cairo_viz is not None:
        viz_path = dirs["processed_dir"] / "sample_cairo_clusters.json"
        with viz_path.open("w", encoding="utf-8") as handle:
            json.dump(sample_cairo_viz, handle, indent=2)
        logger.info("Saved sample Cairo spatial visualization snapshot to %s", viz_path)


if __name__ == "__main__":
    main()
