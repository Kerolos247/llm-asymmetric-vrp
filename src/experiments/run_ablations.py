"""Domain stress tests, component ablations, and multi-thread scaling experiments.

Produces data/processed/ablation_results.json containing:
  1. pure_osrm_ablation:    Unmodulated live OSRM road matrices (td_mult = 1.0, ~9.5% pure road asymmetry)
  2. poi_surge_ablation:    1.5x POI/bridge congestion perturbation (T' = T * Omega_POI, zero retraining)
  3. component_ablation:    Full Evolved vs. Evolved-on-Symmetrized-T vs. Symmetric-PAM vs. Best Gen-0 Seed
  4. thread_scaling:        Multi-thread scaling (W in {1, 4, 8, 16}) at N=1000 on live Cairo-OSRM

Usage:
    python -m src.experiments.run_ablations
"""

from __future__ import annotations

import json
import logging
import os
import platform
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.data_pipeline.cairo_osrm_generator import (
    NILE_LONGITUDE_DIVIDER,
    compute_time_dependent_multiplier,
    load_or_generate_cairo_suite,
)
from src.data_pipeline.instance_schema import (
    VRPInstance,
    ensure_project_directories,
    load_settings,
)
from src.evolution.sandbox import load_heuristic_callable
from src.experiments.run_benchmarks import _evaluate_method_on_instance, _load_best_gen0_seed
from src.solver.baseline_heuristics import (
    kmeans_spatial_decompose,
    symmetric_pam_decompose,
    temporal_greedy_decompose,
)
from src.solver.ortools_subsolver import solve_decomposed
from src.solver.pyvrp_subsolver import solve_decomposed_pyvrp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _build_pure_osrm_instance(inst: VRPInstance, td_profile: dict[str, Any]) -> VRPInstance:
    """Reconstruct exact unmodulated live OSRM base duration matrix (td_mult = 1.0)."""
    exp_dep = np.zeros(inst.num_nodes, dtype=np.float64)
    exp_dep[0] = 3600.0
    exp_dep[1:] = 0.5 * (inst.time_windows[1:, 0] + inst.time_windows[1:, 1]) + inst.service_times[1:]
    td_mult = compute_time_dependent_multiplier(exp_dep, inst.coords, td_profile)
    base_dur = np.round(inst.travel_time_matrix / td_mult, 2)
    np.fill_diagonal(base_dur, 0.0)
    new_meta = dict(inst.metadata)
    new_meta["ablation_variant"] = "pure_osrm_unmodulated"
    out = VRPInstance(
        instance_id=f"{inst.instance_id}_PURE_OSRM",
        domain=inst.domain,
        num_nodes=inst.num_nodes,
        coords=inst.coords.copy(),
        demands=inst.demands.copy(),
        vehicle_capacity=inst.vehicle_capacity,
        time_windows=inst.time_windows.copy(),
        service_times=inst.service_times.copy(),
        travel_time_matrix=base_dur,
        distance_matrix=inst.distance_matrix.copy(),
        is_asymmetric=True,
        metadata=new_meta,
    )
    out.metadata["asymmetry_stats"] = out.compute_asymmetry_stats()
    return out


def _build_poi_surge_instance(inst: VRPInstance, surge_factor: float = 1.50) -> VRPInstance:
    """Apply a concrete 1.5x directional POI & Nile-bridge congestion perturbation.

    Targets arcs traversing the central Dokki/Cairo-University/Downtown/Nile-Bridge
    corridor (crossing lon=31.2240 or entering central POI districts) while keeping
    depot reachability verified-feasible.
    """
    n = inst.num_nodes
    omega = np.ones((n, n), dtype=np.float64)
    districts = inst.metadata.get("districts", [""] * n)
    central_pois = {"Dokki", "Downtown", "Mohandessin"}
    is_central = np.array([d in central_pois for d in districts], dtype=bool)
    is_east = inst.coords[:, 1] >= NILE_LONGITUDE_DIVIDER
    cross_nile = is_east[:, None] != is_east[None, :]

    # Directional surge: arcs entering central POI districts or crossing Nile bridges
    surge_mask = cross_nile | is_central[None, :]
    omega[surge_mask] = surge_factor
    np.fill_diagonal(omega, 1.0)

    perturbed = inst.apply_cost_modifier(omega, label="poi_bridge_surge_1p5x")
    # Ensure hard depot reachability remains feasible under the 1.5x surge
    horizon = float(perturbed.time_windows[0, 1])
    t_mat = perturbed.travel_time_matrix
    tw = perturbed.time_windows.copy()
    for i in range(1, n):
        min_ready = float(t_mat[0, i]) + 30.0
        max_due = horizon - float(perturbed.service_times[i]) - float(t_mat[i, 0]) - 30.0
        if tw[i, 1] < min_ready:
            tw[i, 0] = round(min_ready, 1)
            tw[i, 1] = round(min(max_due, min_ready + 3600.0), 1)
        if tw[i, 0] > max_due:
            tw[i, 1] = round(max_due, 1)
            tw[i, 0] = round(max(min_ready, max_due - 3600.0), 1)
    perturbed.time_windows = tw
    perturbed.metadata["asymmetry_stats"] = perturbed.compute_asymmetry_stats()
    return perturbed


def _wrap_symmetrized_input(
    fn: Callable[..., list[list[int]]],
) -> Callable[..., list[list[int]]]:
    """Ablation wrapper: feed symmetrized 0.5*(T+T^T) into evolved heuristic during clustering."""

    def _wrapped(
        num_nodes: int,
        demands: np.ndarray,
        vehicle_capacity: int,
        time_windows: np.ndarray,
        service_times: np.ndarray,
        travel_time_matrix: np.ndarray,
    ) -> list[list[int]]:
        sym_t = 0.5 * (travel_time_matrix + travel_time_matrix.T)
        np.fill_diagonal(sym_t, 0.0)
        return fn(num_nodes, demands, vehicle_capacity, time_windows, service_times, sym_t)

    return _wrapped


def main() -> None:
    settings = load_settings()
    dirs = ensure_project_directories(settings)
    bench_cfg = settings.get("benchmarks", {})
    solver_cfg = settings.get("solver", {})
    td_profile = settings.get("data", {}).get("time_dependent_profiles", {})

    scales: list[int] = list(bench_cfg.get("scales", [100, 200, 400, 600, 1000]))
    instances_per_scale: int = int(bench_cfg.get("test_instances_per_scale", 5))
    max_workers: int = int(solver_cfg.get("max_workers", 4))
    seed: int = int(settings.get("project", {}).get("random_seed", 42))
    mono_limits: dict[int, float] = {
        int(k): float(v) for k, v in bench_cfg.get("monolithic_time_limit_by_scale", {}).items()
    }

    cairo_code = (dirs["evolved_artifacts_dir"] / "best_cairo_heuristic.py").read_text(encoding="utf-8")
    cairo_fn = load_heuristic_callable(cairo_code)
    cairo_sym_input_fn = _wrap_symmetrized_input(cairo_fn)

    euc_path = dirs["evolved_artifacts_dir"] / "best_euclidean_heuristic.py"
    euc_fn = load_heuristic_callable(euc_path.read_text(encoding="utf-8")) if euc_path.exists() else None
    best_gen0_name, best_gen0_fn = _load_best_gen0_seed(dirs["processed_dir"])

    cairo_suite = load_or_generate_cairo_suite(
        scales=scales,
        instances_per_scale=instances_per_scale,
        seed=seed,
        settings=settings,
    )

    stress_methods: list[tuple[str, Callable[..., list[list[int]]] | None, str]] = [
        ("Monolithic_OR-Tools", None, "ortools"),
        ("Monolithic_PyVRP_HGS", None, "pyvrp"),
        ("KMeans_Spatial", kmeans_spatial_decompose, "ortools"),
        ("Symmetric_PAM", symmetric_pam_decompose, "ortools"),
        ("Temporal_Greedy", temporal_greedy_decompose, "ortools"),
        ("Ours_LLM_Asymmetric", cairo_fn, "ortools"),
        ("Ours_ABSM_PyVRP", cairo_fn, "pyvrp"),
    ]
    if euc_fn is not None:
        stress_methods.append(("LLM_Euclidean_Transfer", euc_fn, "ortools"))

    # -------------------------------------------------------------------------
    # 1. Pure Unmodulated Live OSRM Stress Test (td_mult = 1.0, n=25)
    # -------------------------------------------------------------------------
    logger.info("=== Ablation 1: Pure Unmodulated Live OSRM Matrices (n=%d) ===", len(cairo_suite))
    pure_osrm_records: list[dict[str, Any]] = []
    for inst in cairo_suite:
        pure_inst = _build_pure_osrm_instance(inst, td_profile)
        n_cust = pure_inst.num_customers
        mono_limit = mono_limits.get(n_cust, 4.0)
        asym_stats = pure_inst.compute_asymmetry_stats()
        for m_name, fn, backend in stress_methods:
            sol = _evaluate_method_on_instance(
                instance=pure_inst,
                method_name=m_name,
                heuristic_fn=fn,
                backend=backend,
                mono_limit=mono_limit,
                max_workers=max_workers,
                seed=seed,
                settings=settings,
            )
            rec = sol.to_summary_dict()
            rec["scale"] = n_cust
            rec["mean_rel_asymmetry"] = round(asym_stats["mean_rel_asymmetry"], 4)
            rec["p95_rel_asymmetry"] = round(asym_stats["p95_rel_asymmetry"], 4)
            pure_osrm_records.append(rec)

    # -------------------------------------------------------------------------
    # 2. POI & Bridge 1.5x Congestion Perturbation Stress Test (n=25)
    # -------------------------------------------------------------------------
    logger.info("=== Ablation 2: POI & Bridge 1.5x Congestion Perturbation (n=%d) ===", len(cairo_suite))
    poi_records: list[dict[str, Any]] = []
    for inst in cairo_suite:
        poi_inst = _build_poi_surge_instance(inst, surge_factor=1.50)
        n_cust = poi_inst.num_customers
        mono_limit = mono_limits.get(n_cust, 4.0)
        asym_stats = poi_inst.compute_asymmetry_stats()
        for m_name, fn, backend in stress_methods:
            sol = _evaluate_method_on_instance(
                instance=poi_inst,
                method_name=m_name,
                heuristic_fn=fn,
                backend=backend,
                mono_limit=mono_limit,
                max_workers=max_workers,
                seed=seed,
                settings=settings,
            )
            rec = sol.to_summary_dict()
            rec["scale"] = n_cust
            rec["mean_rel_asymmetry"] = round(asym_stats["mean_rel_asymmetry"], 4)
            poi_records.append(rec)

    # -------------------------------------------------------------------------
    # 3. Component Ablation of Newly Evolved Cairo Heuristic (n=25)
    # -------------------------------------------------------------------------
    logger.info("=== Ablation 3: Evolved Heuristic Component Ablation (n=%d) ===", len(cairo_suite))
    comp_records: list[dict[str, Any]] = []
    comp_methods: list[tuple[str, Callable[..., list[list[int]]]]] = [
        ("Full_Evolved_Cairo", cairo_fn),
        ("Evolved_Symmetrized_Input", cairo_sym_input_fn),
    ]
    # Dynamically construct term-level knockouts matching the evolved source code
    if "+ 0.15 * asym_diff" in cairo_code:
        no_asym_fn = load_heuristic_callable(
            cairo_code.replace("+ 0.15 * asym_diff", "+ 0.0 * asym_diff")
        )
        comp_methods.append(("Evolved_No_AsymDiff", no_asym_fn))
    if "- 0.1 * s_mat" in cairo_code:
        no_sav_fn = load_heuristic_callable(
            cairo_code.replace("- 0.1 * s_mat", "- 0.0 * s_mat")
        )
        comp_methods.append(("Evolved_No_Savings", no_sav_fn))
    if "min_sz = max(15, target_size // 2)" in cairo_code:
        no_abs_fn = load_heuristic_callable(
            cairo_code.replace("min_sz = max(15, target_size // 2)", "min_sz = 1")
        )
        comp_methods.append(("Evolved_No_FragAbsorb", no_abs_fn))
    if "return_penalty = np.abs(t_to_0[:, None] - t_from_0[None, :]) * 0.15" in cairo_code:
        no_ret_fn = load_heuristic_callable(
            cairo_code.replace(
                "return_penalty = np.abs(t_to_0[:, None] - t_from_0[None, :]) * 0.15",
                "return_penalty = np.abs(t_to_0[:, None] - t_from_0[None, :]) * 0.0",
            )
        )
        comp_methods.append(("Evolved_No_ReturnPenalty", no_ret_fn))
    if "- 0.2 * savings" in cairo_code:
        no_sav_fn = load_heuristic_callable(
            cairo_code.replace("- 0.2 * savings", "- 0.0 * savings")
        )
        comp_methods.append(("Evolved_No_Savings", no_sav_fn))
    if "+ 0.05 * temporal_slack" in cairo_code:
        no_wait_fn = load_heuristic_callable(
            cairo_code.replace("+ 0.05 * temporal_slack", "+ 0.0 * temporal_slack")
        )
        comp_methods.append(("Evolved_No_WaitProxy", no_wait_fn))
    comp_methods.extend(
        [
            ("Symmetric_PAM", symmetric_pam_decompose),
            ("Best_Gen0_Seed", best_gen0_fn),
        ]
    )
    for inst in cairo_suite:
        n_cust = inst.num_customers
        mono_limit = mono_limits.get(n_cust, 4.0)
        for m_name, fn in comp_methods:
            sol = _evaluate_method_on_instance(
                instance=inst,
                method_name=m_name,
                heuristic_fn=fn,
                backend="ortools",
                mono_limit=mono_limit,
                max_workers=max_workers,
                seed=seed,
                settings=settings,
            )
            rec = sol.to_summary_dict()
            rec["scale"] = n_cust
            if m_name == "Best_Gen0_Seed":
                rec["gen0_seed_name"] = best_gen0_name
            comp_records.append(rec)

    # -------------------------------------------------------------------------
    # 4. Multi-Thread Parallel Scaling at N=1000 (W in {1, 4, 8, 16})
    # -------------------------------------------------------------------------
    avail_threads = os.cpu_count() or 4
    thread_counts = [w for w in (1, 4, 8, 16) if w <= avail_threads]
    n1000_suite = [inst for inst in cairo_suite if inst.num_customers == 1000]
    logger.info(
        "=== Ablation 4: Multi-Thread Scaling at N=1000 across W=%s (n=%d instances) ===",
        thread_counts,
        len(n1000_suite),
    )
    thread_records: list[dict[str, Any]] = []
    fixed_sub_limit = 1.0  # Fixed per-cluster quality budget to isolate parallel wall-clock speedup
    for inst in n1000_suite:
        t0 = time.perf_counter()
        clusters = cairo_fn(
            inst.num_nodes,
            inst.demands.copy(),
            int(inst.vehicle_capacity),
            inst.time_windows.copy(),
            inst.service_times.copy(),
            inst.travel_time_matrix.copy(),
        )
        decomp_sec = time.perf_counter() - t0
        for w in thread_counts:
            for backend_name in ("ortools", "pyvrp"):
                if backend_name == "pyvrp":
                    sol = solve_decomposed_pyvrp(
                        instance=inst,
                        clusters=clusters,
                        method_name=f"Ours_PyVRP_W{w}",
                        time_limit_per_cluster=fixed_sub_limit,
                        max_workers=w,
                        decomposition_runtime_sec=decomp_sec,
                        seed=seed,
                        settings=settings,
                    )
                else:
                    sol = solve_decomposed(
                        instance=inst,
                        clusters=clusters,
                        method_name=f"Ours_ORTools_W{w}",
                        time_limit_per_cluster=fixed_sub_limit,
                        max_workers=w,
                        decomposition_runtime_sec=decomp_sec,
                        settings=settings,
                    )
                rec = sol.to_summary_dict()
                rec["scale"] = 1000
                rec["threads"] = w
                rec["backend"] = backend_name
                rec["per_cluster_limit_sec"] = fixed_sub_limit
                thread_records.append(rec)

    out_path = dirs["processed_dir"] / "ablation_results.json"
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "hardware": {
                    "cpu_logical": avail_threads,
                    "processor": platform.processor(),
                    "os": platform.platform(),
                },
                "best_gen0_seed_name": best_gen0_name,
                "pure_osrm_ablation": pure_osrm_records,
                "poi_surge_ablation": poi_records,
                "component_ablation": comp_records,
                "thread_scaling": thread_records,
            },
            handle,
            indent=2,
        )
    logger.info("Saved all ablation and stress-test results to %s", out_path)


if __name__ == "__main__":
    main()
