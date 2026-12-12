"""PyVRP (Hybrid Genetic Search / HGS) CVRPTW solver wrapper for monolithic & decomposed runs.

References:
  - N. A. Wouda, L. Lan, and W. Kool, "PyVRP: A high-performance VRP solver package,"
    INFORMS Journal on Computing, vol. 36, no. 4, pp. 943-955, 2024.
  - T. Vidal, "Hybrid Genetic Search for the CVRP: Open-Source Implementation and SWAP*
    Neighborhood," Computers & Operations Research, vol. 140, p. 105643, 2022.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pyvrp
from pyvrp import Client, Depot, Location, ProblemData, VehicleType
from pyvrp.stop import MaxRuntime

from src.data_pipeline.instance_schema import VRPInstance, VRPSolution
from src.solver.evaluator import (
    compute_global_vehicle_fixed_cost,
    evaluate_solution,
    validate_partition,
)

# Integer scaling factor matching OR-Tools (0.001 precision, int64/PenaltyManager safe,
# paired with conservative ceil/floor rounding for guaranteed float64 feasibility)
TIME_SCALE: int = 1000


def solve_single_subproblem_pyvrp(
    instance: VRPInstance,
    customer_nodes: list[int],
    time_limit_sec: float = 1.5,
    seed: int = 42,
) -> tuple[list[list[int]], list[int]]:
    """Solve CVRPTW for a single cluster of global customer IDs using PyVRP (HGS).

    Uses PyVRP's native directed asymmetric matrix representation (`distance_matrices` and
    `duration_matrices` both set to the scaled asymmetric travel-time matrix) with
    `unit_distance_cost=1` and `unit_duration_cost=0`, so HGS directly minimizes total
    asymmetric travel time subject to exact vehicle capacities and hard time windows.
    """
    if not customer_nodes:
        return [], []

    local_to_global: list[int] = [0] + [int(c) for c in customer_nodes]
    sub_n = len(local_to_global)
    k_customers = sub_n - 1

    idx_arr = np.asarray(local_to_global, dtype=np.int64)
    sub_time = instance.travel_time_matrix[np.ix_(idx_arr, idx_arr)]
    sub_coords = instance.coords[idx_arr]
    sub_demands = instance.demands[idx_arr]
    sub_tw = instance.time_windows[idx_arr]
    sub_service = instance.service_times[idx_arr]

    # Conservative rounding matching OR-Tools: ceil durations/service/ready, floor due
    scaled_travel = np.ceil(sub_time * TIME_SCALE - 1e-9).astype(np.int64)
    np.fill_diagonal(scaled_travel, 0)
    scaled_service = np.ceil(sub_service * TIME_SCALE - 1e-9).astype(np.int64)
    scaled_tw = np.empty_like(sub_tw, dtype=np.int64)
    scaled_tw[:, 0] = np.ceil(sub_tw[:, 0] * TIME_SCALE - 1e-9).astype(np.int64)
    scaled_tw[:, 1] = np.floor(sub_tw[:, 1] * TIME_SCALE + 1e-9).astype(np.int64)
    horizon_int = int(scaled_tw[0, 1])

    # Integer coordinates for PyVRP Location metadata (routing costs come solely from scaled_travel)
    coords_int = np.rint(sub_coords * 10000.0).astype(np.int64)
    locations = [
        Location(x=int(coords_int[i, 1]), y=int(coords_int[i, 0])) for i in range(sub_n)
    ]

    depots = [
        Depot(
            location=0,
            tw_early=int(scaled_tw[0, 0]),
            tw_late=horizon_int,
        )
    ]

    clients = [
        Client(
            location=i,
            delivery=[int(sub_demands[i])],
            service_duration=int(scaled_service[i]),
            tw_early=int(max(0, scaled_tw[i, 0])),
            tw_late=int(max(int(scaled_tw[i, 0]), min(horizon_int, scaled_tw[i, 1]))),
            required=True,
        )
        for i in range(1, sub_n)
    ]

    # Global per-vehicle fixed cost computed from the full instance (matching OR-Tools)
    # so monolithic and decomposed runs optimize the exact same objective function.
    scaled_fixed = compute_global_vehicle_fixed_cost(
        instance=instance,
        time_scale=TIME_SCALE,
        min_fixed_cost_unscaled=15.0,
    )

    vehicle_types = [
        VehicleType(
            num_available=k_customers,
            capacity=[int(instance.vehicle_capacity)],
            start_depot=0,
            end_depot=0,
            fixed_cost=scaled_fixed,
            tw_early=int(scaled_tw[0, 0]),
            tw_late=horizon_int,
            unit_distance_cost=1,
            unit_duration_cost=0,
        )
    ]

    data = ProblemData(
        locations=locations,
        clients=clients,
        depots=depots,
        vehicle_types=vehicle_types,
        distance_matrices=[scaled_travel],
        duration_matrices=[scaled_travel],
    )

    result = pyvrp.solve(
        data,
        stop=MaxRuntime(max(0.1, float(time_limit_sec))),
        seed=int(seed),
        collect_stats=False,
        display=False,
    )

    if result.best is None:
        return [], list(customer_nodes)

    routes_global: list[list[int]] = []
    visited_global: set[int] = set()

    for route in result.best.routes():
        cust_global: list[int] = []
        for activity in route:
            if activity.is_client():
                local_loc = int(data.client(activity.idx).location)
                g_node = local_to_global[local_loc]
                cust_global.append(g_node)
                visited_global.add(g_node)
        if cust_global:
            routes_global.append([0] + cust_global + [0])

    dropped = [c for c in customer_nodes if c not in visited_global]
    return routes_global, dropped


def solve_monolithic_pyvrp(
    instance: VRPInstance,
    time_limit_sec: float = 5.0,
    seed: int = 42,
    settings: dict[str, Any] | None = None,
) -> VRPSolution:
    """Solve the entire VRPInstance monolithically with PyVRP (Hybrid Genetic Search)."""
    solver_cfg = settings.get("solver", {}) if settings else {}
    alpha = float(solver_cfg.get("runtime_penalty_alpha", 150.0))
    drop_pen = float(solver_cfg.get("drop_node_penalty", 1_000_000.0))
    tw_pen = float(solver_cfg.get("tw_violation_penalty_weight", 50_000.0))

    all_customers = list(range(1, instance.num_nodes))
    t0 = time.perf_counter()
    routes, _dropped = solve_single_subproblem_pyvrp(
        instance=instance,
        customer_nodes=all_customers,
        time_limit_sec=time_limit_sec,
        seed=seed,
    )
    elapsed = time.perf_counter() - t0

    return evaluate_solution(
        instance=instance,
        routes=routes,
        clusters=[all_customers],
        method_name="Monolithic_PyVRP_HGS",
        runtime_sec=elapsed,
        decomposition_runtime_sec=0.0,
        solver_runtime_sec=elapsed,
        runtime_penalty_alpha=alpha,
        drop_node_penalty=drop_pen,
        tw_violation_penalty_weight=tw_pen,
    )


def solve_decomposed_pyvrp(
    instance: VRPInstance,
    clusters: list[list[int]],
    method_name: str = "Ours_ABSM_PyVRP",
    time_limit_per_cluster: float = 1.0,
    max_workers: int = 4,
    decomposition_runtime_sec: float = 0.0,
    seed: int = 42,
    settings: dict[str, Any] | None = None,
) -> VRPSolution:
    """Solve decomposed clusters concurrently via PyVRP (HGS) and independently evaluate."""
    is_valid, reason = validate_partition(clusters, instance.num_nodes)
    if not is_valid:
        raise ValueError(f"Invalid cluster partition for {method_name}: {reason}")

    solver_cfg = settings.get("solver", {}) if settings else {}
    alpha = float(solver_cfg.get("runtime_penalty_alpha", 150.0))
    drop_pen = float(solver_cfg.get("drop_node_penalty", 1_000_000.0))
    tw_pen = float(solver_cfg.get("tw_violation_penalty_weight", 50_000.0))

    t0 = time.perf_counter()
    all_routes: list[list[int]] = []

    effective_workers = max(1, min(max_workers, len(clusters)))
    if effective_workers == 1:
        for idx, cluster in enumerate(clusters):
            sub_routes, _ = solve_single_subproblem_pyvrp(
                instance=instance,
                customer_nodes=cluster,
                time_limit_sec=time_limit_per_cluster,
                seed=seed + idx,
            )
            all_routes.extend(sub_routes)
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            futures = [
                executor.submit(
                    solve_single_subproblem_pyvrp,
                    instance,
                    cluster,
                    time_limit_per_cluster,
                    seed + idx,
                )
                for idx, cluster in enumerate(clusters)
            ]
            for fut in as_completed(futures):
                sub_routes, _ = fut.result()
                all_routes.extend(sub_routes)

    solver_elapsed = time.perf_counter() - t0
    total_elapsed = decomposition_runtime_sec + solver_elapsed

    return evaluate_solution(
        instance=instance,
        routes=all_routes,
        clusters=clusters,
        method_name=method_name,
        runtime_sec=total_elapsed,
        decomposition_runtime_sec=decomposition_runtime_sec,
        solver_runtime_sec=solver_elapsed,
        runtime_penalty_alpha=alpha,
        drop_node_penalty=drop_pen,
        tw_violation_penalty_weight=tw_pen,
    )
