"""Google OR-Tools CVRPTW solver for parallel sub-problems and monolithic baselines."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from src.data_pipeline.instance_schema import VRPInstance, VRPSolution
from src.solver.evaluator import (
    compute_global_vehicle_fixed_cost,
    evaluate_solution,
    validate_partition,
)

# Integer scaling factor for OR-Tools int64 transit/time callbacks (0.001 precision,
# PyVRP-compatible without int64/penalty overflow, paired with conservative ceil/floor
# rounding so integer-feasible routes are guaranteed exact IEEE-754 float64 feasible).
TIME_SCALE: int = 1000


def _resolve_first_solution_strategy(name: str) -> int:
    mapping = {
        "PATH_CHEAPEST_ARC": routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC,
        "PARALLEL_CHEAPEST_INSERTION": routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION,
        "LOCAL_CHEAPEST_INSERTION": routing_enums_pb2.FirstSolutionStrategy.LOCAL_CHEAPEST_INSERTION,
        "SAVINGS": routing_enums_pb2.FirstSolutionStrategy.SAVINGS,
        "AUTOMATIC": routing_enums_pb2.FirstSolutionStrategy.AUTOMATIC,
    }
    return mapping.get(
        name.upper(), routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )


def _resolve_metaheuristic(name: str) -> int:
    mapping = {
        "GUIDED_LOCAL_SEARCH": routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH,
        "TABU_SEARCH": routing_enums_pb2.LocalSearchMetaheuristic.TABU_SEARCH,
        "SIMULATED_ANNEALING": routing_enums_pb2.LocalSearchMetaheuristic.SIMULATED_ANNEALING,
        "GREEDY_DESCENT": routing_enums_pb2.LocalSearchMetaheuristic.GREEDY_DESCENT,
        "AUTOMATIC": routing_enums_pb2.LocalSearchMetaheuristic.AUTOMATIC,
    }
    return mapping.get(
        name.upper(), routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )


def solve_single_subproblem(
    instance: VRPInstance,
    customer_nodes: list[int],
    time_limit_sec: float = 1.5,
    first_solution_strategy: str = "PATH_CHEAPEST_ARC",
    local_search_metaheuristic: str = "GUIDED_LOCAL_SEARCH",
    vehicle_fixed_cost_unscaled: float = 15.0,
) -> tuple[list[list[int]], list[int]]:
    """Solve CVRPTW for a single cluster of global customer IDs using OR-Tools.

    Returns (global_routes, dropped_global_nodes).
    """
    if not customer_nodes:
        return [], []

    # Local node 0 is depot 0; local 1..k map to global customer_nodes
    local_to_global: list[int] = [0] + [int(c) for c in customer_nodes]
    sub_n = len(local_to_global)
    k_customers = sub_n - 1

    idx_arr = np.asarray(local_to_global, dtype=np.int64)
    sub_time = instance.travel_time_matrix[np.ix_(idx_arr, idx_arr)]
    sub_demands = instance.demands[idx_arr]
    sub_tw = instance.time_windows[idx_arr]
    sub_service = instance.service_times[idx_arr]

    total_demand = int(np.sum(sub_demands[1:]))
    cap = int(instance.vehicle_capacity)
    min_cap_vehicles = max(1, int(math.ceil(total_demand / max(1, cap))))

    # Provide generous vehicle upper bound so tight time windows do not force infeasible drops;
    # vehicle fixed cost gently encourages compact fleets without distorting travel time optimality.
    if k_customers <= 60:
        num_vehicles = k_customers
    else:
        num_vehicles = min(
            k_customers,
            max(min_cap_vehicles * 3 + 4, int(math.ceil(k_customers * 0.45)) + 5),
        )

    # Conservative rounding: ceil durations/service/ready-times, floor due-dates
    # guarantees every integer-feasible solution is strictly feasible in exact float64.
    scaled_travel = np.ceil(sub_time * TIME_SCALE - 1e-9).astype(np.int64)
    np.fill_diagonal(scaled_travel, 0)
    scaled_service = np.ceil(sub_service * TIME_SCALE - 1e-9).astype(np.int64)
    scaled_tw = np.empty_like(sub_tw, dtype=np.int64)
    scaled_tw[:, 0] = np.ceil(sub_tw[:, 0] * TIME_SCALE - 1e-9).astype(np.int64)
    scaled_tw[:, 1] = np.floor(sub_tw[:, 1] * TIME_SCALE + 1e-9).astype(np.int64)
    horizon_int = int(scaled_tw[0, 1])

    # Build routing model
    manager = pywrapcp.RoutingIndexManager(sub_n, num_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    # Arc travel-time cost callback (asymmetric matrix preserved directly!)
    def arc_cost_callback(from_index: int, to_index: int) -> int:
        u = manager.IndexToNode(from_index)
        v = manager.IndexToNode(to_index)
        return int(scaled_travel[u, v])

    cost_callback_idx = routing.RegisterTransitCallback(arc_cost_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(cost_callback_idx)

    # Global per-vehicle fixed cost computed from the full instance (not per-cluster)
    # so monolithic and decomposed solvers optimize the exact same objective function.
    scaled_fixed = compute_global_vehicle_fixed_cost(
        instance=instance,
        time_scale=TIME_SCALE,
        min_fixed_cost_unscaled=vehicle_fixed_cost_unscaled,
    )
    routing.SetFixedCostOfAllVehicles(scaled_fixed)

    # Capacity constraint
    def demand_callback(from_index: int) -> int:
        node = manager.IndexToNode(from_index)
        return int(sub_demands[node])

    demand_cb_idx = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_cb_idx,
        0,
        [cap] * num_vehicles,
        True,
        "Capacity",
    )

    # Time Window constraint (service time at origin u + asymmetric transit u -> v)
    def time_transit_callback(from_index: int, to_index: int) -> int:
        u = manager.IndexToNode(from_index)
        v = manager.IndexToNode(to_index)
        return int(scaled_service[u] + scaled_travel[u, v])

    time_cb_idx = routing.RegisterTransitCallback(time_transit_callback)
    routing.AddDimension(
        time_cb_idx,
        horizon_int,  # Allow waiting before customer's ready time
        horizon_int,  # Max route duration = depot horizon
        False,  # Vehicles may depart depot after t=0 if advantageous
        "Time",
    )
    time_dimension = routing.GetDimensionOrDie("Time")

    for local_node in range(1, sub_n):
        index = manager.NodeToIndex(local_node)
        low = int(max(0, scaled_tw[local_node, 0]))
        high = int(max(low, min(horizon_int, scaled_tw[local_node, 1])))
        time_dimension.CumulVar(index).SetRange(low, high)

    for v_idx in range(num_vehicles):
        start_idx = routing.Start(v_idx)
        end_idx = routing.End(v_idx)
        time_dimension.CumulVar(start_idx).SetRange(int(scaled_tw[0, 0]), horizon_int)
        time_dimension.CumulVar(end_idx).SetRange(int(scaled_tw[0, 0]), horizon_int)

    # Allow dropping nodes only at prohibitive penalty so solver always yields a valid object
    drop_penalty = int(max(10_000_000, horizon_int * 25))
    for local_node in range(1, sub_n):
        routing.AddDisjunction([manager.NodeToIndex(local_node)], drop_penalty)

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = _resolve_first_solution_strategy(
        first_solution_strategy
    )
    search_params.local_search_metaheuristic = _resolve_metaheuristic(
        local_search_metaheuristic
    )
    search_params.time_limit.FromMilliseconds(max(100, int(round(time_limit_sec * 1000.0))))
    search_params.log_search = False

    solution = routing.SolveWithParameters(search_params)
    if solution is None:
        return [], list(customer_nodes)

    routes_global: list[list[int]] = []
    visited_global: set[int] = set()

    for v_idx in range(num_vehicles):
        index = routing.Start(v_idx)
        route_custs: list[int] = []
        while not routing.IsEnd(index):
            local_node = manager.IndexToNode(index)
            if local_node != 0:
                g_node = local_to_global[local_node]
                route_custs.append(g_node)
                visited_global.add(g_node)
            index = solution.Value(routing.NextVar(index))
        if route_custs:
            routes_global.append([0] + route_custs + [0])

    dropped = [c for c in customer_nodes if c not in visited_global]
    return routes_global, dropped


def solve_monolithic(
    instance: VRPInstance,
    time_limit_sec: float = 5.0,
    settings: dict[str, Any] | None = None,
) -> VRPSolution:
    """Solve the entire VRPInstance monolithically with Google OR-Tools."""
    solver_cfg = settings.get("solver", {}) if settings else {}
    fss = str(solver_cfg.get("first_solution_strategy", "PATH_CHEAPEST_ARC"))
    meta = str(solver_cfg.get("local_search_metaheuristic", "GUIDED_LOCAL_SEARCH"))
    alpha = float(solver_cfg.get("runtime_penalty_alpha", 150.0))
    drop_pen = float(solver_cfg.get("drop_node_penalty", 1_000_000.0))
    tw_pen = float(solver_cfg.get("tw_violation_penalty_weight", 50_000.0))

    all_customers = list(range(1, instance.num_nodes))
    t0 = time.perf_counter()
    routes, _dropped = solve_single_subproblem(
        instance=instance,
        customer_nodes=all_customers,
        time_limit_sec=time_limit_sec,
        first_solution_strategy=fss,
        local_search_metaheuristic=meta,
    )
    elapsed = time.perf_counter() - t0

    return evaluate_solution(
        instance=instance,
        routes=routes,
        clusters=[all_customers],
        method_name="Monolithic_OR-Tools",
        runtime_sec=elapsed,
        decomposition_runtime_sec=0.0,
        solver_runtime_sec=elapsed,
        runtime_penalty_alpha=alpha,
        drop_node_penalty=drop_pen,
        tw_violation_penalty_weight=tw_pen,
    )


def solve_decomposed(
    instance: VRPInstance,
    clusters: list[list[int]],
    method_name: str,
    time_limit_per_cluster: float = 1.0,
    max_workers: int = 4,
    decomposition_runtime_sec: float = 0.0,
    settings: dict[str, Any] | None = None,
) -> VRPSolution:
    """Solve decomposed clusters in parallel using OR-Tools and aggregate results."""
    is_valid, reason = validate_partition(clusters, instance.num_nodes)
    if not is_valid:
        raise ValueError(f"Invalid cluster partition for {method_name}: {reason}")

    solver_cfg = settings.get("solver", {}) if settings else {}
    fss = str(solver_cfg.get("first_solution_strategy", "PATH_CHEAPEST_ARC"))
    meta = str(solver_cfg.get("local_search_metaheuristic", "GUIDED_LOCAL_SEARCH"))
    alpha = float(solver_cfg.get("runtime_penalty_alpha", 150.0))
    drop_pen = float(solver_cfg.get("drop_node_penalty", 1_000_000.0))
    tw_pen = float(solver_cfg.get("tw_violation_penalty_weight", 50_000.0))

    t0 = time.perf_counter()
    all_routes: list[list[int]] = []

    effective_workers = max(1, min(max_workers, len(clusters)))
    if effective_workers == 1:
        for cluster in clusters:
            sub_routes, _ = solve_single_subproblem(
                instance=instance,
                customer_nodes=cluster,
                time_limit_sec=time_limit_per_cluster,
                first_solution_strategy=fss,
                local_search_metaheuristic=meta,
            )
            all_routes.extend(sub_routes)
    else:
        # OR-Tools releases the Python GIL in C++ SolveWithParameters, making ThreadPoolExecutor
        # fast, parallel, and free of Windows process-spawn serialization overhead.
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            futures = [
                executor.submit(
                    solve_single_subproblem,
                    instance,
                    cluster,
                    time_limit_per_cluster,
                    fss,
                    meta,
                )
                for cluster in clusters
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
