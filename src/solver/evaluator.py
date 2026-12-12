"""Independent CVRPTW feasibility verification, objective scoring, and diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.data_pipeline.instance_schema import VRPInstance, VRPSolution
from src.data_pipeline.cairo_osrm_generator import NILE_LONGITUDE_DIVIDER


def compute_global_vehicle_fixed_cost(
    instance: VRPInstance,
    time_scale: int = 1000,
    min_fixed_cost_unscaled: float = 15.0,
) -> int:
    """Compute a consistent global per-vehicle fixed cost from the full instance.

    Using the full-instance mean depot round-trip leg guarantees that monolithic
    and decomposed sub-solvers (both OR-Tools and PyVRP) optimize the exact same
    objective function rather than cluster-dependent fixed costs.
    """
    t_mat = instance.travel_time_matrix
    min_scaled = int(round(min_fixed_cost_unscaled * time_scale))
    if instance.num_nodes <= 1:
        return min_scaled
    mean_depot_leg = float(np.mean(t_mat[0, 1:] + t_mat[1:, 0])) * 0.5
    return int(max(min_scaled, round(mean_depot_leg * 0.08 * time_scale)))


def validate_partition(clusters: Any, num_nodes: int) -> tuple[bool, str]:
    """Verify that clusters form an exact disjoint partition of customer IDs 1..num_nodes-1."""
    if not isinstance(clusters, (list, tuple)):
        return False, f"Expected list[list[int]], got {type(clusters).__name__}"
    if len(clusters) == 0:
        return False, "Returned empty cluster list."

    expected_customers = set(range(1, num_nodes))
    seen: set[int] = set()

    for c_idx, cluster in enumerate(clusters):
        if not isinstance(cluster, (list, tuple, np.ndarray)):
            return False, f"Cluster {c_idx} is not a sequence: {type(cluster).__name__}"
        if len(cluster) == 0:
            return False, f"Cluster {c_idx} is empty."
        for raw_node in cluster:
            if isinstance(raw_node, bool) or not isinstance(raw_node, (int, np.integer)):
                return False, f"Cluster {c_idx} contains non-integer node: {raw_node!r}"
            node = int(raw_node)
            if node == 0:
                return False, f"Cluster {c_idx} erroneously includes depot 0."
            if node < 1 or node >= num_nodes:
                return False, f"Cluster {c_idx} contains out-of-range node {node} (N={num_nodes})."
            if node in seen:
                return False, f"Duplicate customer node {node} found across clusters."
            seen.add(node)

    missing = expected_customers - seen
    if missing:
        sample = sorted(missing)[:10]
        return False, f"Missing {len(missing)} customer(s), e.g. {sample}."

    return True, "OK"


def evaluate_solution(
    instance: VRPInstance,
    routes: list[list[int]],
    clusters: list[list[int]],
    method_name: str,
    runtime_sec: float,
    decomposition_runtime_sec: float = 0.0,
    solver_runtime_sec: float = 0.0,
    runtime_penalty_alpha: float = 150.0,
    drop_node_penalty: float = 1_000_000.0,
    tw_violation_penalty_weight: float = 50_000.0,
) -> VRPSolution:
    """Evaluate routes directly on exact floating-point matrices and compute diagnostics."""
    t_mat = instance.travel_time_matrix
    d_mat = instance.distance_matrix
    demands = instance.demands
    tw = instance.time_windows
    service = instance.service_times
    cap = int(instance.vehicle_capacity)
    horizon = float(tw[0, 1])

    cleaned_routes: list[list[int]] = []
    visited: set[int] = set()
    duplicate_count = 0

    total_travel_time = 0.0
    total_distance = 0.0
    tw_violation_count = 0
    tw_violation_total = 0.0
    capacity_violation_count = 0

    # Failure & structural diagnostics for LLM reflective evolution
    route_return_asymmetries: list[float] = []
    arc_asymmetries: list[float] = []
    route_wait_times: list[float] = []
    route_slacks: list[float] = []
    nile_crossings_total = 0

    is_cairo = instance.domain == "cairo_osrm"
    is_east_bank = instance.coords[:, 1] >= NILE_LONGITUDE_DIVIDER if is_cairo else None

    for raw_route in routes:
        # Normalize to start and end at depot 0, excluding trivial [0, 0] routes
        cust_seq = [int(n) for n in raw_route if int(n) != 0]
        if not cust_seq:
            continue
        route = [0] + cust_seq + [0]
        cleaned_routes.append(route)

        route_load = 0
        # Initialize each vehicle's optimal depot departure time to align with its
        # first customer's ready time (matching OR-Tools fix_start_cumul_to_zero=False
        # and PyVRP flexible depot departure) so afternoon routes do not accumulate
        # spurious pre-dispatch waiting time.
        first_cust = cust_seq[0]
        opt_depart = max(
            float(tw[0, 0]),
            min(horizon, float(tw[first_cust, 0]) - float(t_mat[0, first_cust])),
        )
        current_time = opt_depart
        route_wait = 0.0
        route_min_slack = float("inf")

        for step_idx in range(len(route) - 1):
            u = route[step_idx]
            v = route[step_idx + 1]

            leg_time = float(t_mat[u, v])
            rev_time = float(t_mat[v, u])
            leg_dist = float(d_mat[u, v])
            total_travel_time += leg_time
            total_distance += leg_dist

            denom = max(leg_time, rev_time, 1e-6)
            arc_asymmetries.append((leg_time - rev_time) / denom)

            if is_cairo and is_east_bank is not None:
                if bool(is_east_bank[u]) != bool(is_east_bank[v]):
                    nile_crossings_total += 1

            arrival = current_time + leg_time

            if v != 0:
                if v in visited:
                    duplicate_count += 1
                visited.add(v)
                route_load += int(demands[v])

                early_v = float(tw[v, 0])
                late_v = float(tw[v, 1])

                if arrival < early_v:
                    route_wait += early_v - arrival
                    service_start = early_v
                else:
                    service_start = arrival

                if service_start > late_v + 1e-3:
                    tw_violation_count += 1
                    tw_violation_total += service_start - late_v
                    route_min_slack = min(route_min_slack, late_v - service_start)
                else:
                    route_min_slack = min(route_min_slack, late_v - service_start)

                current_time = service_start + float(service[v])
            else:
                # Return leg to depot
                if arrival > horizon + 1e-3:
                    tw_violation_count += 1
                    tw_violation_total += arrival - horizon
                return_denom = max(float(t_mat[0, u]), leg_time, 1e-6)
                route_return_asymmetries.append((leg_time - float(t_mat[0, u])) / return_denom)

        if route_load > cap:
            capacity_violation_count += 1

        route_wait_times.append(route_wait)
        if route_min_slack < float("inf"):
            route_slacks.append(route_min_slack)

    all_customers = set(range(1, instance.num_nodes))
    dropped_nodes = sorted(all_customers - visited)
    num_vehicles = len(cleaned_routes)

    is_feasible = (
        len(dropped_nodes) == 0
        and duplicate_count == 0
        and tw_violation_count == 0
        and capacity_violation_count == 0
    )

    # Compute cluster balance metrics
    cluster_sizes = [len(c) for c in clusters] if clusters else [instance.num_customers]
    cluster_demands = (
        [int(np.sum(demands[c])) for c in clusters]
        if clusters
        else [int(np.sum(demands[1:]))]
    )

    objective_score = (
        total_travel_time
        + runtime_penalty_alpha * solver_runtime_sec
        + drop_node_penalty * (len(dropped_nodes) + duplicate_count + capacity_violation_count)
        + tw_violation_penalty_weight * tw_violation_total
    )

    diagnostics: dict[str, Any] = {
        "duplicate_visits": duplicate_count,
        "capacity_violation_count": capacity_violation_count,
        "tw_violation_total": round(tw_violation_total, 3),
        "dropped_rate": len(dropped_nodes) / max(1, instance.num_customers),
        "tw_violation_rate": tw_violation_count / max(1, instance.num_customers),
        "avg_return_leg_asymmetry": (
            float(np.mean(route_return_asymmetries)) if route_return_asymmetries else 0.0
        ),
        "avg_traversed_arc_asymmetry": (
            float(np.mean(arc_asymmetries)) if arc_asymmetries else 0.0
        ),
        "avg_waiting_time_per_route": (
            float(np.mean(route_wait_times)) if route_wait_times else 0.0
        ),
        "avg_min_temporal_slack": float(np.mean(route_slacks)) if route_slacks else 0.0,
        "num_clusters": len(clusters),
        "cluster_size_mean": float(np.mean(cluster_sizes)),
        "cluster_size_std": float(np.std(cluster_sizes)),
        "cluster_demand_std": float(np.std(cluster_demands)),
        "nile_crossings_total": nile_crossings_total,
        "nile_crossings_per_route": (
            nile_crossings_total / max(1, num_vehicles) if is_cairo else 0.0
        ),
    }

    return VRPSolution(
        instance_id=instance.instance_id,
        method_name=method_name,
        routes=cleaned_routes,
        clusters=[list(c) for c in clusters],
        total_travel_time=round(total_travel_time, 3),
        total_distance=round(total_distance, 3),
        num_vehicles=num_vehicles,
        dropped_nodes=dropped_nodes,
        tw_violation_count=tw_violation_count,
        tw_violation_total=round(tw_violation_total, 3),
        capacity_violation_count=capacity_violation_count,
        is_feasible=is_feasible,
        runtime_sec=round(runtime_sec, 4),
        decomposition_runtime_sec=round(decomposition_runtime_sec, 4),
        solver_runtime_sec=round(solver_runtime_sec, 4),
        objective_score=round(objective_score, 3),
        diagnostics=diagnostics,
    )
