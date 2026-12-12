"""Auto-exported standalone deterministic CVRPTW decomposition heuristic.

Domain:            cairo_osrm
Candidate Name:    gem_lite_g9_mut_5_59
Discovered Gen:    9
Operator:          mutation
Validation Fit:    129407.766
Mean Travel Time:  129158.753
Mean Vehicles:     29.33
Feasibility Rate:  100.0%
Exported UTC:      2026-12-12T10:45:00Z

Zero-LLM-latency production deployment artifact.
"""

import math
import numpy as np


def decompose_orders(
    num_nodes: int,
    demands: np.ndarray,
    vehicle_capacity: int,
    time_windows: np.ndarray,
    service_times: np.ndarray,
    travel_time_matrix: np.ndarray,
) -> list[list[int]]:
    """Optimized Asymmetric TD-CVRPTW decomposition heuristic combining

    robust asymmetric medoid initialization, asymmetric savings, directed
    travel times, asymmetric insertion detours, soft temporal slacks, and strict
    size/capacity balancing.
    """
    num_customers = num_nodes - 1
    if num_customers <= 0:
        return []

    target_size = max(28, min(40, int(round(math.sqrt(num_customers) * 2.3))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    T = travel_time_matrix
    t_to_0 = T[1:, 0]
    t_from_0 = T[0, 1:]
    sub_T = T[1:, 1:]

    # Asymmetric Clarke-Wright savings
    savings = t_to_0[:, None] + t_from_0[None, :] - sub_T
    np.fill_diagonal(savings, 0.0)

    # Asymmetric return penalty & base cost
    return_penalty = np.abs(t_to_0[:, None] - t_from_0[None, :]) * 0.15
    asym_cost = sub_T + return_penalty

    # Soft temporal slack/violation proxy: early_j - (early_i + service_i + T[i,j])
    early = time_windows[1:, 0]
    service = service_times[1:]
    dep_i = early + service
    temporal_slack = np.maximum(0.0, early[None, :] - (dep_i[:, None] + sub_T))
    
    # Combined refined affinity incorporating asymmetric cost, savings, and temporal slack
    affinity = asym_cost - 0.2 * savings + 0.05 * temporal_slack

    # Medoid initialization using furthest point heuristic on depot-centered distance
    depot_dist = t_from_0 + t_to_0
    medoids = [int(np.argmax(depot_dist))]
    min_d = affinity[:, medoids[0]].copy()
    min_d[medoids[0]] = -1e18
    for _ in range(1, k):
        nxt = int(np.argmax(min_d))
        medoids.append(nxt)
        min_d = np.minimum(min_d, affinity[:, nxt])
        for m in medoids:
            min_d[m] = -1e18

    # K-medoids assignment & update loop
    cost_to_seeds = np.zeros((num_customers, k), dtype=np.float64)
    for c_idx, s in enumerate(medoids):
        cost_to_seeds[:, c_idx] = affinity[:, s]

    labels = np.argmin(cost_to_seeds, axis=1)

    for _ in range(8):
        changed = False
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size == 0:
                continue
            intra = np.sum(affinity[np.ix_(idx, idx)], axis=1)
            new_m = int(idx[int(np.argmin(intra))])
            if new_m != medoids[c]:
                medoids[c] = new_m
                changed = True

        for c_idx, s in enumerate(medoids):
            cost_to_seeds[:, c_idx] = affinity[:, s]
        new_labels = np.argmin(cost_to_seeds, axis=1)
        if np.array_equal(new_labels, labels) and not changed:
            break
        labels = new_labels

    max_sz = int(math.ceil(target_size * 1.35))
    clusters: list[list[int]] = []

    for c in range(k):
        members = [int(i + 1) for i in np.flatnonzero(labels == c)]
        if not members:
            continue
        dem = int(np.sum(demands[members]))
        if len(members) <= max_sz and dem <= vehicle_capacity * 1.4:
            clusters.append(members)
        else:
            members.sort(key=lambda u: float(time_windows[u, 0]))
            n_chunks = int(math.ceil(len(members) / max_sz))
            chunk_sz = int(math.ceil(len(members) / n_chunks))
            for s in range(0, len(members), chunk_sz):
                clusters.append(members[s : s + chunk_sz])

    # Fragment absorption to eliminate tiny clusters (< 12 customers)
    min_sz = 12
    while len(clusters) > 1:
        small_indices = [i for i, c in enumerate(clusters) if len(c) < min_sz]
        if not small_indices:
            break
        si = small_indices[0]
        small = clusters.pop(si)
        s_idx = np.asarray([u - 1 for u in small], dtype=int)

        best_t = -1
        best_v = float("inf")
        for idx, other in enumerate(clusters):
            o_idx = np.asarray([u - 1 for u in other], dtype=int)
            val = float(np.mean(affinity[np.ix_(s_idx, o_idx)]))
            if val < best_v:
                best_v = val
                best_t = idx

        if best_t != -1:
            clusters[best_t].extend(small)
        else:
            clusters.append(small)
            break

    seen = set()
    clean_clusters = []
    for cluster in clusters:
        valid_members = []
        for u in cluster:
            if 1 <= u <= num_customers and u not in seen:
                seen.add(u)
                valid_members.append(int(u))
        if valid_members:
            clean_clusters.append(valid_members)

    missing = [u for u in range(1, num_nodes) if u not in seen]
    if missing:
        if clean_clusters:
            clean_clusters[0].extend(missing)
        else:
            clean_clusters.append(missing)

    return clean_clusters
