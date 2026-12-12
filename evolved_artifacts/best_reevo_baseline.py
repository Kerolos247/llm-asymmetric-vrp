"""Auto-exported standalone deterministic CVRPTW decomposition heuristic.

Domain:            cairo_osrm
Candidate Name:    gem_lite_g10_mut_2_60
Discovered Gen:    10
Operator:          mutation
Validation Fit:    168387.466
Mean Travel Time:  168025.068
Mean Vehicles:     40.00
Feasibility Rate:  100.0%
Exported UTC:      2026-12-12T14:48:43Z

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
    """Optimized Asymmetric TD-CVRPTW Decomposer for Greater Cairo & Giza.

    Combines directed Clarke-Wright savings integration with robust asymmetric
    travel time blending, K-Medoids (PAM) clustering, chronological splitting,
    and capacity/time-aware fragment absorption.
    """
    num_customers = num_nodes - 1
    if num_customers <= 0:
        return []

    target_size = max(28, min(42, int(round(math.sqrt(num_customers) * 2.5))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    # Asymmetric travel time blending optimized for Cairo's road network
    sym_t = 0.5 * (travel_time_matrix + travel_time_matrix.T)
    asym_t = 0.65 * sym_t + 0.35 * travel_time_matrix
    np.fill_diagonal(asym_t, 0.0)
    sub = asym_t[1:, 1:]

    # Directed Clarke-Wright savings matrix for cluster cohesion & return/depot links
    t_i0 = travel_time_matrix[1:, 0]
    t_0j = travel_time_matrix[0, 1:]
    savings = t_i0[:, None] + t_0j[None, :] - sub
    max_sav = np.max(savings) if np.max(savings) > 0 else 1.0
    
    # Base sub_cost balancing asymmetric distance and scaled savings
    sub_cost = sub - 0.25 * (sub.max() / max_sav) * savings

    # Mild time-window compatibility term without hard penalties
    tw_early = time_windows[1:, 0]
    tw_diff = np.abs(tw_early[:, None] - tw_early[None, :])
    max_tw = np.max(tw_diff) if np.max(tw_diff) > 0 else 1.0
    sub_cost += 0.03 * (sub.max() / max_tw) * tw_diff

    # K-Medoids initialization using max distance from depot
    medoids = [int(np.argmax(asym_t[0, 1:]))]
    min_d = sub_cost[:, medoids[0]].copy()
    min_d[medoids[0]] = -1e18
    for _ in range(1, k):
        nxt = int(np.argmax(min_d))
        medoids.append(nxt)
        min_d = np.minimum(min_d, sub_cost[:, nxt])
        for m in medoids:
            min_d[m] = -1e18

    # K-Medoids refinement loop (PAM)
    labels = np.argmin(sub_cost[:, medoids], axis=1)
    for _ in range(12):
        changed = False
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size == 0:
                continue
            intra = np.sum(sub_cost[np.ix_(idx, idx)], axis=1)
            new_m = int(idx[int(np.argmin(intra))])
            if new_m != medoids[c]:
                medoids[c] = new_m
                changed = True
        new_labels = np.argmin(sub_cost[:, medoids], axis=1)
        if np.array_equal(new_labels, labels) and not changed:
            break
        labels = new_labels

    max_sz = int(math.ceil(target_size * 1.35))
    clusters: list[list[int]] = []
    for c in range(k):
        members = [int(i + 1) for i in np.flatnonzero(labels == c)]
        if not members:
            continue
        # Enforce size limits by splitting oversized clusters chronologically
        if len(members) <= max_sz:
            clusters.append(members)
        else:
            members.sort(key=lambda u: float(time_windows[u, 0]))
            n_chunks = int(math.ceil(len(members) / max_sz))
            chunk_sz = int(math.ceil(len(members) / n_chunks))
            for s in range(0, len(members), chunk_sz):
                clusters.append(members[s : s + chunk_sz])

    # Clean up small leftover fragments by absorbing into closest compatible cluster
    min_sz = min(10, max(2, target_size // 3))
    while len(clusters) > 1 and min(len(c) for c in clusters) < min_sz:
        si = int(np.argmin([len(c) for c in clusters]))
        small = clusters.pop(si)
        s_idx = np.asarray([u - 1 for u in small], dtype=int)
        best_t = 0
        best_v = float("inf")
        s_demand = int(np.sum(demands[small]))
        s_mean_tw = float(np.mean(time_windows[small, 0]))

        for idx, other in enumerate(clusters):
            o_idx = np.asarray([u - 1 for u in other], dtype=int)
            val = float(np.mean(sub_cost[np.ix_(s_idx, o_idx)]))

            # Temporal slack and capacity headroom check
            o_demand = int(np.sum(demands[other]))
            if o_demand + s_demand > 2.0 * vehicle_capacity:
                val += 1e6

            o_mean_tw = float(np.mean(time_windows[other, 0]))
            val += 0.02 * abs(s_mean_tw - o_mean_tw)

            if val < best_v:
                best_v = val
                best_t = idx
        clusters[best_t].extend(small)

    return [c for c in clusters if c]
