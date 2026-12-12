"""Auto-exported standalone deterministic CVRPTW decomposition heuristic.

Domain:            cairo_osrm
Candidate Name:    gem_lite_g7_mut_6_46
Discovered Gen:    7
Operator:          mutation
Validation Fit:    167838.780
Mean Travel Time:  167531.557
Mean Vehicles:     39.75
Feasibility Rate:  100.0%
Exported UTC:      2026-12-12T14:24:18Z

Zero-LLM-latency production deployment artifact.
"""

import math
import numpy as np


def decompose_orders(
    num_nodes: int,
    demands: np.ndarray,
    vehicle_capacity: int,
    time_windows: np.ndarray,      # shape (N, 2) -> [early, late]
    service_times: np.ndarray,     # shape (N,)
    travel_time_matrix: np.ndarray # shape (N, N) asymmetric
) -> list[list[int]]:
    """
    Optimized Asymmetric TD-CVRPTW decomposition heuristic for Cairo OSRM.
    Integrates true asymmetric insertion detours, Clark-Wright savings, and
    balanced robust cluster partitioning.
    """
    num_customers = num_nodes - 1
    if num_customers <= 0:
        return []

    target_size = max(25, min(42, int(round(math.sqrt(num_customers) * 2.2))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    T = travel_time_matrix
    t_fwd = T[1:, 1:]
    t_dep = T[0, 1:]
    t_arr = T[1:, 0]

    sym_t = 0.5 * (t_fwd + t_fwd.T)
    asym_diff = np.abs(t_fwd - t_fwd.T)
    s_mat = t_arr[:, None] + t_dep[None, :] - t_fwd

    # Vectorized true asymmetric insertion detour proxy: T[i,j] + T[j,k] - T[i,k]
    min_out = np.min(t_fwd, axis=1, keepdims=True)
    min_in = np.min(t_fwd, axis=0, keepdims=True)
    detour_proxy = np.maximum(0.0, min_out + min_in - sym_t)

    # Blended asymmetric distance metric preserving directional flow and savings
    combined_t = sym_t + 0.15 * asym_diff - 0.1 * s_mat + 0.03 * detour_proxy
    np.fill_diagonal(combined_t, 0.0)

    # Deterministic medoid initialization via farthest point traversal
    medoids = [int(np.argmax(t_dep))]
    min_d = combined_t[:, medoids[0]].copy()
    min_d[medoids[0]] = -1e18
    for _ in range(1, k):
        nxt = int(np.argmax(min_d))
        medoids.append(nxt)
        min_d = np.minimum(min_d, combined_t[:, nxt])
        for m in medoids:
            min_d[m] = -1e18

    # K-Medoids optimization iterations with vectorized cost calculation
    labels = np.argmin(combined_t[:, medoids], axis=1)
    for _ in range(10):
        changed = False
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size == 0:
                continue
            intra = np.sum(combined_t[np.ix_(idx, idx)], axis=1)
            new_m = int(idx[int(np.argmin(intra))])
            if new_m != medoids[c]:
                medoids[c] = new_m
                changed = True
        new_labels = np.argmin(combined_t[:, medoids], axis=1)
        if np.array_equal(new_labels, labels) and not changed:
            break
        labels = new_labels

    max_sz = int(math.ceil(target_size * 1.35))
    clusters: list[list[int]] = []
    for c in range(k):
        members = [int(i + 1) for i in np.flatnonzero(labels == c)]
        if not members:
            continue
        members.sort(key=lambda u: (float(time_windows[u, 0]), float(T[0, u])))
        if len(members) <= max_sz:
            clusters.append(members)
        else:
            n_chunks = int(math.ceil(len(members) / max_sz))
            chunk_sz = int(math.ceil(len(members) / n_chunks))
            for s in range(0, len(members), chunk_sz):
                clusters.append(members[s : s + chunk_sz])

    min_sz = max(15, target_size // 2)
    while len(clusters) > 1:
        lens = [len(c) for c in clusters]
        min_len_idx = int(np.argmin(lens))
        if lens[min_len_idx] >= min_sz:
            break
        small = clusters.pop(min_len_idx)
        s_idx = np.asarray([u - 1 for u in small], dtype=int)
        best_t = 0
        best_v = float("inf")
        for idx, other in enumerate(clusters):
            o_idx = np.asarray([u - 1 for u in other], dtype=int)
            val = float(np.mean(combined_t[np.ix_(s_idx, o_idx)]))
            cap_check = sum(demands[u] for u in other) + sum(demands[u] for u in small)
            if cap_check > vehicle_capacity * 1.15:
                val += 1e7
            if val < best_v:
                best_v = val
                best_t = idx
        clusters[best_t].extend(small)
        clusters[best_t].sort(key=lambda u: (float(time_windows[u, 0]), float(T[0, u])))

    # Strict coverage enforcement of 1..num_nodes-1 without duplicates or missing nodes
    seen = set()
    cleaned_result = []
    for cl in clusters:
        valid_cl = [int(n) for n in cl if 1 <= n < num_nodes and n not in seen]
        for n in valid_cl:
            seen.add(n)
        if valid_cl:
            cleaned_result.append(valid_cl)

    missed = [n for n in range(1, num_nodes) if n not in seen]
    if missed:
        if cleaned_result:
            cleaned_result[0].extend(missed)
        else:
            cleaned_result.append(missed)

    return [c for c in cleaned_result if c]
