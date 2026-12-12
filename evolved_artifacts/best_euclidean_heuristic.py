"""Auto-exported standalone deterministic CVRPTW decomposition heuristic.

Domain:            euclidean
Candidate Name:    gem_lite_g10_mut_1_59
Discovered Gen:    10
Operator:          mutation
Validation Fit:    6341.063
Mean Travel Time:  6005.950
Mean Vehicles:     34.00
Feasibility Rate:  100.0%
Exported UTC:      2026-12-12T08:05:10Z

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
    """Optimized CVRPTW decomposition heuristic combining spatial-temporal K-Means seeding,
    capacity-aware greedy expansion with Clarke-Wright savings, insertion detours, and robust fragment absorption.
    """
    num_customers = num_nodes - 1
    if num_customers <= 0:
        return []

    sym_t = 0.5 * (travel_time_matrix + travel_time_matrix.T)
    
    target_size = max(25, min(42, int(round(math.sqrt(num_customers) * 2.2))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    n_land = min(12, num_customers)
    landmarks = np.linspace(1, num_customers, n_land, dtype=int)
    spatial_feat = sym_t[1:, landmarks].astype(np.float64)
    spatial_std = np.std(spatial_feat, axis=0)
    spatial_std[spatial_std < 1e-6] = 1.0
    spatial_feat = (spatial_feat - np.mean(spatial_feat, axis=0)) / spatial_std

    tw_mid = 0.5 * (time_windows[1:, 0] + time_windows[1:, 1])
    tw_std = float(np.std(tw_mid))
    if tw_std < 1e-6:
        tw_std = 1.0
    tw_norm = ((tw_mid - np.mean(tw_mid)) / tw_std)[:, None] * 1.5
    features = np.hstack([spatial_feat, tw_norm])

    centroids = np.zeros((k, features.shape[1]), dtype=np.float64)
    centroids[0] = features[int(np.argmax(sym_t[0, 1:]))]
    for c_idx in range(1, k):
        d2 = np.min(np.sum((features[:, None, :] - centroids[None, :c_idx, :]) ** 2, axis=-1), axis=1)
        centroids[c_idx] = features[int(np.argmax(d2))]

    labels = np.zeros(num_customers, dtype=int)
    for _ in range(15):
        dist_sq = np.sum((features[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
        new_labels = np.argmin(dist_sq, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c_idx in range(k):
            mask = labels == c_idx
            if np.any(mask):
                centroids[c_idx] = np.mean(features[mask], axis=0)

    d_depot = sym_t[0, :]
    savings = d_depot[:, None] + d_depot[None, :] - sym_t
    max_saving = float(np.max(np.abs(savings)))
    if max_saving < 1e-6:
        max_saving = 1.0

    tw_early = time_windows[:, 0]
    tw_late = time_windows[:, 1]
    horizon = float(max(np.max(tw_late), 1.0))

    unassigned = np.ones(num_nodes, dtype=bool)
    unassigned[0] = False

    clusters: list[list[int]] = []
    max_cluster_size = int(math.ceil(target_size * 1.35))
    max_demand_cap = int(2.5 * vehicle_capacity)

    buckets: list[list[int]] = [[] for _ in range(k)]
    for i, lbl in enumerate(labels):
        buckets[int(lbl)].append(i + 1)

    for bucket in buckets:
        if not bucket:
            continue
        bucket.sort(key=lambda u: float(tw_early[u]))
        
        while bucket:
            seed = None
            for u in bucket:
                if unassigned[u]:
                    seed = u
                    break
            if seed is None:
                break
                
            cluster = [seed]
            unassigned[seed] = False
            current_demand = int(demands[seed])
            bucket.remove(seed)

            while len(cluster) < max_cluster_size:
                rem = [u for u in bucket if unassigned[u]]
                if not rem:
                    break
                rem_arr = np.array(rem, dtype=int)
                last_node = cluster[-1]

                dist_to_rem = sym_t[last_node, rem_arr]
                saving_to_rem = savings[last_node, rem_arr]

                if len(cluster) >= 2:
                    first_node = cluster[0]
                    detour = sym_t[last_node, rem_arr] + sym_t[rem_arr, first_node] - sym_t[last_node, first_node]
                else:
                    detour = dist_to_rem

                arrival_time = tw_early[last_node] + service_times[last_node] + dist_to_rem
                time_feasible = arrival_time <= tw_late[rem_arr]
                waiting_time = np.maximum(0.0, tw_early[rem_arr] - arrival_time)

                mean_dist = float(np.mean(dist_to_rem))
                if mean_dist < 1e-6:
                    mean_dist = 1.0

                dist_score = dist_to_rem / mean_dist
                detour_score = detour / mean_dist
                wait_score = waiting_time / horizon
                saving_score = -saving_to_rem / max_saving
                feas_penalty = np.where(time_feasible, 0.0, 100.0)

                total_score = dist_score + 0.4 * detour_score + 0.4 * wait_score + 0.3 * saving_score + feas_penalty
                best_idx = int(np.argmin(total_score))
                nxt = int(rem_arr[best_idx])

                if current_demand + demands[nxt] > max_demand_cap and len(cluster) >= 15:
                    break

                cluster.append(nxt)
                unassigned[nxt] = False
                current_demand += int(demands[nxt])
                if nxt in bucket:
                    bucket.remove(nxt)

            clusters.append(cluster)

    leftovers = np.flatnonzero(unassigned)
    if leftovers.size > 0:
        if not clusters:
            clusters.append(list(map(int, leftovers)))
        else:
            for node in leftovers:
                best_c_idx = 0
                min_d = float('inf')
                for idx, c in enumerate(clusters):
                    d = sym_t[node, c[-1]]
                    if d < min_d:
                        min_d = d
                        best_c_idx = idx
                clusters[best_c_idx].append(int(node))

    valid_clusters = []
    fragments = []

    for c in clusters:
        if len(c) < 10:
            fragments.extend(c)
        else:
            valid_clusters.append(c)

    if fragments:
        if not valid_clusters:
            valid_clusters.append(fragments)
        else:
            for f in fragments:
                best_c_idx = 0
                min_dist = float('inf')
                for idx, c in enumerate(valid_clusters):
                    d = sym_t[f, c[-1]]
                    if d < min_dist:
                        min_dist = d
                        best_c_idx = idx
                valid_clusters[best_c_idx].append(f)

    covered = set()
    cleaned_clusters = []
    excess_threshold = 38
    for c in valid_clusters:
        if len(c) > excess_threshold:
            for i in range(0, len(c), excess_threshold):
                chunk = [
                    int(node)
                    for node in c[i : i + excess_threshold]
                    if node not in covered and 0 < node < num_nodes
                ]
                if chunk:
                    covered.update(chunk)
                    cleaned_clusters.append(chunk)
        else:
            unique_c = []
            for node in c:
                if node not in covered and 0 < node < num_nodes:
                    covered.add(node)
                    unique_c.append(int(node))
            if unique_c:
                cleaned_clusters.append(unique_c)

    missed = set(range(1, num_nodes)) - covered
    for m in missed:
        if cleaned_clusters:
            cleaned_clusters[0].append(int(m))
        else:
            cleaned_clusters.append([int(m)])

    return cleaned_clusters
