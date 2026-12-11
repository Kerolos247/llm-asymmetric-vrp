"""Auto-exported standalone deterministic CVRPTW decomposition heuristic.

Domain:            euclidean
Candidate Name:    gem_lite_g11_mut_1_67
Discovered Gen:    11
Operator:          mutation
Validation Fit:    3197.214
Mean Travel Time:  2955.647
Mean Vehicles:     18.75
Feasibility Rate:  100.0%
Exported UTC:      2026-12-11T09:27:13Z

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
    """Optimized CVRPTW Decomposition using well-tuned spatial-temporal features,

    adaptive target sizes, and robust small-cluster absorption.
    """
    num_customers = num_nodes - 1
    if num_customers <= 0:
        return []

    horizon = float(np.max(time_windows[:, 1])) - float(np.min(time_windows[:, 0]))
    span = float(np.mean(time_windows[1:, 1] - time_windows[1:, 0]))
    tightness = span / (horizon + 1e-6)

    target_multiplier = 1.75 if tightness < 0.15 else 2.1
    target_size = max(18, min(32, int(round(math.sqrt(num_customers) * target_multiplier))))
    k = max(2, int(math.ceil(num_customers / target_size)))
    max_cap_cluster = max(vehicle_capacity, int(math.ceil(float(np.sum(demands[1:])) / k * 1.25)))

    sym_t = 0.5 * (travel_time_matrix + travel_time_matrix.T)
    n_land = min(15, num_customers)
    landmarks = np.linspace(1, num_customers, n_land, dtype=int)
    spatial_feat = sym_t[1:, landmarks].astype(np.float64)
    spatial_feat = (spatial_feat - np.mean(spatial_feat, axis=0)) / (np.std(spatial_feat, axis=0) + 1e-6)

    tw_mid = 0.5 * (time_windows[1:, 0] + time_windows[1:, 1])
    tw_norm = ((tw_mid - np.mean(tw_mid)) / (np.std(tw_mid) + 1e-6))[:, None] * 1.45

    tw_slack = time_windows[1:, 1] - time_windows[1:, 0]
    slack_norm = ((tw_slack - np.mean(tw_slack)) / (np.std(tw_slack) + 1e-6))[:, None] * 1.1

    dem_feat = (demands[1:].astype(np.float64) - np.mean(demands[1:])) / (np.std(demands[1:]) + 1e-6)
    features = np.hstack([spatial_feat * 1.25, tw_norm, slack_norm, dem_feat[:, None] * 0.38])

    centroids = np.zeros((k, features.shape[1]), dtype=np.float64)
    centroids[0] = features[int(np.argmax(sym_t[0, 1:]))]
    for c_idx in range(1, k):
        d2 = np.min(np.sum((features[:, None, :] - centroids[None, :c_idx, :]) ** 2, axis=-1), axis=1)
        centroids[c_idx] = features[int(np.argmax(d2))]

    labels = np.zeros(num_customers, dtype=int)
    for _ in range(12):
        dist_sq = np.sum((features[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
        new_labels = np.argmin(dist_sq, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c_idx in range(k):
            mask = labels == c_idx
            if np.any(mask):
                centroids[c_idx] = np.mean(features[mask], axis=0)

    buckets: list[list[int]] = [[] for _ in range(k)]
    for i, lbl in enumerate(labels):
        buckets[int(lbl)].append(i + 1)

    max_size = int(math.ceil(target_size * 1.25))
    clusters: list[list[int]] = []

    for bucket in buckets:
        if not bucket:
            continue
        bucket.sort(key=lambda u: (float(time_windows[u, 0]), float(travel_time_matrix[0, u])))

        current_chunk: list[int] = []
        current_demand = 0
        for u in bucket:
            d = int(demands[u])
            if (len(current_chunk) >= max_size) or (current_demand + d > max_cap_cluster and current_chunk):
                clusters.append(current_chunk)
                current_chunk = [u]
                current_demand = d
            else:
                current_chunk.append(u)
                current_demand += d
        if current_chunk:
            clusters.append(current_chunk)

    min_threshold = 6
    refined_clusters: list[list[int]] = []
    small_pool: list[int] = []
    for c in clusters:
        if len(c) < min_threshold:
            small_pool.extend(c)
        else:
            refined_clusters.append(c)

    if small_pool:
        if not refined_clusters:
            refined_clusters.append(small_pool)
        else:
            for u in small_pool:
                best_idx = 0
                best_dist = float("inf")
                u_feat = features[u - 1]
                for idx, rc in enumerate(refined_clusters):
                    rc_feat_mean = np.mean(features[[node - 1 for node in rc]], axis=0)
                    dist = float(np.sum((u_feat - rc_feat_mean) ** 2))
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = idx
                refined_clusters[best_idx].append(u)

    return [c for c in refined_clusters if c]
