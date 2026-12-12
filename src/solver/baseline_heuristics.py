"""Baseline decomposition heuristics and Generation-0 evolutionary seeds.

All heuristics strictly adhere to the plug-and-play signature:
    decompose_orders(
        num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix
    ) -> list[list[int]]
"""

from __future__ import annotations

import math
import numpy as np


def random_partition(
    num_nodes: int,
    demands: np.ndarray,
    vehicle_capacity: int,
    time_windows: np.ndarray,
    service_times: np.ndarray,
    travel_time_matrix: np.ndarray,
) -> list[list[int]]:
    """Deterministic pseudo-random balanced partition baseline."""
    num_customers = num_nodes - 1
    target_size = max(20, min(45, int(round(math.sqrt(num_customers) * 2.2))))
    num_clusters = max(2, int(math.ceil(num_customers / target_size)))

    rng = np.random.default_rng(12345 + num_nodes)
    perm = rng.permutation(np.arange(1, num_nodes, dtype=int)).tolist()

    clusters: list[list[int]] = [[] for _ in range(num_clusters)]
    for idx, node in enumerate(perm):
        clusters[idx % num_clusters].append(int(node))
    return [c for c in clusters if c]


def kmeans_spatial_decompose(
    num_nodes: int,
    demands: np.ndarray,
    vehicle_capacity: int,
    time_windows: np.ndarray,
    service_times: np.ndarray,
    travel_time_matrix: np.ndarray,
) -> list[list[int]]:
    """Symmetric spatial K-Means decomposition using landmark distance embeddings.

    Ignores travel-time asymmetry and time windows by operating solely on the
    symmetricized matrix S = 0.5 * (T + T^T).
    """
    num_customers = num_nodes - 1
    target_size = max(22, min(45, int(round(math.sqrt(num_customers) * 2.2))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    sym_t = 0.5 * (travel_time_matrix + travel_time_matrix.T)
    # Construct deterministic spatial landmark embedding from symmetric travel times
    num_landmarks = min(12, num_customers)
    landmarks = np.linspace(1, num_customers, num_landmarks, dtype=int)
    features = sym_t[1:, landmarks].astype(np.float64)
    col_std = np.std(features, axis=0) + 1e-6
    features = (features - np.mean(features, axis=0)) / col_std

    # Deterministic K-Means++ initialization
    rng = np.random.default_rng(42)
    centroids = np.zeros((k, features.shape[1]), dtype=np.float64)
    first = int(np.argmax(sym_t[0, 1:]))
    centroids[0] = features[first]
    for c_idx in range(1, k):
        dists = np.min(
            np.sum((features[:, None, :] - centroids[None, :c_idx, :]) ** 2, axis=-1),
            axis=1,
        )
        next_idx = int(np.argmax(dists))
        centroids[c_idx] = features[next_idx]

    labels = np.zeros(num_customers, dtype=int)
    for _ in range(18):
        dist_sq = np.sum((features[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
        new_labels = np.argmin(dist_sq, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c_idx in range(k):
            mask = labels == c_idx
            if np.any(mask):
                centroids[c_idx] = np.mean(features[mask], axis=0)
            else:
                centroids[c_idx] = features[int(rng.integers(0, num_customers))]

    # Split oversized clusters so sub-problems remain tractable
    max_cluster_size = int(math.ceil(target_size * 1.45))
    raw_clusters: list[list[int]] = [[] for _ in range(k)]
    for i, lbl in enumerate(labels):
        raw_clusters[int(lbl)].append(i + 1)

    final_clusters: list[list[int]] = []
    for cluster in raw_clusters:
        if not cluster:
            continue
        if len(cluster) <= max_cluster_size:
            final_clusters.append(cluster)
        else:
            for start in range(0, len(cluster), max_cluster_size):
                final_clusters.append(cluster[start : start + max_cluster_size])
    return final_clusters


def symmetric_pam_decompose(
    num_nodes: int,
    demands: np.ndarray,
    vehicle_capacity: int,
    time_windows: np.ndarray,
    service_times: np.ndarray,
    travel_time_matrix: np.ndarray,
) -> list[list[int]]:
    """Symmetric PAM (K-Medoids) baseline on S = 0.5 * (T + T^T).

    Uses the exact same adaptive target cluster cardinality and cluster count k
    as the evolved medoid framework, isolating the contribution of asymmetric
    affinity terms from PAM clustering itself.
    """
    num_customers = num_nodes - 1
    if num_customers <= 0:
        return []
    target_size = max(28, min(42, int(round(math.sqrt(num_customers) * 2.5))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    sym_t = 0.5 * (travel_time_matrix + travel_time_matrix.T)
    np.fill_diagonal(sym_t, 0.0)
    sub = sym_t[1:, 1:]

    # Farthest-first medoid initialization anchored on farthest customer from depot
    medoids = [int(np.argmax(sym_t[0, 1:]))]
    min_d = sub[:, medoids[0]].copy()
    min_d[medoids[0]] = -1e18
    for _ in range(1, k):
        nxt = int(np.argmax(min_d))
        medoids.append(nxt)
        min_d = np.minimum(min_d, sub[:, nxt])
        for m in medoids:
            min_d[m] = -1e18

    # Proper PAM assignment -> medoid update loop on symmetric S
    labels = np.argmin(sub[:, medoids], axis=1)
    for _ in range(10):
        changed = False
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size == 0:
                continue
            intra = np.sum(sub[np.ix_(idx, idx)], axis=1)
            new_m = int(idx[int(np.argmin(intra))])
            if new_m != medoids[c]:
                medoids[c] = new_m
                changed = True
        new_labels = np.argmin(sub[:, medoids], axis=1)
        if np.array_equal(new_labels, labels) and not changed:
            break
        labels = new_labels

    # Balanced splitting of oversized clusters (avoiding singleton remainders)
    max_sz = int(math.ceil(target_size * 1.35))
    clusters: list[list[int]] = []
    for c in range(k):
        members = [int(i + 1) for i in np.flatnonzero(labels == c)]
        if not members:
            continue
        if len(members) <= max_sz:
            clusters.append(members)
        else:
            members.sort(key=lambda u: float(time_windows[u, 0]))
            n_chunks = int(math.ceil(len(members) / max_sz))
            chunk_sz = int(math.ceil(len(members) / n_chunks))
            for s in range(0, len(members), chunk_sz):
                clusters.append(members[s : s + chunk_sz])

    # Absorb tiny clusters (<10) into nearest compatible cluster on S
    min_sz = min(10, max(2, target_size // 3))
    while len(clusters) > 1 and min(len(c) for c in clusters) < min_sz:
        si = int(np.argmin([len(c) for c in clusters]))
        small = clusters.pop(si)
        s_idx = np.asarray([u - 1 for u in small], dtype=int)
        best_t = 0
        best_v = float("inf")
        for idx, other in enumerate(clusters):
            o_idx = np.asarray([u - 1 for u in other], dtype=int)
            val = float(np.mean(sub[np.ix_(s_idx, o_idx)]))
            if val < best_v:
                best_v = val
                best_t = idx
        clusters[best_t].extend(small)

    return [c for c in clusters if c]


def temporal_greedy_decompose(
    num_nodes: int,
    demands: np.ndarray,
    vehicle_capacity: int,
    time_windows: np.ndarray,
    service_times: np.ndarray,
    travel_time_matrix: np.ndarray,
) -> list[list[int]]:
    """Temporal-Greedy baseline: packs customers sequentially by ready time & symmetric proximity."""
    num_customers = num_nodes - 1
    target_size = max(22, min(42, int(round(math.sqrt(num_customers) * 2.0))))
    sym_t = 0.5 * (travel_time_matrix + travel_time_matrix.T)
    horizon = float(max(time_windows[0, 1], 1.0))
    scale_t = float(np.mean(sym_t[0, 1:]) + 1e-6)

    unassigned = set(range(1, num_nodes))
    # Sort order by earliest ready time
    order_by_ready = sorted(
        range(1, num_nodes),
        key=lambda i: (float(time_windows[i, 0]), float(time_windows[i, 1])),
    )
    clusters: list[list[int]] = []

    for seed in order_by_ready:
        if seed not in unassigned:
            continue
        cluster = [seed]
        unassigned.remove(seed)
        cur_node = seed

        while unassigned and len(cluster) < target_size:
            best_node = -1
            best_score = float("inf")
            cur_mid = 0.5 * (float(time_windows[cur_node, 0]) + float(time_windows[cur_node, 1]))
            for cand in unassigned:
                cand_mid = 0.5 * (float(time_windows[cand, 0]) + float(time_windows[cand, 1]))
                spatial_term = float(sym_t[cur_node, cand]) / scale_t
                temporal_term = abs(cand_mid - cur_mid) / (0.15 * horizon)
                score = spatial_term + 0.65 * temporal_term
                if score < best_score:
                    best_score = score
                    best_node = cand
            if best_node == -1:
                break
            cluster.append(best_node)
            unassigned.remove(best_node)
            cur_node = best_node

        clusters.append(cluster)

    return clusters


# =============================================================================
# Generation-0 Seed Heuristic Source Codes (Executed inside AST Sandbox)
# =============================================================================

SEED_SPATIAL_TEMPORAL_KMEANS_CODE = '''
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
    """Gen-0 Seed 1: Spatial-Temporal K-Means on symmetricized travel times and TW centers."""
    num_customers = num_nodes - 1
    target_size = max(24, min(42, int(round(math.sqrt(num_customers) * 2.1))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    sym_t = 0.5 * (travel_time_matrix + travel_time_matrix.T)
    n_land = min(10, num_customers)
    landmarks = np.linspace(1, num_customers, n_land, dtype=int)
    spatial_feat = sym_t[1:, landmarks].astype(np.float64)
    spatial_feat = (spatial_feat - np.mean(spatial_feat, axis=0)) / (np.std(spatial_feat, axis=0) + 1e-6)

    tw_mid = 0.5 * (time_windows[1:, 0] + time_windows[1:, 1])
    tw_norm = ((tw_mid - np.mean(tw_mid)) / (np.std(tw_mid) + 1e-6))[:, None] * 1.4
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

    max_size = int(math.ceil(target_size * 1.35))
    buckets: list[list[int]] = [[] for _ in range(k)]
    for i, lbl in enumerate(labels):
        buckets[int(lbl)].append(i + 1)

    clusters: list[list[int]] = []
    for bucket in buckets:
        if not bucket:
            continue
        bucket.sort(key=lambda u: float(time_windows[u, 0]))
        for start in range(0, len(bucket), max_size):
            clusters.append(bucket[start : start + max_size])
    return clusters
'''

SEED_SWEEP_CLUSTERING_CODE = '''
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
    """Gen-0 Seed 2: Depot-radial & spectral sweep clustering with capacity balancing."""
    num_customers = num_nodes - 1
    target_size = max(24, min(42, int(round(math.sqrt(num_customers) * 2.0))))
    num_clusters = max(2, int(math.ceil(num_customers / target_size)))

    sym_t = 0.5 * (travel_time_matrix + travel_time_matrix.T)
    sub = sym_t[1:, 1:]
    # Two farthest customers act as orthogonal sweep axes without requiring (x, y) coords
    a_idx = int(np.argmax(sym_t[0, 1:]))
    b_idx = int(np.argmax(sub[a_idx]))
    d_a = sub[:, a_idx]
    d_b = sub[:, b_idx]
    depot_d = sym_t[0, 1:] + 1e-6

    x_proj = (d_a - d_b) / (np.std(d_a - d_b) + 1e-6)
    y_proj = (depot_d - np.mean(depot_d)) / (np.std(depot_d) + 1e-6)
    angles = np.arctan2(y_proj, x_proj)

    order = np.argsort(angles)
    ordered_nodes = [int(i + 1) for i in order]

    clusters: list[list[int]] = []
    chunk_base = num_customers // num_clusters
    remainder = num_customers % num_clusters
    cursor = 0
    for c_idx in range(num_clusters):
        sz = chunk_base + (1 if c_idx < remainder else 0)
        clusters.append(ordered_nodes[cursor : cursor + sz])
        cursor += sz
    return [c for c in clusters if c]
'''

SEED_REGRET_GROUPING_CODE = '''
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
    """Gen-0 Seed 3: Regret-based sequential cluster grouping using forward travel times."""
    num_customers = num_nodes - 1
    target_size = max(24, min(40, int(round(math.sqrt(num_customers) * 1.95))))
    num_clusters = max(2, int(math.ceil(num_customers / target_size)))
    max_cap_cluster = max(vehicle_capacity * 3, int(math.ceil(float(np.sum(demands[1:])) / num_clusters * 1.25)))

    # Select well-separated seed nodes maximizing minimum forward distance
    seeds: list[int] = [int(np.argmax(travel_time_matrix[0, 1:])) + 1]
    while len(seeds) < num_clusters:
        best_cand = -1
        best_min_dist = -1.0
        for node in range(1, num_nodes):
            if node in seeds:
                continue
            min_d = min(
                min(float(travel_time_matrix[node, s]), float(travel_time_matrix[s, node]))
                for s in seeds
            )
            if min_d > best_min_dist:
                best_min_dist = min_d
                best_cand = node
        if best_cand == -1:
            break
        seeds.append(best_cand)

    clusters: list[list[int]] = [[s] for s in seeds]
    cluster_demands = [int(demands[s]) for s in seeds]
    assigned = set(seeds)
    unassigned = [i for i in range(1, num_nodes) if i not in assigned]

    horizon = float(max(time_windows[0, 1], 1.0))
    scale_t = float(np.mean(travel_time_matrix[0, 1:]) + 1e-6)

    # Compute affinity of each unassigned customer to each seed and assign by 2-regret
    cost_matrix = np.zeros((len(unassigned), len(seeds)), dtype=np.float64)
    for r_idx, node in enumerate(unassigned):
        mid_n = 0.5 * (float(time_windows[node, 0]) + float(time_windows[node, 1]))
        for c_idx, s in enumerate(seeds):
            mid_s = 0.5 * (float(time_windows[s, 0]) + float(time_windows[s, 1]))
            t_dir = min(float(travel_time_matrix[node, s]), float(travel_time_matrix[s, node]))
            tw_gap = abs(mid_n - mid_s) / (0.20 * horizon)
            cost_matrix[r_idx, c_idx] = (t_dir / scale_t) + 0.5 * tw_gap

    if len(seeds) >= 2:
        sorted_costs = np.sort(cost_matrix, axis=1)
        regrets = sorted_costs[:, 1] - sorted_costs[:, 0]
        visit_order = np.argsort(-regrets)
    else:
        visit_order = np.arange(len(unassigned))

    max_size = int(math.ceil(num_customers / len(seeds))) + 6
    for r_idx in visit_order:
        node = unassigned[int(r_idx)]
        pref_order = np.argsort(cost_matrix[int(r_idx)])
        placed = False
        for c_idx in pref_order:
            ci = int(c_idx)
            if len(clusters[ci]) < max_size and cluster_demands[ci] + int(demands[node]) <= max_cap_cluster:
                clusters[ci].append(node)
                cluster_demands[ci] += int(demands[node])
                placed = True
                break
        if not placed:
            smallest = int(np.argmin([len(c) for c in clusters]))
            clusters[smallest].append(node)
            cluster_demands[smallest] += int(demands[node])

    return [c for c in clusters if c]
'''


SEED_TEMPORAL_GREEDY_CODE = '''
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
    """Gen-0 Seed 4: Symmetric temporal-greedy sequential chain packing."""
    num_customers = num_nodes - 1
    target_size = max(24, min(46, int(round(math.sqrt(num_customers) * 2.1))))
    sym_t = 0.5 * (travel_time_matrix + travel_time_matrix.T)
    horizon = float(max(time_windows[0, 1], 1.0))
    scale_t = float(np.mean(sym_t[0, 1:]) + 1e-6)

    unassigned = np.ones(num_nodes, dtype=bool)
    unassigned[0] = False
    order_ready = np.argsort(time_windows[1:, 0]) + 1
    tw_mid = 0.5 * (time_windows[:, 0] + time_windows[:, 1])
    clusters: list[list[int]] = []

    for seed_raw in order_ready:
        seed = int(seed_raw)
        if not unassigned[seed]:
            continue
        cluster = [seed]
        unassigned[seed] = False
        cur = seed

        while len(cluster) < target_size:
            rem = np.flatnonzero(unassigned)
            if rem.size == 0:
                break
            spatial_term = sym_t[cur, rem] / scale_t
            temporal_term = np.abs(tw_mid[rem] - tw_mid[cur]) / (0.15 * horizon)
            score = spatial_term + 0.65 * temporal_term
            nxt = int(rem[int(np.argmin(score))])
            cluster.append(nxt)
            unassigned[nxt] = False
            cur = nxt

        clusters.append(cluster)

    return [c for c in clusters if c]
'''


SEED_SYMMETRIC_PAM_CODE = '''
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
    """Gen-0 Seed 5: Symmetric PAM (K-Medoids) clustering on S = 0.5 * (T + T^T)."""
    num_customers = num_nodes - 1
    if num_customers <= 0:
        return []
    target_size = max(28, min(42, int(round(math.sqrt(num_customers) * 2.5))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    sym_t = 0.5 * (travel_time_matrix + travel_time_matrix.T)
    np.fill_diagonal(sym_t, 0.0)
    sub = sym_t[1:, 1:]

    medoids = [int(np.argmax(sym_t[0, 1:]))]
    min_d = sub[:, medoids[0]].copy()
    min_d[medoids[0]] = -1e18
    for _ in range(1, k):
        nxt = int(np.argmax(min_d))
        medoids.append(nxt)
        min_d = np.minimum(min_d, sub[:, nxt])
        for m in medoids:
            min_d[m] = -1e18

    labels = np.argmin(sub[:, medoids], axis=1)
    for _ in range(10):
        changed = False
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size == 0:
                continue
            intra = np.sum(sub[np.ix_(idx, idx)], axis=1)
            new_m = int(idx[int(np.argmin(intra))])
            if new_m != medoids[c]:
                medoids[c] = new_m
                changed = True
        new_labels = np.argmin(sub[:, medoids], axis=1)
        if np.array_equal(new_labels, labels) and not changed:
            break
        labels = new_labels

    max_sz = int(math.ceil(target_size * 1.35))
    clusters: list[list[int]] = []
    for c in range(k):
        members = [int(i + 1) for i in np.flatnonzero(labels == c)]
        if not members:
            continue
        if len(members) <= max_sz:
            clusters.append(members)
        else:
            members.sort(key=lambda u: float(time_windows[u, 0]))
            n_chunks = int(math.ceil(len(members) / max_sz))
            chunk_sz = int(math.ceil(len(members) / n_chunks))
            for s in range(0, len(members), chunk_sz):
                clusters.append(members[s : s + chunk_sz])

    min_sz = min(10, max(2, target_size // 3))
    while len(clusters) > 1 and min(len(c) for c in clusters) < min_sz:
        si = int(np.argmin([len(c) for c in clusters]))
        small = clusters.pop(si)
        s_idx = np.asarray([u - 1 for u in small], dtype=int)
        best_t = 0
        best_v = float("inf")
        for idx, other in enumerate(clusters):
            o_idx = np.asarray([u - 1 for u in other], dtype=int)
            val = float(np.mean(sub[np.ix_(s_idx, o_idx)]))
            if val < best_v:
                best_v = val
                best_t = idx
        clusters[best_t].extend(small)

    return [c for c in clusters if c]
'''


def get_generation_zero_seeds() -> list[tuple[str, str]]:
    """Return initial (name, python_source) tuples to seed Generation 0."""
    return [
        ("seed_spatial_temporal_kmeans", SEED_SPATIAL_TEMPORAL_KMEANS_CODE.strip()),
        ("seed_sweep_clustering", SEED_SWEEP_CLUSTERING_CODE.strip()),
        ("seed_regret_grouping", SEED_REGRET_GROUPING_CODE.strip()),
        ("seed_temporal_greedy", SEED_TEMPORAL_GREEDY_CODE.strip()),
        ("seed_symmetric_pam", SEED_SYMMETRIC_PAM_CODE.strip()),
    ]
