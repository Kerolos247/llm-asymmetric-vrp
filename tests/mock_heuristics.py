"""Offline mock heuristic templates strictly isolated for unit/smoke testing.

These deterministic templates are NEVER imported or used during live LLM
evolution (mock_mode=False). They exist solely to exercise the AST sandbox,
parallel sub-solver, and evolutionary plumbing in offline pytest smoke tests.
"""

from __future__ import annotations

import re


CAIRO_MOCK_EVOLUTION_POOL: list[tuple[str, str]] = [
    (
        "directed_temporal_chain_v1",
        '''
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
    """Smoke-test mock heuristic: Directed temporal chain clustering."""
    num_customers = num_nodes - 1
    target_size = max(24, min(38, int(round(math.sqrt(num_customers) * 1.85))))
    t_mat = travel_time_matrix
    scale_t = float(np.mean(t_mat[0, 1:]) + 1e-6)

    unassigned = np.ones(num_nodes, dtype=bool)
    unassigned[0] = False
    order_ready = np.argsort(time_windows[1:, 0]) + 1
    clusters: list[list[int]] = []

    for start_node in order_ready:
        s = int(start_node)
        if not unassigned[s]:
            continue
        cluster = [s]
        unassigned[s] = False
        cur = s
        cur_time = max(float(t_mat[0, s]), float(time_windows[s, 0])) + float(service_times[s])

        while len(cluster) < target_size:
            rem = np.flatnonzero(unassigned)
            if rem.size == 0:
                break
            arr = cur_time + t_mat[cur, rem]
            feasible = arr <= time_windows[rem, 1]
            wait = np.maximum(0.0, time_windows[rem, 0] - arr)
            late_pen = np.maximum(0.0, arr - time_windows[rem, 1]) * 10.0
            score = (t_mat[cur, rem] + 0.55 * wait + late_pen) / scale_t
            if np.any(feasible):
                score = np.where(feasible, score, score + 100.0)
            best_idx = int(np.argmin(score))
            nxt = int(rem[best_idx])
            cluster.append(nxt)
            unassigned[nxt] = False
            arr_nxt = cur_time + float(t_mat[cur, nxt])
            cur_time = max(float(time_windows[nxt, 0]), arr_nxt) + float(service_times[nxt])
            cur = nxt
            if cur_time + float(t_mat[cur, 0]) > float(time_windows[0, 1]) * 0.92:
                cur_time = float(time_windows[s, 0])

        clusters.append(cluster)

    return [c for c in clusters if c]
'''.strip(),
    ),
    (
        "asymmetric_bidirectional_medoids_v2",
        '''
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
    """Smoke-test mock heuristic: Bidirectional medoid partitioning."""
    num_customers = num_nodes - 1
    target_size = max(36, min(56, int(round(math.sqrt(num_customers) * 3.1))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    t_mat = travel_time_matrix
    t_out = t_mat[0, :]
    t_ret = t_mat[:, 0]

    t_min = np.minimum(t_mat, t_mat.T)
    t_max = np.maximum(t_mat, t_mat.T)
    asym_gap = t_max - t_min
    cost = 0.55 * t_min + 0.45 * t_max + 0.30 * asym_gap
    np.fill_diagonal(cost, 0.0)
    sub = cost[1:, 1:]

    medoids = [int(np.argmax(t_out[1:] + t_ret[1:]))]
    min_d = sub[:, medoids[0]].copy()
    min_d[medoids[0]] = -1e18
    for _ in range(1, k):
        nxt = int(np.argmax(min_d))
        medoids.append(nxt)
        min_d = np.minimum(min_d, sub[:, nxt])
        for m in medoids:
            min_d[m] = -1e18

    labels = np.argmin(sub[:, medoids], axis=1)
    for _ in range(8):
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
            for s in range(0, len(members), max_sz):
                clusters.append(members[s : s + max_sz])

    return [c for c in clusters if c]
'''.strip(),
    ),
]


EUCLIDEAN_MOCK_EVOLUTION_POOL: list[tuple[str, str]] = [
    (
        "euclidean_sym_kmeans_tw_v1",
        '''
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
    """Smoke-test mock heuristic: Symmetric spatial-temporal K-Medoids."""
    num_customers = num_nodes - 1
    target_size = max(28, min(46, int(round(math.sqrt(num_customers) * 2.1))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    sym_d = 0.5 * (travel_time_matrix + travel_time_matrix.T)
    scale_d = float(np.mean(sym_d[0, 1:]) + 1e-6)
    tw_mid = 0.5 * (time_windows[:, 0] + time_windows[:, 1])
    horizon = float(max(time_windows[0, 1], 1.0))

    st_dist = (sym_d / scale_d) + 0.45 * (np.abs(tw_mid[:, None] - tw_mid[None, :]) / horizon)

    medoids = [int(np.argmax(sym_d[0, 1:])) + 1]
    min_d = st_dist[1:, medoids[0]].copy()
    min_d[medoids[0] - 1] = -1.0
    for _ in range(1, k):
        nxt = int(np.argmax(min_d)) + 1
        medoids.append(nxt)
        min_d = np.minimum(min_d, st_dist[1:, nxt])
        for m in medoids:
            min_d[m - 1] = -1.0

    cust_idx = np.arange(1, num_nodes, dtype=int)
    for _ in range(8):
        med_arr = np.asarray(medoids, dtype=int)
        assign = np.argmin(st_dist[np.ix_(cust_idx, med_arr)], axis=1)
        changed = False
        for c_idx in range(k):
            members = cust_idx[assign == c_idx]
            if members.size == 0:
                continue
            sub = st_dist[np.ix_(members, members)]
            new_m = int(members[int(np.argmin(np.sum(sub, axis=1)))])
            if new_m != medoids[c_idx]:
                medoids[c_idx] = new_m
                changed = True
        if not changed:
            break

    med_arr = np.asarray(medoids, dtype=int)
    assign = np.argmin(st_dist[np.ix_(cust_idx, med_arr)], axis=1)
    buckets: list[list[int]] = [[] for _ in range(k)]
    for pos, lbl in enumerate(assign):
        buckets[int(lbl)].append(int(cust_idx[pos]))

    max_sz = int(math.ceil(target_size * 1.35))
    clusters: list[list[int]] = []
    for b in buckets:
        if not b:
            continue
        b.sort(key=lambda u: float(tw_mid[u]))
        for start in range(0, len(b), max_sz):
            clusters.append(b[start : start + max_sz])
    return [c for c in clusters if c]
'''.strip(),
    ),
]


class MockEvolutionProvider:
    """Deterministic test-only provider for offline smoke tests (never used in live mode)."""

    def __init__(self, domain: str = "cairo_osrm") -> None:
        self.domain = domain
        self._cursor = 0

    def generate_reflection(self) -> str:
        if self.domain == "euclidean":
            return "- Mock reflection: balance symmetric spatial-temporal cluster sizes."
        return "- Mock reflection: improve asymmetric cluster cohesion and balance."

    def next_heuristic(self, operator_tag: str) -> tuple[str, str]:
        pool = (
            EUCLIDEAN_MOCK_EVOLUTION_POOL
            if self.domain == "euclidean"
            else CAIRO_MOCK_EVOLUTION_POOL
        )
        gen_match = re.match(r"g(\d+)_", operator_tag)
        gen_num = int(gen_match.group(1)) if gen_match else 1
        idx = 0 if gen_num == 0 else min(len(pool) - 1, (self._cursor % len(pool)))
        self._cursor += 1
        base_name, base_code = pool[idx]
        return f"mock_{operator_tag}_{base_name}", base_code
