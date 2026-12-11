"""Unified LLM Client (Gemini, Groq, OpenAI-compatible) + Deterministic Mock Evolution Mode."""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any

import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)
load_dotenv(override=True)


def extract_python_code(raw_text: str) -> str:
    """Extract Python source code from a markdown fenced block or raw text."""
    fenced = re.findall(r"```(?:python)?\s*(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        for block in fenced:
            if "def decompose_orders" in block:
                return block.strip()
        return fenced[0].strip()
    return raw_text.strip()


# =============================================================================
# Progressive Programmatic Heuristic Library for --mock-evolution Mode
# =============================================================================

_CAIRO_MOCK_EVOLUTION_POOL: list[tuple[str, str]] = [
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
    """Gen-0 Variant: Directed temporal chain clustering using forward asymmetric T[i, j]."""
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
    """Gen-1 Mutation: Asymmetric Bidirectional Medoids penalizing one-way & bridge barriers."""
    num_customers = num_nodes - 1
    target_size = max(36, min(56, int(round(math.sqrt(num_customers) * 3.1))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    t_mat = travel_time_matrix
    t_out = t_mat[0, :]
    t_ret = t_mat[:, 0]

    # Asymmetric directional coupling penalizing one-way/Nile-bridge directional gaps |T[i,j] - T[j,i]|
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
    (
        "asymmetric_savings_medoids_v3",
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
    """Gen-1 Crossover: Asymmetric Clarke-Wright Savings + Directed Temporal Feasibility Medoids."""
    num_customers = num_nodes - 1
    target_size = max(42, min(60, int(round(math.sqrt(num_customers) * 3.4))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    t_mat = travel_time_matrix
    t_out = t_mat[0, :]
    t_ret = t_mat[:, 0]
    scale = float(np.mean(t_out[1:] + t_ret[1:]) * 0.5 + 1e-6)

    # Directed asymmetric Clarke-Wright savings: S[i, j] = T[i, 0] + T[0, j] - T[i, j]
    sav = t_ret[:, None] + t_out[None, :] - t_mat
    best_sav = np.maximum(sav, sav.T)

    # Directed pairwise temporal reachability (either i->j or j->i is feasible)
    fwd_feas = (time_windows[:, 0][:, None] + service_times[:, None] + t_mat) <= time_windows[:, 1][None, :]
    either_feas = fwd_feas | fwd_feas.T

    t_min = np.minimum(t_mat, t_mat.T)
    t_max = np.maximum(t_mat, t_mat.T)
    asym_gap = t_max - t_min

    cost = (
        0.55 * t_min
        + 0.45 * t_max
        + 0.32 * asym_gap
        - 0.24 * best_sav
        + np.where(either_feas, 0.0, 0.30 * scale)
    )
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
            members.sort(key=lambda u: float(t_out[u] - t_ret[u]))
            for s in range(0, len(members), max_sz):
                clusters.append(members[s : s + max_sz])

    return [c for c in clusters if c]
'''.strip(),
    ),
    (
        "asymmetric_basin_knn_savings_v4",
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
    """Gen-2 Evolved: Asymmetric Basin k-NN Cohesion with Directed Savings & Temporal Reachability."""
    num_customers = num_nodes - 1
    target_size = max(48, min(68, int(round(math.sqrt(num_customers) * 3.8))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    t_mat = travel_time_matrix
    t_out = t_mat[0, :]
    t_ret = t_mat[:, 0]
    scale = float(np.mean(t_out[1:] + t_ret[1:]) * 0.5 + 1e-6)

    sav = t_ret[:, None] + t_out[None, :] - t_mat
    best_sav = np.maximum(sav, sav.T)

    fwd_feas = (time_windows[:, 0][:, None] + service_times[:, None] + t_mat) <= time_windows[:, 1][None, :]
    either_feas = fwd_feas | fwd_feas.T

    t_min = np.minimum(t_mat, t_mat.T)
    t_max = np.maximum(t_mat, t_mat.T)
    asym_gap = t_max - t_min
    cost = (
        0.55 * t_min
        + 0.45 * t_max
        + 0.35 * asym_gap
        - 0.28 * best_sav
        + np.where(either_feas, 0.0, 0.35 * scale)
    )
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

        cluster_scores = np.full((num_customers, k), 1e18, dtype=np.float64)
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size == 0:
                continue
            d_to_c = sub[:, idx]
            top_m = min(6, idx.size)
            if top_m < idx.size:
                part = np.partition(d_to_c, top_m - 1, axis=1)[:, :top_m]
                cluster_scores[:, c] = np.mean(part, axis=1)
            else:
                cluster_scores[:, c] = np.mean(d_to_c, axis=1)
        new_labels = np.argmin(cluster_scores, axis=1)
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
            members.sort(key=lambda u: float(t_out[u] - t_ret[u]))
            for s in range(0, len(members), max_sz):
                clusters.append(members[s : s + max_sz])

    min_sz = max(14, target_size // 3)
    while len(clusters) > 1 and min(len(c) for c in clusters) < min_sz:
        si = int(np.argmin([len(c) for c in clusters]))
        small = clusters.pop(si)
        s_idx = np.asarray([u - 1 for u in small], dtype=int)
        best_t = 0
        best_v = float("inf")
        for idx, other in enumerate(clusters):
            o_idx = np.asarray([u - 1 for u in other], dtype=int)
            val = float(np.mean(sub[np.ix_(s_idx, o_idx)]))
            if len(other) + len(small) > int(target_size * 1.45):
                val *= 1.5
            if val < best_v:
                best_v = val
                best_t = idx
        clusters[best_t].extend(small)

    return [c for c in clusters if c]
'''.strip(),
    ),
    (
        "asymmetric_detour_basin_elite_v5",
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
    """Elite Evolved Heuristic: Asymmetric Detour-Savings Basin Decomposition (ADSB).

    Formulates an asymmetric pairwise routing affinity integrating:
      1. Directional transit envelope: 0.48 * min(T[i,j], T[j,i]) + 0.36 * max(T[i,j], T[j,i])
      2. Road-network asymmetry barrier: 0.40 * |T[i,j] - T[j,i]| (separating Nile banks & opposing one-ways)
      3. Asymmetric Clarke-Wright savings: S[i,j] = T[i,0] + T[0,j] - T[i,j]
      4. Asymmetric 3-node depot detour: delta(i,j) = min(T[i,j] + T[j,0] - T[i,0], T[0,i] + T[i,j] - T[0,j])
      5. Directed temporal chainability: I[early_i + service_i + T[i,j] <= late_j or reverse]
    Refines partitions via iterative k-NN asymmetric basin cohesion with capacity-aware balancing.
    """
    num_customers = num_nodes - 1
    target_size = max(50, min(72, int(round(math.sqrt(num_customers) * 3.9))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    t_mat = travel_time_matrix
    t_out = t_mat[0, :]
    t_ret = t_mat[:, 0]
    scale = float(np.mean(t_out[1:] + t_ret[1:]) * 0.5 + 1e-6)

    # 1. Directed asymmetric Clarke-Wright savings: S[i, j] = T[i, 0] + T[0, j] - T[i, j]
    sav = t_ret[:, None] + t_out[None, :] - t_mat
    best_sav = np.maximum(sav, sav.T)

    # 2. Marginal asymmetric depot-anchor detour:
    #    detour_fwd[i, j] = T[i, j] + T[j, 0] - T[i, 0]
    #    detour_bwd[i, j] = T[0, i] + T[i, j] - T[0, j]
    detour_fwd = t_mat + t_ret[None, :] - t_ret[:, None]
    detour_bwd = t_out[:, None] + t_mat - t_out[None, :]
    best_detour = np.minimum(
        np.minimum(detour_fwd, detour_fwd.T),
        np.minimum(detour_bwd, detour_bwd.T),
    )

    # 3. Directed temporal chainability & waiting-time compatibility
    arr_ij = time_windows[:, 0][:, None] + service_times[:, None] + t_mat
    fwd_feas = arr_ij <= time_windows[:, 1][None, :]
    either_feas = fwd_feas | fwd_feas.T
    wait_ij = np.maximum(0.0, time_windows[:, 0][None, :] - arr_ij)
    min_wait = np.minimum(wait_ij, wait_ij.T)

    # 4. Asymmetric directional transit envelope and asymmetry barrier
    t_min = np.minimum(t_mat, t_mat.T)
    t_max = np.maximum(t_mat, t_mat.T)
    asym_gap = t_max - t_min

    # Composite asymmetric affinity matrix A[i, j] (lower = tighter routing cohesion)
    cost = (
        0.48 * t_min
        + 0.36 * t_max
        + 0.40 * asym_gap
        + 0.22 * best_detour
        - 0.32 * best_sav
        + 0.04 * min_wait
        + np.where(either_feas, 0.0, 0.38 * scale)
    )
    np.fill_diagonal(cost, 0.0)
    sub = cost[1:, 1:]

    # Farthest-first asymmetric basin medoid seeding anchored on maximum round-trip cost
    medoids = [int(np.argmax(t_out[1:] + t_ret[1:]))]
    min_d = sub[:, medoids[0]].copy()
    min_d[medoids[0]] = -1e18
    for _ in range(1, k):
        nxt = int(np.argmax(min_d))
        medoids.append(nxt)
        min_d = np.minimum(min_d, sub[:, nxt])
        for m in medoids:
            min_d[m] = -1e18

    # Iterative k-NN Asymmetric Basin Cohesion Refinement
    labels = np.argmin(sub[:, medoids], axis=1)
    total_demand = float(np.sum(demands[1:]))
    target_demand = max(float(vehicle_capacity) * 2.0, total_demand / k)

    for _ in range(12):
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

        cluster_scores = np.full((num_customers, k), 1e18, dtype=np.float64)
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size == 0:
                continue
            d_to_c = sub[:, idx]
            top_m = min(7, idx.size)
            if top_m < idx.size:
                part = np.partition(d_to_c, top_m - 1, axis=1)[:, :top_m]
                base_score = np.mean(part, axis=1)
            else:
                base_score = np.mean(d_to_c, axis=1)
            c_demand = float(np.sum(demands[idx + 1]))
            load_ratio = max(0.0, (c_demand / target_demand) - 1.15)
            cluster_scores[:, c] = base_score + load_ratio * 0.12 * scale

        new_labels = np.argmin(cluster_scores, axis=1)
        if np.array_equal(new_labels, labels) and not changed:
            break
        labels = new_labels

    # Split any oversized basin into coherent asymmetric sub-basins; absorb tiny fragments
    max_sz = int(math.ceil(target_size * 1.32))
    clusters: list[list[int]] = []
    for c in range(k):
        members = [int(i + 1) for i in np.flatnonzero(labels == c)]
        if not members:
            continue
        if len(members) <= max_sz:
            clusters.append(members)
        else:
            m_idx = np.asarray([u - 1 for u in members], dtype=int)
            sub_m = sub[np.ix_(m_idx, m_idx)]
            a_local = int(np.argmax(np.sum(sub_m, axis=1)))
            b_local = int(np.argmax(sub_m[a_local]))
            split_score = sub_m[:, a_local] - sub_m[:, b_local]
            order_m = [members[int(p)] for p in np.argsort(split_score)]
            n_chunks = int(math.ceil(len(order_m) / max_sz))
            chunk_sz = int(math.ceil(len(order_m) / n_chunks))
            for s in range(0, len(order_m), chunk_sz):
                clusters.append(order_m[s : s + chunk_sz])

    min_sz = max(16, target_size // 3)
    while len(clusters) > 1 and min(len(c) for c in clusters) < min_sz:
        si = int(np.argmin([len(c) for c in clusters]))
        small = clusters.pop(si)
        s_idx = np.asarray([u - 1 for u in small], dtype=int)
        best_t = 0
        best_v = float("inf")
        for idx, other in enumerate(clusters):
            o_idx = np.asarray([u - 1 for u in other], dtype=int)
            val = float(np.mean(sub[np.ix_(s_idx, o_idx)]))
            if len(other) + len(small) > int(target_size * 1.42):
                val *= 1.55
            if val < best_v:
                best_v = val
                best_t = idx
        clusters[best_t].extend(small)

    return [c for c in clusters if c]
'''.strip(),
    ),
]


_EUCLIDEAN_MOCK_EVOLUTION_POOL: list[tuple[str, str]] = [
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
    """Euclidean-evolved control: Symmetric spatial-temporal K-Medoids clustering."""
    num_customers = num_nodes - 1
    target_size = max(28, min(46, int(round(math.sqrt(num_customers) * 2.1))))
    k = max(2, int(math.ceil(num_customers / target_size)))

    # Strictly symmetric distance assumption d(i, j) = d(j, i)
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
    (
        "euclidean_sym_savings_v2",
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
    """Euclidean-evolved control: Symmetric radial-sector + symmetric Clarke-Wright grouping."""
    num_customers = num_nodes - 1
    target_size = max(28, min(46, int(round(math.sqrt(num_customers) * 2.15))))
    sym_d = 0.5 * (travel_time_matrix + travel_time_matrix.T)
    scale_d = float(np.mean(sym_d[0, 1:]) + 1e-6)
    tw_mid = 0.5 * (time_windows[:, 0] + time_windows[:, 1])
    horizon = float(max(time_windows[0, 1], 1.0))

    sym_sav = sym_d[0, :, None] + sym_d[0, None, :] - sym_d

    unassigned = np.ones(num_nodes, dtype=bool)
    unassigned[0] = False
    order = np.argsort(-sym_d[0, 1:]) + 1
    clusters: list[list[int]] = []

    for seed in order:
        s = int(seed)
        if not unassigned[s]:
            continue
        cluster = [s]
        unassigned[s] = False
        while len(cluster) < target_size:
            rem = np.flatnonzero(unassigned)
            if rem.size == 0:
                break
            c_arr = np.asarray(cluster, dtype=int)
            d_near = np.mean(sym_d[np.ix_(c_arr, rem)], axis=0) / scale_d
            s_gain = np.mean(sym_sav[np.ix_(c_arr, rem)], axis=0) / scale_d
            tw_gap = np.abs(tw_mid[rem] - float(np.mean(tw_mid[c_arr]))) / horizon
            score = d_near - 0.35 * s_gain + 0.55 * tw_gap
            nxt = int(rem[int(np.argmin(score))])
            cluster.append(nxt)
            unassigned[nxt] = False
        clusters.append(cluster)

    min_sz = max(12, target_size // 3)
    while len(clusters) > 1 and min(len(c) for c in clusters) < min_sz:
        si = int(np.argmin([len(c) for c in clusters]))
        small = clusters.pop(si)
        s_arr = np.asarray(small, dtype=int)
        best_idx = int(
            np.argmin([float(np.mean(sym_d[np.ix_(s_arr, np.asarray(o, dtype=int))])) for o in clusters])
        )
        clusters[best_idx].extend(small)
    return [c for c in clusters if c]
'''.strip(),
    ),
]


class LLMClient:
    """Unified LLM API client (Groq, Gemini, OpenAI-compatible) with retry, rate-limit fallback, and mock mode."""

    def __init__(
        self,
        settings: dict[str, Any] | None = None,
        mock_mode: bool = False,
        domain: str = "cairo_osrm",
    ) -> None:
        load_dotenv(override=True)
        evo_cfg = (settings or {}).get("evolution", {})
        llm_cfg = evo_cfg.get("llm", {})

        self.api_key: str = os.getenv("LLM_API_KEY", "").strip()
        self.base_url: str = os.getenv(
            "LLM_BASE_URL",
            str(llm_cfg.get("base_url", "https://api.groq.com/openai/v1")),
        ).rstrip("/")
        self.model: str = os.getenv(
            "LLM_MODEL", str(llm_cfg.get("model", "llama-3.3-70b-versatile"))
        )
        self.fallback_model: str = os.getenv(
            "LLM_FALLBACK_MODEL", str(llm_cfg.get("fallback_model", "llama-3.1-8b-instant"))
        )
        self.temperature: float = float(llm_cfg.get("temperature", 0.7))
        self.max_tokens: int = int(llm_cfg.get("max_tokens", 12288))
        self.reasoning_effort: str = str(llm_cfg.get("reasoning_effort", "")).strip()
        self.timeout_sec: float = float(llm_cfg.get("request_timeout_sec", 90.0))
        self.domain: str = domain

        has_valid_key = bool(self.api_key) and self.api_key != "your_api_key_here"
        if mock_mode or not has_valid_key:
            if not mock_mode and not has_valid_key:
                logger.warning(
                    "LLM_API_KEY not configured in .env; automatically enabling deterministic mock-evolution mode."
                )
            self.mock_mode = True
        else:
            self.mock_mode = False

        self._mock_cursor: int = 0
        self._param_variant_idx: int = 0
        self._live_call_counter: int = 0
        self._last_request_ts: float = 0.0
        self._primary_rate_limited_until: float = 0.0
        self.last_model_used: str = "mock" if self.mock_mode else self.model
        self.model_usage_counts: dict[str, int] = {}

    def _call_chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens_override: int | None = None,
    ) -> str:
        """Execute an OpenAI-compatible /chat/completions request with rate-limit retry & model fallback."""
        endpoint = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        # Build ordered candidate model list (skip primary temporarily if recently daily/minute rate-limited)
        now = time.monotonic()
        if now < self._primary_rate_limited_until and self.fallback_model and self.fallback_model != self.model:
            models_to_try = [self.fallback_model, self.model]
        elif self.fallback_model and self.fallback_model != self.model:
            models_to_try = [self.model, self.fallback_model]
        else:
            models_to_try = [self.model]

        last_error: Exception | None = None

        for model_name in models_to_try:
            for attempt in range(1, 4):
                # Gentle pacing to stay comfortably under Groq RPM limits
                since_last = time.monotonic() - self._last_request_ts
                if since_last < 1.1:
                    time.sleep(1.1 - since_last)

                payload: dict[str, Any] = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": self.temperature,
                    "max_tokens": max_tokens_override or self.max_tokens,
                }
                if self.reasoning_effort and "gemini" in model_name.lower():
                    payload["reasoning_effort"] = self.reasoning_effort
                try:
                    self._last_request_ts = time.monotonic()
                    response = requests.post(
                        endpoint,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout_sec,
                    )
                    if response.status_code == 429:
                        retry_after_raw = response.headers.get("retry-after", "")
                        try:
                            wait_sec = float(retry_after_raw)
                        except ValueError:
                            wait_sec = min(12.0, 2.5 * attempt)

                        body_text = response.text[:300]
                        logger.warning(
                            "Rate-limited (HTTP 429) on model=%s (attempt %d/3, retry_after=%.1fs): %s",
                            model_name,
                            attempt,
                            wait_sec,
                            body_text,
                        )
                        # If daily token quota (TPD) is exhausted or wait is huge, immediately fall back
                        if (
                            "tokens per day" in body_text.lower()
                            or "tpd" in body_text.lower()
                            or wait_sec > 25.0
                        ):
                            if model_name == self.model:
                                self._primary_rate_limited_until = time.monotonic() + 300.0
                            break
                        if attempt < 3:
                            time.sleep(min(wait_sec + 0.5, 15.0))
                            continue
                        if model_name == self.model:
                            self._primary_rate_limited_until = time.monotonic() + 60.0
                        break

                    if response.status_code >= 500:
                        logger.warning(
                            "Transient HTTP %d on model=%s (attempt %d/3); retrying...",
                            response.status_code,
                            model_name,
                            attempt,
                        )
                        time.sleep(2.0 * attempt)
                        continue

                    response.raise_for_status()
                    body = response.json()
                    choices = body.get("choices", [])
                    if not choices:
                        raise RuntimeError(f"Empty choices returned from LLM API: {body}")
                    content_val = choices[0].get("message", {}).get("content")
                    if not content_val or not str(content_val).strip():
                        logger.warning(
                            "Empty message content on model=%s (finish_reason=%s, attempt %d/3); retrying...",
                            model_name,
                            choices[0].get("finish_reason"),
                            attempt,
                        )
                        time.sleep(1.5)
                        continue

                    self.last_model_used = model_name
                    self.model_usage_counts[model_name] = (
                        self.model_usage_counts.get(model_name, 0) + 1
                    )
                    return str(content_val)
                except requests.RequestException as exc:
                    last_error = exc
                    logger.warning(
                        "Network/API error on model=%s (attempt %d/3): %s",
                        model_name,
                        attempt,
                        exc,
                    )
                    if attempt < 3:
                        time.sleep(2.0 * attempt)

        raise RuntimeError(
            f"All configured LLM models {models_to_try} failed after retries. Last error: {last_error}"
        )

    def generate_reflection(self, system_prompt: str, reflection_prompt: str) -> str:
        """Generate a concise failure-reflection diagnosis for the current generation."""
        if self.mock_mode:
            if self.domain == "euclidean":
                return (
                    "- Bottom heuristic ignores time-window alignment during spatial partitioning.\n"
                    "- Top heuristic reduces inter-cluster overlap via symmetric spatial-temporal medoids.\n"
                    "- Next mutation: balance symmetric savings with tight temporal proximity.\n"
                    "- Maintain balanced sub-problem sizes for fast parallel OR-Tools convergence."
                )
            return (
                "- Bottom heuristic relies on symmetric distances 0.5*(T+T^T) or greedy single-shift chains, causing cross-Nile zig-zagging and high return-leg asymmetry T[i,0].\n"
                "- Top heuristic keeps asymmetric urban basins coherent while reducing solver runtime.\n"
                "- Next mutation: integrate directional asymmetry barrier |T[i,j]-T[j,i]|, directed Clarke-Wright savings S[i,j]=T[i,0]+T[0,j]-T[i,j], asymmetric depot detour, and directed temporal reachability.\n"
                "- Apply iterative k-NN asymmetric basin cohesion refinement with balanced load regularization."
            )

        try:
            return self._call_chat_completion(
                system_prompt,
                reflection_prompt,
                max_tokens_override=4096,
            )
        except Exception as exc:
            logger.warning("LLM reflection request failed (%s); using structured fallback reflection.", exc)
            return "Minimize asymmetric detour T[i,j]+T[j,0]-T[i,0], directional asymmetry barrier |T[i,j]-T[j,i]|, and waiting time."

    def _next_mock_heuristic(self, operator_tag: str) -> tuple[str, str]:
        """Deterministically produce progressive algorithmic mutations/crossovers in mock mode."""
        pool = (
            _EUCLIDEAN_MOCK_EVOLUTION_POOL
            if self.domain == "euclidean"
            else _CAIRO_MOCK_EVOLUTION_POOL
        )

        gen_match = re.match(r"g(\d+)_", operator_tag)
        gen_num = int(gen_match.group(1)) if gen_match else 1

        if self.domain == "cairo_osrm":
            if gen_num == 0:
                stage_indices = [0]
            elif gen_num == 1:
                stage_indices = [1, 2]
            else:
                stage_indices = [3, 4]
        else:
            if gen_num == 0:
                stage_indices = [0]
            else:
                stage_indices = [0, 1]

        chosen_idx = stage_indices[self._mock_cursor % len(stage_indices)]
        self._mock_cursor += 1
        base_name, base_code = pool[chosen_idx]

        self._param_variant_idx += 1
        v = self._param_variant_idx
        mutated = base_code

        if self.domain == "cairo_osrm":
            if chosen_idx == 4 and v % 2 == 0:
                weight_sets = [
                    ("0.40 * asym_gap", "0.46 * asym_gap", "0.32 * best_sav", "0.36 * best_sav"),
                    ("0.40 * asym_gap", "0.35 * asym_gap", "0.32 * best_sav", "0.28 * best_sav"),
                    ("0.40 * asym_gap", "0.44 * asym_gap", "0.22 * best_detour", "0.26 * best_detour"),
                ]
                w = weight_sets[(v // 2) % len(weight_sets)]
                mutated = mutated.replace(w[0], w[1]).replace(w[2], w[3])
            elif chosen_idx == 3 and v % 2 == 0:
                mutated = mutated.replace("0.35 * asym_gap", "0.42 * asym_gap").replace(
                    "0.28 * best_sav", "0.32 * best_sav"
                )
        else:
            if chosen_idx == 0 and v % 2 == 0:
                mutated = mutated.replace("0.45 * (np.abs", "0.52 * (np.abs")
            elif chosen_idx == 1 and v % 2 == 0:
                mutated = mutated.replace("0.35 * s_gain", "0.42 * s_gain")

        return f"{operator_tag}_{base_name}", mutated

    def generate_heuristic(
        self,
        system_prompt: str,
        user_prompt: str,
        operator_tag: str = "mut",
    ) -> tuple[str, str]:
        """Generate a new Python heuristic (name, code) via live LLM or mock-evolution mode."""
        if self.mock_mode:
            return self._next_mock_heuristic(operator_tag)

        try:
            raw = self._call_chat_completion(system_prompt, user_prompt)
            code = extract_python_code(raw)
            self._live_call_counter += 1
            lm = self.last_model_used.lower()
            if "lite" in lm:
                short_model = "gem_lite"
            elif "gemini" in lm:
                short_model = "gem_flash"
            elif "70b" in lm:
                short_model = "groq70b"
            elif "8b" in lm:
                short_model = "groq8b"
            else:
                short_model = "llm"
            return f"{short_model}_{operator_tag}_{self._live_call_counter}", code
        except Exception as exc:
            logger.warning(
                "Live LLM heuristic generation failed (%s); falling back to programmatic mutation.",
                exc,
            )
            return self._next_mock_heuristic(f"fallback_{operator_tag}")
