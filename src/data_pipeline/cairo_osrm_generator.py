"""Greater Cairo & Giza Asymmetric Time-Dependent CVRPTW Instance Generator.

Samples realistic urban customer coordinates across Greater Cairo & Giza districts,
constructs N x N asymmetric travel-time and distance matrices via OSRM Table API
(with automatic calibrated synthetic asymmetric fallback when OSRM is offline),
and applies time-dependent rush-hour congestion profiles.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import requests
from dotenv import load_dotenv

from src.data_pipeline.instance_schema import (
    VRPInstance,
    ensure_project_directories,
    load_settings,
)

logger = logging.getLogger(__name__)
load_dotenv(override=True)


# Realistic Greater Cairo & Giza districts with (lat, lon, spread_lat, spread_lon, weight, nile_bank, one_way_factor)
CAIRO_DISTRICTS: list[dict[str, Any]] = [
    {
        "name": "Mohandessin",
        "lat": 30.0561,
        "lon": 31.2001,
        "std_lat": 0.0085,
        "std_lon": 0.0095,
        "weight": 0.13,
        "bank": "west",
        "one_way_intensity": 0.85,
        "congestion_weight": 1.22,
    },
    {
        "name": "Dokki",
        "lat": 30.0385,
        "lon": 31.2121,
        "std_lat": 0.0075,
        "std_lon": 0.0080,
        "weight": 0.11,
        "bank": "west",
        "one_way_intensity": 0.90,
        "congestion_weight": 1.26,
    },
    {
        "name": "Downtown",
        "lat": 30.0444,
        "lon": 31.2357,
        "std_lat": 0.0080,
        "std_lon": 0.0090,
        "weight": 0.13,
        "bank": "east",
        "one_way_intensity": 0.95,
        "congestion_weight": 1.35,
    },
    {
        "name": "Nasr_City",
        "lat": 30.0511,
        "lon": 31.3656,
        "std_lat": 0.0150,
        "std_lon": 0.0180,
        "weight": 0.14,
        "bank": "east",
        "one_way_intensity": 0.72,
        "congestion_weight": 1.18,
    },
    {
        "name": "Maadi",
        "lat": 29.9602,
        "lon": 31.2569,
        "std_lat": 0.0130,
        "std_lon": 0.0140,
        "weight": 0.11,
        "bank": "east",
        "one_way_intensity": 0.65,
        "congestion_weight": 1.12,
    },
    {
        "name": "6th_of_October",
        "lat": 29.9723,
        "lon": 30.9431,
        "std_lat": 0.0190,
        "std_lon": 0.0220,
        "weight": 0.10,
        "bank": "west",
        "one_way_intensity": 0.58,
        "congestion_weight": 1.06,
    },
    {
        "name": "26th_July_Corridor",
        "lat": 30.0420,
        "lon": 31.0850,
        "std_lat": 0.0110,
        "std_lon": 0.0250,
        "weight": 0.09,
        "bank": "west",
        "one_way_intensity": 0.88,
        "congestion_weight": 1.32,
    },
    {
        "name": "Ring_Road_NewCairo",
        "lat": 30.0240,
        "lon": 31.4150,
        "std_lat": 0.0180,
        "std_lon": 0.0220,
        "weight": 0.10,
        "bank": "east",
        "one_way_intensity": 0.75,
        "congestion_weight": 1.16,
    },
    {
        "name": "Heliopolis",
        "lat": 30.0910,
        "lon": 31.3220,
        "std_lat": 0.0120,
        "std_lon": 0.0140,
        "weight": 0.09,
        "bank": "east",
        "one_way_intensity": 0.80,
        "congestion_weight": 1.20,
    },
]

# Central Greater Cairo logistics hub near Nile/Ring Road arterial interchange
DEFAULT_DEPOT_LATLON: tuple[float, float] = (30.0315, 31.2190)
NILE_LONGITUDE_DIVIDER: float = 31.2240


def haversine_matrix_meters(coords_latlon: np.ndarray) -> np.ndarray:
    """Compute exact pairwise Haversine great-circle distance matrix in meters."""
    lat_rad = np.radians(coords_latlon[:, 0])
    lon_rad = np.radians(coords_latlon[:, 1])

    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]

    a = (
        np.sin(dlat * 0.5) ** 2
        + np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * np.sin(dlon * 0.5) ** 2
    )
    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    earth_radius_m = 6371000.0
    dist = earth_radius_m * c
    np.fill_diagonal(dist, 0.0)
    return dist


def sample_cairo_coordinates(
    num_customers: int,
    seed: int = 42,
    depot_latlon: tuple[float, float] = DEFAULT_DEPOT_LATLON,
) -> tuple[np.ndarray, list[str]]:
    """Sample realistic depot + customer (lat, lon) points across Greater Cairo & Giza."""
    rng = np.random.default_rng(seed)
    weights = np.array([d["weight"] for d in CAIRO_DISTRICTS], dtype=np.float64)
    weights = weights / np.sum(weights)

    num_nodes = num_customers + 1
    coords = np.zeros((num_nodes, 2), dtype=np.float64)
    coords[0] = [depot_latlon[0], depot_latlon[1]]
    districts: list[str] = ["Depot_Central_Hub"]

    chosen_indices = rng.choice(len(CAIRO_DISTRICTS), size=num_customers, p=weights)
    for idx, d_idx in enumerate(chosen_indices, start=1):
        spec = CAIRO_DISTRICTS[int(d_idx)]
        lat = float(rng.normal(spec["lat"], spec["std_lat"]))
        lon = float(rng.normal(spec["lon"], spec["std_lon"]))
        # Keep within Greater Cairo bounding box
        lat = float(np.clip(lat, 29.88, 30.18))
        lon = float(np.clip(lon, 30.86, 31.52))
        coords[idx] = [lat, lon]
        districts.append(str(spec["name"]))

    return coords, districts


def _query_osrm_table_chunked(
    coords_latlon: np.ndarray,
    osrm_base_url: str,
    timeout_seconds: float = 6.0,
    chunk_size: int = 80,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Query OSRM Table API in chunks to obtain real asymmetric duration & distance matrices.

    Returns (duration_matrix_sec, distance_matrix_m) on success, or None if unreachable.
    """
    n = len(coords_latlon)
    base = osrm_base_url.rstrip("/")

    # Fast health check on first two coordinates
    probe_coords = (
        f"{coords_latlon[0, 1]:.6f},{coords_latlon[0, 0]:.6f};"
        f"{coords_latlon[1, 1]:.6f},{coords_latlon[1, 0]:.6f}"
    )
    probe_url = f"{base}/table/v1/driving/{probe_coords}?annotations=duration,distance"
    try:
        resp = requests.get(probe_url, timeout=min(timeout_seconds, 3.0))
        if resp.status_code != 200:
            logger.warning(
                "OSRM probe returned HTTP %d at %s; falling back to synthetic Cairo road model.",
                resp.status_code,
                base,
            )
            return None
        probe_data = resp.json()
        if probe_data.get("code") != "Ok":
            logger.warning(
                "OSRM probe code=%s; falling back to synthetic Cairo road model.",
                probe_data.get("code"),
            )
            return None
    except Exception as exc:
        logger.warning(
            "OSRM endpoint unreachable (%s: %s). Falling back to synthetic Cairo asymmetric road generator.",
            base,
            exc,
        )
        return None

    durations = np.zeros((n, n), dtype=np.float64)
    distances = np.zeros((n, n), dtype=np.float64)

    # Chunked source x destination queries to respect OSRM URL & max-table limits
    try:
        for src_start in range(0, n, chunk_size):
            src_end = min(n, src_start + chunk_size)
            src_indices = list(range(src_start, src_end))

            for dst_start in range(0, n, chunk_size):
                dst_end = min(n, dst_start + chunk_size)
                dst_indices = list(range(dst_start, dst_end))

                if src_start == dst_start and src_end == dst_end:
                    combined = src_indices
                    src_local = list(range(len(src_indices)))
                    dst_local = list(range(len(dst_indices)))
                else:
                    combined = src_indices + dst_indices
                    src_local = list(range(len(src_indices)))
                    dst_local = list(range(len(src_indices), len(combined)))

                coord_str = ";".join(
                    f"{coords_latlon[i, 1]:.6f},{coords_latlon[i, 0]:.6f}" for i in combined
                )
                src_param = ";".join(str(i) for i in src_local)
                dst_param = ";".join(str(i) for i in dst_local)
                url = (
                    f"{base}/table/v1/driving/{coord_str}"
                    f"?annotations=duration,distance&sources={src_param}&destinations={dst_param}"
                )
                response = requests.get(url, timeout=timeout_seconds)
                response.raise_for_status()
                payload = response.json()
                if payload.get("code") != "Ok":
                    raise RuntimeError(f"OSRM error: {payload.get('code')}")

                dur_block = np.asarray(payload["durations"], dtype=np.float64)
                dist_block = np.asarray(payload["distances"], dtype=np.float64)

                # Replace any rare unreachable None/NaN entries with Haversine fallback
                if np.isnan(dur_block).any() or np.isnan(dist_block).any():
                    fallback_dist = haversine_matrix_meters(coords_latlon[combined])
                    sub_fb_dist = fallback_dist[np.ix_(src_local, dst_local)] * 1.35
                    sub_fb_dur = sub_fb_dist / 8.5
                    dist_block = np.where(np.isnan(dist_block), sub_fb_dist, dist_block)
                    dur_block = np.where(np.isnan(dur_block), sub_fb_dur, dur_block)

                durations[src_start:src_end, dst_start:dst_end] = dur_block
                distances[src_start:src_end, dst_start:dst_end] = dist_block

        np.fill_diagonal(durations, 0.0)
        np.fill_diagonal(distances, 0.0)
        logger.info("Successfully constructed %dx%d asymmetric matrix via live OSRM (%s).", n, n, base)
        return durations, distances
    except Exception as exc:
        logger.warning(
            "OSRM chunked query failed mid-transfer (%s). Switching to synthetic Cairo fallback.",
            exc,
        )
        return None


def _build_synthetic_cairo_asymmetric_matrices(
    coords_latlon: np.ndarray,
    districts: list[str],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated synthetic asymmetric Greater Cairo road-network matrix builder.

    Explicitly models:
      1. Urban road circuity over Haversine distance (1.28x - 1.44x).
      2. Nile River directional bridge crossings (West Bank Giza <-> East Bank Cairo)
         with asymmetric ramp access & toll/merge detours.
      3. One-way thoroughfares (Downtown, Dokki, Mohandessin) and U-turn highway loops
         (26th of July Corridor, Ring Road), inducing realistic 15%-40% asymmetry.
      4. District-specific average urban speeds (18-55 km/h depending on arterial vs dense core).
    """
    rng = np.random.default_rng(seed + 911)
    n = len(coords_latlon)
    haversine_m = haversine_matrix_meters(coords_latlon)

    district_map = {d["name"]: d for d in CAIRO_DISTRICTS}
    one_way_vec = np.zeros(n, dtype=np.float64)
    cong_vec = np.ones(n, dtype=np.float64)
    is_east_bank = coords_latlon[:, 1] >= NILE_LONGITUDE_DIVIDER

    for i, d_name in enumerate(districts):
        if d_name in district_map:
            one_way_vec[i] = float(district_map[d_name]["one_way_intensity"])
            cong_vec[i] = float(district_map[d_name]["congestion_weight"])
        else:
            one_way_vec[i] = 0.70
            cong_vec[i] = 1.15

    # Bearing angle from i to j for directional one-way & corridor physics
    dlat = coords_latlon[None, :, 0] - coords_latlon[:, None, 0]
    dlon = coords_latlon[None, :, 1] - coords_latlon[:, None, 1]
    bearing = np.arctan2(dlon, dlat)  # [-pi, pi]

    # Spatial corridor dominant one-way orientation per node
    preferred_angle = rng.uniform(-math.pi, math.pi, size=n)
    # Alignment penalty: moving against local one-way orientation forces U-turn/block loop
    against_flow = 0.5 * (1.0 - np.cos(bearing - preferred_angle[:, None]))  # [0, 1]
    dest_entry_against = 0.5 * (1.0 - np.cos(bearing - preferred_angle[None, :]))

    # One-way & U-turn detour distance (meters): strongly asymmetric since bearing(i,j) != bearing(j,i)
    mean_one_way = 0.5 * (one_way_vec[:, None] + one_way_vec[None, :])
    u_turn_detour_m = (
        mean_one_way
        * (380.0 * against_flow + 420.0 * dest_entry_against)
        * (1.0 + 0.35 * np.exp(-haversine_m / 4000.0))
    )

    # Nile bridge crossing directional detour
    west_to_east = (~is_east_bank[:, None]) & is_east_bank[None, :]
    east_to_west = is_east_bank[:, None] & (~is_east_bank[None, :])
    bridge_detour_m = np.zeros((n, n), dtype=np.float64)
    bridge_detour_m[west_to_east] = rng.uniform(1100.0, 2600.0, size=int(np.sum(west_to_east)))
    bridge_detour_m[east_to_west] = rng.uniform(650.0, 1850.0, size=int(np.sum(east_to_west)))

    # Base urban road circuity (slight asymmetric ramp variance)
    circuity = rng.uniform(1.26, 1.42, size=(n, n))
    distance_m = haversine_m * circuity + u_turn_detour_m + bridge_detour_m
    np.fill_diagonal(distance_m, 0.0)

    # Speed model (m/s): longer highway trips (Ring Road, 26th July) faster than short inner-city legs
    # Short urban trips ~ 6.0-8.5 m/s (21-31 km/h); long arterial trips ~ 11-15 m/s (40-54 km/h)
    highway_blend = np.clip((haversine_m - 2500.0) / 14000.0, 0.0, 1.0)
    base_speed_mps = 6.8 + 6.5 * highway_blend

    # Asymmetric directional speed friction (elevation, ramp merges, signal phasing, corridor direction)
    directional_friction = (
        1.0
        + 0.24 * mean_one_way * against_flow
        + 0.16 * (cong_vec[:, None] - 1.0)
        + 0.18 * (cong_vec[None, :] - 1.0)
        + rng.uniform(-0.04, 0.09, size=(n, n))
    )
    # Bridge bottleneck time penalty (seconds)
    bridge_time_penalty = np.zeros((n, n), dtype=np.float64)
    bridge_time_penalty[west_to_east] = rng.uniform(220.0, 520.0, size=int(np.sum(west_to_east)))
    bridge_time_penalty[east_to_west] = rng.uniform(140.0, 390.0, size=int(np.sum(east_to_west)))

    # U-turn signal/intersection wait time penalty (seconds)
    u_turn_wait_sec = mean_one_way * (75.0 * against_flow + 65.0 * dest_entry_against)

    free_flow_duration = (distance_m / base_speed_mps) * directional_friction + bridge_time_penalty + u_turn_wait_sec
    free_flow_duration = np.maximum(free_flow_duration, 25.0)
    np.fill_diagonal(free_flow_duration, 0.0)

    return free_flow_duration, distance_m


def compute_time_dependent_multiplier(
    departure_times_sec: np.ndarray,
    coords_latlon: np.ndarray,
    td_profile: dict[str, Any],
) -> np.ndarray:
    """Compute N x N time-dependent rush-hour travel-time multipliers for node departures.

    departure_times_sec[i] represents the expected departure timestamp from node i
    (seconds after 06:00). Evaluates morning rush (07:30-10:00), school rush (14:00-16:30),
    and evening rush (18:00-21:00) with directional Nile bridge rush-hour asymmetry.
    """
    n = len(departure_times_sec)
    mult = np.full((n, n), float(td_profile.get("base_multiplier", 1.0)), dtype=np.float64)

    is_east = coords_latlon[:, 1] >= NILE_LONGITUDE_DIVIDER
    west_to_east = (~is_east[:, None]) & is_east[None, :]
    east_to_west = is_east[:, None] & (~is_east[None, :])

    morning = td_profile.get("morning_rush", {})
    school = td_profile.get("school_rush", {})
    evening = td_profile.get("evening_rush", {})

    m_start, m_end = float(morning.get("start_sec", 5400)), float(morning.get("end_sec", 14400))
    m_mult = float(morning.get("multiplier", 1.48))
    m_bridge = float(morning.get("bridge_extra_penalty", 1.25))

    s_start, s_end = float(school.get("start_sec", 28800)), float(school.get("end_sec", 37800))
    s_mult = float(school.get("multiplier", 1.35))
    s_bridge = float(school.get("bridge_extra_penalty", 1.15))

    e_start, e_end = float(evening.get("start_sec", 43200)), float(evening.get("end_sec", 54000))
    e_mult = float(evening.get("multiplier", 1.55))
    e_bridge = float(evening.get("bridge_extra_penalty", 1.30))

    for i in range(n):
        t_dep = float(departure_times_sec[i])
        if m_start <= t_dep <= m_end:
            mult[i, :] *= m_mult
            # Morning inbound rush: West Bank (Giza/October) -> East Bank (Downtown/Nasr City)
            mult[i, west_to_east[i]] *= m_bridge
        elif s_start <= t_dep <= s_end:
            mult[i, :] *= s_mult
            mult[i, west_to_east[i] | east_to_west[i]] *= s_bridge
        elif e_start <= t_dep <= e_end:
            mult[i, :] *= e_mult
            # Evening outbound rush: East Bank -> West Bank
            mult[i, east_to_west[i]] *= e_bridge

    np.fill_diagonal(mult, 1.0)
    return mult


def generate_cairo_osrm_instance(
    num_customers: int,
    instance_index: int = 1,
    seed: int = 42,
    settings: dict[str, Any] | None = None,
    use_live_osrm: bool | None = None,
    save_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> VRPInstance:
    """Generate a Greater Cairo & Giza Asymmetric Time-Dependent CVRPTW instance."""
    cfg = settings if settings is not None else load_settings()
    data_cfg = cfg.get("data", {})
    osrm_cfg = data_cfg.get("osrm", {})
    td_profile = data_cfg.get("time_dependent_profiles", {})

    effective_seed = seed + num_customers * 53 + instance_index * 19
    rng = np.random.default_rng(effective_seed)

    coords, districts = sample_cairo_coordinates(num_customers=num_customers, seed=effective_seed)
    num_nodes = num_customers + 1

    osrm_url = os.getenv("OSRM_BASE_URL", osrm_cfg.get("base_url", "http://localhost:5000"))
    timeout_sec = float(os.getenv("OSRM_TIMEOUT_SECONDS", osrm_cfg.get("timeout_seconds", 6)))
    chunk_size = int(osrm_cfg.get("chunk_size", 80))
    try_live = bool(osrm_cfg.get("use_live_osrm", True)) if use_live_osrm is None else use_live_osrm

    matrix_source = "synthetic_cairo_fallback"
    osrm_result: tuple[np.ndarray, np.ndarray] | None = None
    if try_live:
        osrm_result = _query_osrm_table_chunked(
            coords_latlon=coords,
            osrm_base_url=osrm_url,
            timeout_seconds=timeout_sec,
            chunk_size=chunk_size,
        )

    if osrm_result is not None:
        base_duration, distance_m = osrm_result
        matrix_source = "osrm_live"
    else:
        base_duration, distance_m = _build_synthetic_cairo_asymmetric_matrices(
            coords_latlon=coords,
            districts=districts,
            seed=effective_seed,
        )
        matrix_source = "synthetic_cairo_fallback"

    logger.info(
        "Cairo instance N=%d (idx=%d) constructed using matrix_source=%s",
        num_customers,
        instance_index,
        matrix_source,
    )

    vehicle_capacity = int(data_cfg.get("default_vehicle_capacity", 200))
    horizon = float(data_cfg.get("horizon_seconds", 54000))  # 15 hours: 06:00 to 21:00
    base_service = float(data_cfg.get("default_service_time_sec", 300))

    demands = np.zeros(num_nodes, dtype=np.int64)
    demands[1:] = rng.integers(8, 35, size=num_customers)

    service_times = np.zeros(num_nodes, dtype=np.float64)
    service_times[1:] = rng.uniform(0.8 * base_service, 1.3 * base_service, size=num_customers)
    service_times = np.round(service_times, 1)

    # First-pass customer time windows distributed across morning, midday, school, and evening shifts
    # Guaranteeing feasibility even after peak rush-hour multipliers (~1.95x worst-case)
    max_mult_bound = 2.05
    time_windows = np.zeros((num_nodes, 2), dtype=np.float64)
    time_windows[0] = [0.0, horizon]

    shift_centers = [7200.0, 16200.0, 27000.0, 34200.0, 44400.0]
    for i in range(1, num_nodes):
        t_out_safe = float(base_duration[0, i]) * max_mult_bound + 120.0
        t_back_safe = float(base_duration[i, 0]) * max_mult_bound + 120.0
        earliest_feasible = min(t_out_safe, horizon * 0.35)
        latest_start = max(
            earliest_feasible + 1200.0,
            horizon - service_times[i] - t_back_safe,
        )
        anchor = float(rng.choice(shift_centers)) + float(rng.normal(0.0, 3600.0))
        width = float(rng.uniform(3600.0, 7200.0))  # 1 to 2 hour delivery window
        ready = float(np.clip(anchor - 0.5 * width, earliest_feasible, latest_start - 900.0))
        due = float(min(latest_start, ready + width))
        if due < ready + 900.0:
            due = min(horizon - service_times[i] - t_back_safe, ready + 1200.0)
            ready = max(earliest_feasible, due - 1200.0)
        time_windows[i] = [round(ready, 1), round(due, 1)]

    # Apply Time-Dependent Congestion Profile based on each node's expected departure window
    expected_departure = np.zeros(num_nodes, dtype=np.float64)
    expected_departure[0] = 3600.0  # Early dispatch wave at 07:00
    expected_departure[1:] = 0.5 * (time_windows[1:, 0] + time_windows[1:, 1]) + service_times[1:]

    td_mult = compute_time_dependent_multiplier(
        departure_times_sec=expected_departure,
        coords_latlon=coords,
        td_profile=td_profile,
    )
    td_travel_time = np.round(base_duration * td_mult, 2)
    np.fill_diagonal(td_travel_time, 0.0)

    # Final safety assertion on depot reachability under effective time-dependent travel times
    for i in range(1, num_nodes):
        min_ready = float(td_travel_time[0, i]) + 30.0
        max_due = horizon - float(service_times[i]) - float(td_travel_time[i, 0]) - 30.0
        if time_windows[i, 1] < min_ready:
            time_windows[i, 0] = round(min_ready, 1)
            time_windows[i, 1] = round(min(max_due, min_ready + 3600.0), 1)
        if time_windows[i, 0] > max_due:
            time_windows[i, 1] = round(max_due, 1)
            time_windows[i, 0] = round(max(min_ready, max_due - 3600.0), 1)

    instance_id = f"CAIRO_TD_{num_customers}_{instance_index:02d}"
    instance = VRPInstance(
        instance_id=instance_id,
        domain="cairo_osrm",
        num_nodes=num_nodes,
        coords=coords,
        demands=demands,
        vehicle_capacity=vehicle_capacity,
        time_windows=time_windows,
        service_times=service_times,
        travel_time_matrix=td_travel_time,
        distance_matrix=np.round(distance_m, 2),
        is_asymmetric=True,
        metadata={
            "scale": num_customers,
            "seed": effective_seed,
            "matrix_source": matrix_source,
            "districts": districts,
            "horizon_seconds": horizon,
            "time_dependent_profiles": td_profile,
        },
    )
    instance.metadata["asymmetry_stats"] = instance.compute_asymmetry_stats()

    if save_dir is not None:
        instance.save(save_dir)
    if processed_dir is not None:
        processed_dir.mkdir(parents=True, exist_ok=True)
        np.save(processed_dir / f"{instance_id}_travel_time.npy", instance.travel_time_matrix)

    return instance


def load_or_generate_cairo_suite(
    scales: Sequence[int] = (100, 200, 400, 600, 1000),
    instances_per_scale: int = 2,
    seed: int = 42,
    use_live_osrm: bool | None = None,
    settings: dict[str, Any] | None = None,
) -> list[VRPInstance]:
    """Load cached Greater Cairo asymmetric instances or generate them on demand."""
    cfg = settings if settings is not None else load_settings()
    dirs = ensure_project_directories(cfg)
    cairo_dir = dirs["cairo_osrm_dir"]
    processed_dir = dirs["processed_dir"]

    suite: list[VRPInstance] = []
    for n_cust in scales:
        for idx in range(1, instances_per_scale + 1):
            instance_id = f"CAIRO_TD_{n_cust}_{idx:02d}"
            meta_file = cairo_dir / f"{instance_id}.json"
            npz_file = cairo_dir / f"{instance_id}.npz"
            if meta_file.exists() and npz_file.exists():
                suite.append(VRPInstance.load(cairo_dir, instance_id))
            else:
                inst = generate_cairo_osrm_instance(
                    num_customers=n_cust,
                    instance_index=idx,
                    seed=seed,
                    settings=cfg,
                    use_live_osrm=use_live_osrm,
                    save_dir=cairo_dir,
                    processed_dir=processed_dir,
                )
                suite.append(inst)
    logger.info("Loaded/generated %d Cairo-OSRM asymmetric CVRPTW instances.", len(suite))
    return suite
