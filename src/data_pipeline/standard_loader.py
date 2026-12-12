"""Standard Solomon & Gehring-Homberger CVRPTW benchmark parser and generator."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from src.data_pipeline.instance_schema import (
    VRPInstance,
    ensure_project_directories,
    load_settings,
)

logger = logging.getLogger(__name__)


def parse_solomon_file(file_path: Path) -> VRPInstance:
    """Parse a standard Solomon or Gehring-Homberger CVRPTW .txt file."""
    lines = [line.strip() for line in file_path.read_text(encoding="utf-8").splitlines()]
    instance_name = file_path.stem

    vehicle_capacity = 200
    customer_rows: list[list[float]] = []

    reading_vehicle = False
    reading_customers = False

    for line in lines:
        if not line:
            continue
        upper = line.upper()
        if "NUMBER" in upper and "CAPACITY" in upper:
            reading_vehicle = True
            continue
        if reading_vehicle:
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                vehicle_capacity = int(parts[1])
                reading_vehicle = False
            continue
        if "CUST" in upper and "XCOORD" in upper:
            reading_customers = True
            continue
        if reading_customers:
            parts = line.split()
            if len(parts) >= 7:
                try:
                    row = [float(val) for val in parts[:7]]
                    customer_rows.append(row)
                except ValueError:
                    continue

    if len(customer_rows) < 2:
        raise ValueError(f"Failed to parse customer rows from {file_path}")

    arr = np.asarray(customer_rows, dtype=np.float64)
    # Sort by CUST NO. to guarantee depot 0 is first
    order = np.argsort(arr[:, 0])
    arr = arr[order]

    coords = arr[:, 1:3]
    demands = np.rint(arr[:, 3]).astype(np.int64)
    demands[0] = 0
    time_windows = arr[:, 4:6]
    service_times = arr[:, 6]

    diff = coords[:, None, :] - coords[None, :, :]
    dist_matrix = np.sqrt(np.sum(diff * diff, axis=-1))
    np.fill_diagonal(dist_matrix, 0.0)

    return VRPInstance(
        instance_id=instance_name,
        domain="euclidean",
        num_nodes=len(arr),
        coords=coords,
        demands=demands,
        vehicle_capacity=vehicle_capacity,
        time_windows=time_windows,
        service_times=service_times,
        travel_time_matrix=dist_matrix.copy(),
        distance_matrix=dist_matrix,
        is_asymmetric=False,
        metadata={
            "source_file": str(file_path),
            "matrix_source": "euclidean",
            "format": "solomon_gehring_homberger",
        },
    )


def write_solomon_file(instance: VRPInstance, file_path: Path) -> Path:
    """Write a Euclidean VRPInstance in standard Solomon / Gehring-Homberger .txt format."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    num_vehicles = max(25, instance.num_customers // 4)
    lines: list[str] = [
        instance.instance_id,
        "",
        "VEHICLE",
        "NUMBER     CAPACITY",
        f"  {num_vehicles:<10d}{instance.vehicle_capacity}",
        "",
        "CUSTOMER",
        "CUST NO.  XCOORD.   YCOORD.    DEMAND   READY TIME  DUE DATE   SERVICE TIME",
        "",
    ]
    for idx in range(instance.num_nodes):
        lines.append(
            f"{idx:5d}"
            f"{instance.coords[idx, 0]:10.2f}"
            f"{instance.coords[idx, 1]:10.2f}"
            f"{int(instance.demands[idx]):10d}"
            f"{instance.time_windows[idx, 0]:12.2f}"
            f"{instance.time_windows[idx, 1]:12.2f}"
            f"{instance.service_times[idx]:12.2f}"
        )

    file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return file_path


def generate_gehring_homberger_instance(
    num_customers: int,
    family: str = "RC1",
    instance_index: int = 1,
    seed: int = 42,
    save_dir: Path | None = None,
) -> VRPInstance:
    """Generate a Gehring-Homberger / Solomon style CVRPTW instance at scale N.

    Supports families:
      - C1: geographically clustered customers with tight time windows
      - R1: uniformly scattered customers with tight time windows
      - RC1: mixed clustered and random customers with tight time windows
    """
    rng = np.random.default_rng(seed + num_customers * 31 + instance_index * 17)
    num_nodes = num_customers + 1

    # Spatial scaling matching Gehring & Homberger benchmark conventions
    coord_span = 100.0 * math.sqrt(max(1.0, num_customers / 100.0))
    depot_xy = np.array([coord_span * 0.5, coord_span * 0.5], dtype=np.float64)

    coords = np.zeros((num_nodes, 2), dtype=np.float64)
    coords[0] = depot_xy

    family_upper = family.upper()
    if family_upper.startswith("C"):
        num_centers = max(6, int(round(math.sqrt(num_customers) * 0.8)))
        centers = rng.uniform(0.1 * coord_span, 0.9 * coord_span, size=(num_centers, 2))
        cluster_std = 0.045 * coord_span
        for i in range(1, num_nodes):
            c_idx = int(rng.integers(0, num_centers))
            pt = centers[c_idx] + rng.normal(0.0, cluster_std, size=2)
            coords[i] = np.clip(pt, 0.0, coord_span)
    elif family_upper.startswith("R") and not family_upper.startswith("RC"):
        coords[1:] = rng.uniform(0.0, coord_span, size=(num_customers, 2))
    else:
        # Mixed RC1: 50% clustered, 50% random
        half = num_customers // 2
        num_centers = max(5, int(round(math.sqrt(num_customers) * 0.6)))
        centers = rng.uniform(0.1 * coord_span, 0.9 * coord_span, size=(num_centers, 2))
        cluster_std = 0.05 * coord_span
        for i in range(1, half + 1):
            c_idx = int(rng.integers(0, num_centers))
            pt = centers[c_idx] + rng.normal(0.0, cluster_std, size=2)
            coords[i] = np.clip(pt, 0.0, coord_span)
        coords[half + 1 :] = rng.uniform(0.0, coord_span, size=(num_customers - half, 2))

    # Symmetric Euclidean travel-time & distance matrix
    diff = coords[:, None, :] - coords[None, :, :]
    dist_matrix = np.sqrt(np.sum(diff * diff, axis=-1))
    np.fill_diagonal(dist_matrix, 0.0)

    vehicle_capacity = 200
    demands = np.zeros(num_nodes, dtype=np.int64)
    demands[1:] = rng.integers(5, 36, size=num_customers)

    service_time_val = 20.0 if family_upper.startswith("C") else 10.0
    service_times = np.zeros(num_nodes, dtype=np.float64)
    service_times[1:] = service_time_val

    max_depot_dist = float(np.max(dist_matrix[0, 1:]))
    horizon = max(480.0, round(max_depot_dist * 6.0 + service_time_val * 12.0, 2))

    time_windows = np.zeros((num_nodes, 2), dtype=np.float64)
    time_windows[0] = [0.0, horizon]

    # Generate tight yet guaranteed-feasible time windows
    for i in range(1, num_nodes):
        t_from_depot = float(dist_matrix[0, i])
        t_to_depot = float(dist_matrix[i, 0])
        earliest_feasible = t_from_depot + 1.0
        latest_start = max(
            earliest_feasible + 5.0,
            horizon - service_times[i] - t_to_depot - 5.0,
        )
        # Window width ~ 12% - 24% of horizon
        width = float(rng.uniform(0.12 * horizon, 0.24 * horizon))
        center_low = earliest_feasible + 0.1 * width
        center_high = max(center_low + 1.0, latest_start - 0.1 * width)
        center = float(rng.uniform(center_low, center_high))
        ready = max(earliest_feasible, center - 0.5 * width)
        due = min(latest_start, ready + width)
        if due < ready + 10.0:
            due = min(horizon - service_times[i] - t_to_depot, ready + 15.0)
            ready = max(earliest_feasible, due - 15.0)
        time_windows[i] = [round(ready, 2), round(due, 2)]

    instance_id = f"GH_{family_upper}_{num_customers}_{instance_index:02d}"
    instance = VRPInstance(
        instance_id=instance_id,
        domain="euclidean",
        num_nodes=num_nodes,
        coords=coords,
        demands=demands,
        vehicle_capacity=vehicle_capacity,
        time_windows=time_windows,
        service_times=service_times,
        travel_time_matrix=dist_matrix.copy(),
        distance_matrix=dist_matrix,
        is_asymmetric=False,
        metadata={
            "family": family_upper,
            "scale": num_customers,
            "seed": seed,
            "matrix_source": "euclidean",
            "horizon": horizon,
        },
    )

    if save_dir is not None:
        txt_path = save_dir / f"{instance_id}.txt"
        write_solomon_file(instance, txt_path)
        instance.metadata["source_file"] = str(txt_path)

    return instance


CANONICAL_SINTEF_TEST_BY_SCALE: dict[int, tuple[str, ...]] = {
    100: ("C101", "R101", "R102", "RC101", "RC102"),
    200: ("C1_2_1", "R1_2_1", "R1_2_2", "RC1_2_1", "RC1_2_2"),
    400: ("C1_4_1", "R1_4_1", "R1_4_2", "RC1_4_1", "RC1_4_2"),
    600: ("C1_6_1", "R1_6_1", "R1_6_2", "RC1_6_1", "RC1_6_2"),
    1000: ("C1_10_1", "R1_10_1", "R1_10_2", "RC1_10_1", "RC1_10_2"),
}

CANONICAL_SINTEF_VAL_BY_SCALE: dict[int, tuple[str, ...]] = {
    100: ("RC105",),
    200: ("RC1_2_5",),
    400: ("RC1_4_5",),
}


def load_or_generate_standard_suite(
    scales: Sequence[int] = (100, 200, 400, 600, 1000),
    instances_per_scale: int = 5,
    families: Sequence[str] = ("RC1", "R1", "C1"),
    seed: int = 42,
    save_dir: Path | None = None,
) -> list[VRPInstance]:
    """Load canonical SINTEF Solomon/Gehring-Homberger .txt benchmarks from save_dir.

    Falls back to synthetic Solomon/GH-style generation ONLY if canonical .txt
    files are absent in save_dir.
    """
    if save_dir is None:
        dirs = ensure_project_directories(load_settings())
        save_dir = dirs["benchmarks_dir"]
    save_dir.mkdir(parents=True, exist_ok=True)

    is_val_dir = "val" in save_dir.name.lower()
    canonical_map = CANONICAL_SINTEF_VAL_BY_SCALE if is_val_dir else CANONICAL_SINTEF_TEST_BY_SCALE

    suite: list[VRPInstance] = []
    for n_cust in scales:
        canonical_names = canonical_map.get(int(n_cust), ())
        loaded_for_scale: list[VRPInstance] = []
        for stem in canonical_names[:instances_per_scale]:
            txt_path = save_dir / f"{stem}.txt"
            if txt_path.exists():
                inst = parse_solomon_file(txt_path)
                fam = "RC1" if stem.upper().startswith("RC") else ("C1" if stem.upper().startswith("C") else "R1")
                inst.metadata["family"] = fam
                inst.metadata["scale"] = n_cust
                inst.metadata["benchmark_origin"] = "sintef_canonical"
                loaded_for_scale.append(inst)

        if len(loaded_for_scale) == instances_per_scale:
            suite.extend(loaded_for_scale)
            continue

        # Fallback to synthetic generation if canonical files were not downloaded
        for idx in range(1, instances_per_scale + 1):
            family = families[(idx - 1) % len(families)]
            instance_id = f"SYN_GH_{family.upper()}_{n_cust}_{idx:02d}"
            txt_path = save_dir / f"{instance_id}.txt"
            if txt_path.exists():
                inst = parse_solomon_file(txt_path)
                inst.metadata["family"] = family.upper()
                inst.metadata["scale"] = n_cust
                inst.metadata["benchmark_origin"] = "synthetic_gh_style"
                suite.append(inst)
            else:
                inst = generate_gehring_homberger_instance(
                    num_customers=n_cust,
                    family=family,
                    instance_index=idx,
                    seed=seed,
                    save_dir=save_dir,
                )
                inst.metadata["benchmark_origin"] = "synthetic_gh_style"
                suite.append(inst)
    logger.info("Loaded %d standard Euclidean CVRPTW instances from %s.", len(suite), save_dir)
    return suite
