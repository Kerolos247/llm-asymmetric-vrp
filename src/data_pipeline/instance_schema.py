"""Unified data schemas, serialization, and configuration helpers for VRP instances."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src import PROJECT_ROOT


def load_settings(config_path: Path | None = None) -> dict[str, Any]:
    """Load global YAML settings from config/settings.yaml."""
    resolved_path: Path = (
        config_path
        if config_path is not None
        else PROJECT_ROOT / "config" / "settings.yaml"
    )
    if not resolved_path.exists():
        raise FileNotFoundError(f"Settings file not found: {resolved_path}")
    with resolved_path.open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = yaml.safe_load(handle)
    return data


def ensure_project_directories(settings: dict[str, Any] | None = None) -> dict[str, Path]:
    """Ensure all configured workspace directories exist and return their Paths."""
    cfg = settings if settings is not None else load_settings()
    proj = cfg.get("project", {})
    dir_keys = [
        "data_dir",
        "benchmarks_dir",
        "cairo_osrm_dir",
        "processed_dir",
        "evolved_artifacts_dir",
        "paper_dir",
        "tables_dir",
        "figures_dir",
    ]
    resolved: dict[str, Path] = {}
    for key in dir_keys:
        rel_str = proj.get(key, key.replace("_dir", ""))
        path = PROJECT_ROOT / Path(rel_str)
        path.mkdir(parents=True, exist_ok=True)
        resolved[key] = path
    return resolved


@dataclass
class VRPInstance:
    """Unified representation for both symmetric Euclidean and asymmetric Cairo CVRPTW."""

    instance_id: str
    domain: str  # "euclidean" or "cairo_osrm"
    num_nodes: int
    coords: np.ndarray  # shape (N, 2) -> (x, y) or (lat, lon)
    demands: np.ndarray  # shape (N,) int64, depot 0 has demand 0
    vehicle_capacity: int
    time_windows: np.ndarray  # shape (N, 2) float64 -> [early, late]
    service_times: np.ndarray  # shape (N,) float64
    travel_time_matrix: np.ndarray  # shape (N, N) float64
    distance_matrix: np.ndarray  # shape (N, N) float64
    is_asymmetric: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.coords = np.asarray(self.coords, dtype=np.float64)
        self.demands = np.asarray(self.demands, dtype=np.int64)
        self.time_windows = np.asarray(self.time_windows, dtype=np.float64)
        self.service_times = np.asarray(self.service_times, dtype=np.float64)
        self.travel_time_matrix = np.asarray(self.travel_time_matrix, dtype=np.float64)
        self.distance_matrix = np.asarray(self.distance_matrix, dtype=np.float64)

        n = self.num_nodes
        if self.coords.shape != (n, 2):
            raise ValueError(f"coords shape {self.coords.shape} != ({n}, 2)")
        if self.demands.shape != (n,):
            raise ValueError(f"demands shape {self.demands.shape} != ({n},)")
        if self.time_windows.shape != (n, 2):
            raise ValueError(f"time_windows shape {self.time_windows.shape} != ({n}, 2)")
        if self.service_times.shape != (n,):
            raise ValueError(f"service_times shape {self.service_times.shape} != ({n},)")
        if self.travel_time_matrix.shape != (n, n):
            raise ValueError(
                f"travel_time_matrix shape {self.travel_time_matrix.shape} != ({n}, {n})"
            )
        if self.distance_matrix.shape != (n, n):
            raise ValueError(
                f"distance_matrix shape {self.distance_matrix.shape} != ({n}, {n})"
            )

    @property
    def num_customers(self) -> int:
        """Number of customer nodes excluding depot 0."""
        return self.num_nodes - 1

    def compute_asymmetry_stats(self) -> dict[str, float]:
        """Compute quantitative asymmetry diagnostics on travel_time_matrix."""
        t = self.travel_time_matrix
        diff = np.abs(t - t.T)
        denom = np.maximum(np.maximum(t, t.T), 1e-6)
        rel = diff / denom
        mask = ~np.eye(self.num_nodes, dtype=bool)
        rel_offdiag = rel[mask]
        diff_offdiag = diff[mask]
        return {
            "mean_abs_asymmetry": float(np.mean(diff_offdiag)),
            "max_abs_asymmetry": float(np.max(diff_offdiag)),
            "mean_rel_asymmetry": float(np.mean(rel_offdiag)),
            "p95_rel_asymmetry": float(np.percentile(rel_offdiag, 95)),
            "fraction_gt_5pct": float(np.mean(rel_offdiag > 0.05)),
            "fraction_gt_15pct": float(np.mean(rel_offdiag > 0.15)),
        }

    def apply_cost_modifier(
        self,
        multiplier_matrix: np.ndarray,
        label: str = "external_traffic_modifier",
    ) -> "VRPInstance":
        """Return a new VRPInstance with externally injected congestion/POI weights."""
        mult = np.asarray(multiplier_matrix, dtype=np.float64)
        if mult.shape != (self.num_nodes, self.num_nodes):
            raise ValueError(
                f"multiplier_matrix shape {mult.shape} != ({self.num_nodes}, {self.num_nodes})"
            )
        modified_time = self.travel_time_matrix * mult
        np.fill_diagonal(modified_time, 0.0)
        new_meta = dict(self.metadata)
        new_meta["cost_modifier"] = label
        is_asym = bool(np.max(np.abs(modified_time - modified_time.T)) > 1e-6)
        return VRPInstance(
            instance_id=f"{self.instance_id}_{label}",
            domain=self.domain,
            num_nodes=self.num_nodes,
            coords=self.coords.copy(),
            demands=self.demands.copy(),
            vehicle_capacity=self.vehicle_capacity,
            time_windows=self.time_windows.copy(),
            service_times=self.service_times.copy(),
            travel_time_matrix=modified_time,
            distance_matrix=self.distance_matrix.copy(),
            is_asymmetric=is_asym,
            metadata=new_meta,
        )

    def save(self, directory: Path) -> tuple[Path, Path]:
        """Persist instance metadata (.json) and numerical arrays (.npz)."""
        directory.mkdir(parents=True, exist_ok=True)
        meta_path = directory / f"{self.instance_id}.json"
        npz_path = directory / f"{self.instance_id}.npz"

        payload = {
            "instance_id": self.instance_id,
            "domain": self.domain,
            "num_nodes": self.num_nodes,
            "vehicle_capacity": int(self.vehicle_capacity),
            "is_asymmetric": bool(self.is_asymmetric),
            "metadata": self.metadata,
        }
        with meta_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

        np.savez_compressed(
            npz_path,
            coords=self.coords,
            demands=self.demands,
            time_windows=self.time_windows,
            service_times=self.service_times,
            travel_time_matrix=self.travel_time_matrix,
            distance_matrix=self.distance_matrix,
        )
        return meta_path, npz_path

    @classmethod
    def load(cls, directory: Path, instance_id: str) -> "VRPInstance":
        """Load a previously saved VRPInstance from disk."""
        meta_path = directory / f"{instance_id}.json"
        npz_path = directory / f"{instance_id}.npz"
        with meta_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        arrays = np.load(npz_path)
        return cls(
            instance_id=payload["instance_id"],
            domain=payload["domain"],
            num_nodes=int(payload["num_nodes"]),
            coords=arrays["coords"],
            demands=arrays["demands"],
            vehicle_capacity=int(payload["vehicle_capacity"]),
            time_windows=arrays["time_windows"],
            service_times=arrays["service_times"],
            travel_time_matrix=arrays["travel_time_matrix"],
            distance_matrix=arrays["distance_matrix"],
            is_asymmetric=bool(payload["is_asymmetric"]),
            metadata=payload.get("metadata", {}),
        )


@dataclass
class VRPSolution:
    """Standardized evaluation result for a CVRPTW solver or decomposed heuristic."""

    instance_id: str
    method_name: str
    routes: list[list[int]]
    clusters: list[list[int]]
    total_travel_time: float
    total_distance: float
    num_vehicles: int
    dropped_nodes: list[int]
    tw_violation_count: int
    tw_violation_total: float
    capacity_violation_count: int
    is_feasible: bool
    runtime_sec: float
    decomposition_runtime_sec: float = 0.0
    solver_runtime_sec: float = 0.0
    objective_score: float = 0.0
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        """Export lightweight JSON-serializable summary metrics (without full route lists)."""
        raw = asdict(self)
        raw.pop("routes", None)
        raw.pop("clusters", None)
        raw["num_dropped"] = len(self.dropped_nodes)
        raw.pop("dropped_nodes", None)
        raw["num_clusters"] = len(self.clusters)
        return raw
