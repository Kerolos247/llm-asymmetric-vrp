"""Comprehensive pytest suite verifying data pipeline, AST sandbox, solver, and evolution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data_pipeline.cairo_osrm_generator import (
    compute_time_dependent_multiplier,
    generate_cairo_osrm_instance,
)
from src.data_pipeline.instance_schema import load_settings
from src.data_pipeline.standard_loader import (
    generate_gehring_homberger_instance,
    parse_solomon_file,
    write_solomon_file,
)
from src.evolution.evolutionary_engine import EvolutionaryEngine
from src.evolution.llm_client import LLM_API_ERROR_PREFIX, LLMClient
from src.evolution.sandbox import (
    ASTSecurityError,
    execute_heuristic_in_sandbox,
    validate_heuristic_ast,
)
from src.solver.baseline_heuristics import (
    get_generation_zero_seeds,
    kmeans_spatial_decompose,
    random_partition,
    temporal_greedy_decompose,
)
from src.solver.evaluator import (
    compute_global_vehicle_fixed_cost,
    evaluate_solution,
    validate_partition,
)
from src.solver.ortools_subsolver import solve_decomposed, solve_monolithic
from src.solver.pyvrp_subsolver import solve_decomposed_pyvrp, solve_monolithic_pyvrp


def test_standard_solomon_roundtrip_and_symmetry(tmp_path: Path) -> None:
    """Verify Gehring-Homberger generation, .txt write/parse roundtrip, and symmetry."""
    inst = generate_gehring_homberger_instance(
        num_customers=50,
        family="RC1",
        instance_index=1,
        seed=42,
    )
    txt_file = tmp_path / "GH_RC1_50_01.txt"
    write_solomon_file(inst, txt_file)
    parsed = parse_solomon_file(txt_file)

    assert parsed.num_nodes == 51
    assert parsed.num_customers == 50
    assert parsed.demands[0] == 0
    assert not parsed.is_asymmetric
    assert np.allclose(parsed.travel_time_matrix, parsed.travel_time_matrix.T, atol=1e-6)
    assert np.allclose(parsed.coords, inst.coords, atol=1e-2)


def test_cairo_asymmetric_matrix_and_time_dependent_profiles() -> None:
    """Verify Greater Cairo generator builds non-Euclidean asymmetric TD matrices."""
    inst = generate_cairo_osrm_instance(
        num_customers=60,
        instance_index=1,
        seed=42,
        use_live_osrm=False,
    )
    assert inst.num_nodes == 61
    assert inst.is_asymmetric is True
    assert inst.metadata["matrix_source"] == "synthetic_cairo_fallback"

    stats = inst.compute_asymmetry_stats()
    assert stats["mean_rel_asymmetry"] > 0.08
    assert stats["fraction_gt_5pct"] > 0.45
    assert np.max(np.abs(inst.travel_time_matrix - inst.travel_time_matrix.T)) > 100.0

    # Verify rush-hour time-dependent multiplier responds to departure window
    td_profile = load_settings()["data"]["time_dependent_profiles"]
    offpeak_dep = np.full(inst.num_nodes, 20000.0)  # ~11:33 off-peak
    rush_dep = np.full(inst.num_nodes, 9000.0)  # 08:30 morning rush
    m_off = compute_time_dependent_multiplier(offpeak_dep, inst.coords, td_profile)
    m_rush = compute_time_dependent_multiplier(rush_dep, inst.coords, td_profile)
    assert float(np.mean(m_rush)) > float(np.mean(m_off)) * 1.35

    # Verify decoupled plug-and-play external traffic cost modifier
    poi_mult = np.ones_like(inst.travel_time_matrix)
    poi_mult[:, 1:10] = 1.35
    modified = inst.apply_cost_modifier(poi_mult, label="school_poi_surge")
    assert modified.metadata["cost_modifier"] == "school_poi_surge"
    assert float(np.mean(modified.travel_time_matrix[:, 1:10])) > float(
        np.mean(inst.travel_time_matrix[:, 1:10])
    )


@pytest.mark.parametrize(
    "malicious_code",
    [
        "import os\ndef decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix): return [[1]]",
        "import sys\ndef decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix): return [[1]]",
        "import subprocess\ndef decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix): return [[1]]",
        "import socket\ndef decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix): return [[1]]",
        "def decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix):\n    open('secret.txt', 'w')\n    return [[1]]",
        "def decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix):\n    eval('1+1')\n    return [[1]]",
        "def decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix):\n    exec('x=1')\n    return [[1]]",
        "def decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix):\n    return ().__class__.__base__.__subclasses__()",
        "def decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix):\n    _ = int.__base__\n    return [[1]]",
        "import numpy as np\ndef decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix):\n    _ = np.sys.version\n    return [[1]]",
        "import numpy as np\ndef decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix):\n    _ = np.fromfile('secret.bin')\n    return [[1]]",
        "import scipy.io\ndef decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix):\n    return [[1]]",
        "import numpy as np\ndef decompose_orders(a, b, c, d, e, f):\n    return [[1]]",
        "import numpy as np\ndef decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix, *args):\n    return [[1]]",
        "def wrong_name(x): return [[1]]",
    ],
)
def test_ast_sandbox_blocks_unsafe_code(malicious_code: str) -> None:
    """Verify AST validator strictly rejects blocked imports, builtins, and dunder escapes."""
    with pytest.raises(ASTSecurityError):
        validate_heuristic_ast(malicious_code)


def test_sandbox_timeout_and_partition_completeness() -> None:
    """Verify timeout termination, duplicate/missing rejection, and valid execution."""
    inst = generate_cairo_osrm_instance(num_customers=30, seed=7, use_live_osrm=False)

    # 1. Infinite loop must be cleanly terminated by OS-level timeout
    infinite_code = """
import numpy as np
def decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix):
    while True:
        pass
"""
    res_timeout = execute_heuristic_in_sandbox(
        code=infinite_code,
        num_nodes=inst.num_nodes,
        demands=inst.demands,
        vehicle_capacity=inst.vehicle_capacity,
        time_windows=inst.time_windows,
        service_times=inst.service_times,
        travel_time_matrix=inst.travel_time_matrix,
        timeout_sec=1.5,
        isolate_process=True,
    )
    assert not res_timeout.success
    assert "timed out" in res_timeout.error_message.lower()

    # 2. Missing customer & depot inclusion must fail partition validation
    bad_partition_code = """
import numpy as np
def decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix):
    return [[0, 1, 2], [2, 3]]
"""
    res_bad = execute_heuristic_in_sandbox(
        code=bad_partition_code,
        num_nodes=inst.num_nodes,
        demands=inst.demands,
        vehicle_capacity=inst.vehicle_capacity,
        time_windows=inst.time_windows,
        service_times=inst.service_times,
        travel_time_matrix=inst.travel_time_matrix,
        timeout_sec=4.0,
        isolate_process=False,
    )
    assert not res_bad.success
    assert "partition validation failed" in res_bad.error_message.lower()

    # 3. Allowed scipy/numpy/math imports succeed and remain deterministic
    valid_scipy_code = """
import math
import numpy as np
from scipy.spatial.distance import cdist

def decompose_orders(num_nodes, demands, vehicle_capacity, time_windows, service_times, travel_time_matrix):
    mid = (num_nodes - 1) // 2
    return [list(range(1, mid + 1)), list(range(mid + 1, num_nodes))]
"""
    res_ok = execute_heuristic_in_sandbox(
        code=valid_scipy_code,
        num_nodes=inst.num_nodes,
        demands=inst.demands,
        vehicle_capacity=inst.vehicle_capacity,
        time_windows=inst.time_windows,
        service_times=inst.service_times,
        travel_time_matrix=inst.travel_time_matrix,
        timeout_sec=5.0,
        check_determinism=True,
        isolate_process=True,
    )
    assert res_ok.success
    assert res_ok.is_deterministic
    assert res_ok.clusters is not None
    ok, _ = validate_partition(res_ok.clusters, inst.num_nodes)
    assert ok


def test_baselines_seeds_and_ortools_feasibility() -> None:
    """Verify all baselines, Gen-0 seeds, and OR-Tools solvers produce feasible solutions."""
    inst = generate_cairo_osrm_instance(num_customers=45, seed=11, use_live_osrm=False)

    for name, fn in [
        ("Random", random_partition),
        ("KMeans", kmeans_spatial_decompose),
        ("TemporalGreedy", temporal_greedy_decompose),
    ]:
        clusters = fn(
            inst.num_nodes,
            inst.demands,
            inst.vehicle_capacity,
            inst.time_windows,
            inst.service_times,
            inst.travel_time_matrix,
        )
        valid, msg = validate_partition(clusters, inst.num_nodes)
        assert valid, f"{name} produced invalid partition: {msg}"

        sol = solve_decomposed(
            instance=inst,
            clusters=clusters,
            method_name=name,
            time_limit_per_cluster=0.8,
            max_workers=2,
        )
        assert sol.is_feasible, f"{name} produced infeasible solution: {sol.diagnostics}"
        assert len(sol.dropped_nodes) == 0
        assert sol.tw_violation_count == 0
        assert sol.capacity_violation_count == 0
        assert sol.total_travel_time > 0.0

    # Verify monolithic OR-Tools feasibility
    mono_sol = solve_monolithic(instance=inst, time_limit_sec=1.5)
    assert mono_sol.is_feasible
    assert len(mono_sol.dropped_nodes) == 0

    # Verify all Generation-0 seeds pass AST + partition checks
    for seed_name, seed_code in get_generation_zero_seeds():
        sb = execute_heuristic_in_sandbox(
            code=seed_code,
            num_nodes=inst.num_nodes,
            demands=inst.demands,
            vehicle_capacity=inst.vehicle_capacity,
            time_windows=inst.time_windows,
            service_times=inst.service_times,
            travel_time_matrix=inst.travel_time_matrix,
            timeout_sec=5.0,
            check_determinism=True,
            isolate_process=False,
        )
        assert sb.success and sb.is_deterministic, f"Seed {seed_name} failed: {sb.error_message}"


def test_mini_evolution_smoke(tmp_path: Path) -> None:
    """Verify EvolutionaryEngine runs end-to-end in mock mode and writes ONLY to tmp_path."""
    prod_hist = Path("data/processed/evolution_history_cairo_osrm.json")
    before_bytes = prod_hist.read_bytes() if prod_hist.exists() else None
    before_mtime = prod_hist.stat().st_mtime_ns if prod_hist.exists() else None

    val_inst = generate_cairo_osrm_instance(num_customers=40, seed=99, use_live_osrm=False)
    smoke_hist = tmp_path / "evolution_history_smoke.json"
    engine = EvolutionaryEngine(
        validation_instances=[val_inst],
        domain="cairo_osrm",
        mock_evolution=True,
        population_size=4,
        generations=2,
        history_output_path=smoke_hist,
    )
    winner = engine.run()
    assert winner.is_valid
    assert winner.feasibility_rate == 1.0
    assert winner.mean_travel_time > 0.0
    assert smoke_hist.exists()

    # Confirm data/processed/ was NEVER touched by pytest
    if before_bytes is not None:
        assert prod_hist.read_bytes() == before_bytes
        assert prod_hist.stat().st_mtime_ns == before_mtime

    out_path = tmp_path / "exported_best.py"
    engine.export_best_heuristic(winner, out_path)
    assert out_path.exists()
    validate_heuristic_ast(out_path.read_text(encoding="utf-8"))


def test_live_llm_client_never_falls_back_to_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify live mode raises when key missing and returns explicit error marker on API failure."""
    monkeypatch.setattr("src.evolution.llm_client.load_dotenv", lambda **kwargs: None)
    monkeypatch.setenv("LLM_API_KEY", "")
    with pytest.raises(RuntimeError, match="Refusing to silently fall back"):
        LLMClient(settings=load_settings(), mock_mode=False, domain="cairo_osrm")

    monkeypatch.setenv("LLM_API_KEY", "dummy-live-key")
    client = LLMClient(settings=load_settings(), mock_mode=False, domain="cairo_osrm")
    assert client.mock_mode is False

    def _always_fail(*args: object, **kwargs: object) -> str:
        raise RuntimeError("Simulated HTTP 503 outage")

    monkeypatch.setattr(client, "_call_chat_completion", _always_fail)
    name, code = client.generate_heuristic("sys", "user", operator_tag="g7_mut_1")
    assert name.startswith(LLM_API_ERROR_PREFIX)
    assert code == ""
    assert client.api_error_count == 1


def test_evaluator_optimal_depot_departure_and_penalties() -> None:
    """Verify afternoon routes do not incur spurious pre-dispatch waiting time and penalties align."""
    inst = generate_cairo_osrm_instance(num_customers=10, seed=5, use_live_osrm=False)
    # Force customer 1 to have an evening window [43200, 46800] (18:00-19:00)
    inst.time_windows[1] = [43200.0, 46800.0]
    sol = evaluate_solution(
        instance=inst,
        routes=[[0, 1, 0]],
        clusters=[list(range(1, inst.num_nodes))],
        method_name="TestEvening",
        runtime_sec=0.1,
        solver_runtime_sec=0.1,
    )
    # Route starts optimally at 43200 - T[0,1], so waiting time at customer 1 must be 0.0s
    assert sol.diagnostics["avg_waiting_time_per_route"] == pytest.approx(0.0, abs=1e-6)
    assert "capacity_violation_count" in sol.diagnostics
    assert "duplicate_visits" in sol.diagnostics
    # Verify fitness formula matches dropped + duplicate + capacity + TW terms
    expected_obj = (
        sol.total_travel_time
        + 150.0 * sol.solver_runtime_sec
        + 1_000_000.0 * (len(sol.dropped_nodes) + sol.diagnostics["duplicate_visits"] + sol.capacity_violation_count)
        + 50_000.0 * sol.tw_violation_total
    )
    assert sol.objective_score == pytest.approx(expected_obj, abs=1e-2)


def test_global_vehicle_fixed_cost_and_settings_alignment() -> None:
    """Verify global fixed cost helper and settings.yaml protocol parameters."""
    inst = generate_cairo_osrm_instance(num_customers=40, seed=17, use_live_osrm=False)
    fixed = compute_global_vehicle_fixed_cost(inst, time_scale=1000, min_fixed_cost_unscaled=15.0)
    mean_depot_leg = float(np.mean(inst.travel_time_matrix[0, 1:] + inst.travel_time_matrix[1:, 0])) * 0.5
    assert fixed == int(max(15000, round(mean_depot_leg * 0.08 * 1000)))

    cfg = load_settings()
    assert cfg["evolution"]["generations"] == 12
    assert cfg["benchmarks"]["transfer_ablation_scales"] == [100, 200, 400, 600, 1000]


def test_pyvrp_hgs_monolithic_and_decomposed_feasibility() -> None:
    """Verify PyVRP (HGS) monolithic & decomposed solvers produce feasible asymmetric solutions."""
    inst = generate_cairo_osrm_instance(num_customers=45, seed=13, use_live_osrm=False)
    mono = solve_monolithic_pyvrp(instance=inst, time_limit_sec=1.0, seed=42)
    assert mono.is_feasible
    assert len(mono.dropped_nodes) == 0
    assert mono.tw_violation_count == 0
    assert mono.capacity_violation_count == 0

    clusters = temporal_greedy_decompose(
        inst.num_nodes,
        inst.demands,
        inst.vehicle_capacity,
        inst.time_windows,
        inst.service_times,
        inst.travel_time_matrix,
    )
    decomp = solve_decomposed_pyvrp(
        instance=inst,
        clusters=clusters,
        method_name="PyVRP_Decomp_Test",
        time_limit_per_cluster=0.6,
        max_workers=2,
        seed=42,
    )
    assert decomp.is_feasible
    assert len(decomp.dropped_nodes) == 0
    assert decomp.tw_violation_count == 0
    assert decomp.capacity_violation_count == 0
