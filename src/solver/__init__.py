"""OR-Tools CVRPTW solver, baseline decomposition heuristics, and solution evaluator."""

from src.solver.evaluator import evaluate_solution, validate_partition
from src.solver.ortools_subsolver import (
    solve_decomposed,
    solve_monolithic,
    solve_single_subproblem,
)
from src.solver.pyvrp_subsolver import (
    solve_decomposed_pyvrp,
    solve_monolithic_pyvrp,
    solve_single_subproblem_pyvrp,
)
from src.solver.baseline_heuristics import (
    random_partition,
    kmeans_spatial_decompose,
    temporal_greedy_decompose,
    get_generation_zero_seeds,
)

__all__ = [
    "evaluate_solution",
    "validate_partition",
    "solve_decomposed",
    "solve_monolithic",
    "solve_single_subproblem",
    "solve_decomposed_pyvrp",
    "solve_monolithic_pyvrp",
    "solve_single_subproblem_pyvrp",
    "random_partition",
    "kmeans_spatial_decompose",
    "temporal_greedy_decompose",
    "get_generation_zero_seeds",
]
