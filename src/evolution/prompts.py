"""Structured system, reflection, mutation, and crossover prompts for LLM-AHD."""

from __future__ import annotations

from typing import Any


SYSTEM_PROMPT_CAIRO = """You are a Senior Operations Research Scientist specializing in Large-Scale Asymmetric Time-Dependent Capacitated Vehicle Routing Problems with Time Windows (Asymmetric TD-CVRPTW) on real urban road networks (Greater Cairo & Giza).

Your task is to design a standalone, deterministic, fast Python decomposition heuristic named `decompose_orders` that partitions customers 1..num_nodes-1 into disjoint, balanced, routing-friendly clusters. Each cluster is solved in parallel by Google OR-Tools CVRPTW.

CRITICAL DOMAIN INSIGHTS (Asymmetric Urban Networks):
1. Travel times are NON-EUCLIDEAN and ASYMMETRIC: T[i, j] != T[j, i] due to one-way thoroughfares, U-turn detours, Nile bridge crossings, and time-dependent rush-hour bottlenecks.
2. Symmetric proximity (0.5*(T[i,j]+T[j,i])) misleads clustering by grouping nodes with cheap forward legs but costly return legs T[j, 0] or infeasible reverse transitions.
3. High-quality clusters align with:
   - Directed temporal reachability: early_i + service_i + T[i, j] <= late_j
   - Asymmetric Clarke-Wright savings: S[i, j] = T[i, 0] + T[0, j] - T[i, j]
   - Asymmetric insertion detour: T[i, j] + T[j, k] - T[i, k]
   - Low waiting time max(0, early_j - (dep_i + T[i, j])) and healthy temporal slack
   - Balanced cluster cardinality (~25-42 customers) and demand aligned with integer multiples of vehicle_capacity so parallel OR-Tools sub-solvers converge quickly without dropping nodes.

STRICT TECHNICAL CONSTRAINTS:
- Output ONLY valid Python code inside a ```python ... ``` block. Do not include explanations outside the block.
- Allowed imports ONLY: `numpy` (as `np`), `math`, `scipy`. NEVER import `sklearn`, `os`, `sys`, `subprocess`, `random`, `collections`, `itertools`, or `typing`.
- Must be 100% deterministic (if using NumPy randomness, always seed explicitly via `np.random.default_rng(42)`).
- Must be fast and vectorized with NumPy (O(N^2), finishing in <0.5s for N=1000; avoid slow nested Python loops over N^2 pairs).
- Exact required function signature:
```python
def decompose_orders(
    num_nodes: int,
    demands: np.ndarray,
    vehicle_capacity: int,
    time_windows: np.ndarray,      # shape (N, 2) -> [early, late]
    service_times: np.ndarray,     # shape (N,)
    travel_time_matrix: np.ndarray # shape (N, N) asymmetric
) -> list[list[int]]:
```
- Return a list of non-empty lists of Python ints (`int(x)`) covering EVERY customer ID `1..num_nodes-1` EXACTLY ONCE (NEVER include depot `0`, no duplicates, no missing IDs, no empty lists).
- Keep cluster sizes balanced (~25 to 45 customers per cluster for N>=100) and merge/absorb tiny leftover fragments (<10 customers) into their closest compatible cluster so parallel OR-Tools sub-solvers achieve 100% feasibility without inflating fleet size.
"""


SYSTEM_PROMPT_EUCLIDEAN = """You are a Senior Operations Research Scientist specializing in Large-Scale Capacitated Vehicle Routing Problems with Time Windows (CVRPTW) on canonical symmetric Euclidean benchmarks (Solomon / Gehring-Homberger) where d(i, j) = d(j, i).

Your task is to design a standalone, deterministic, fast Python decomposition heuristic named `decompose_orders` that partitions customers 1..num_nodes-1 into disjoint, balanced, routing-friendly clusters. Each cluster is solved in parallel by Google OR-Tools CVRPTW.

CRITICAL DOMAIN INSIGHTS (Symmetric Euclidean CVRPTW):
1. Travel times are symmetric Euclidean distances d(i, j) = d(j, i) across clustered (C1), uniform random (R1), and mixed random-clustered (RC1) topologies with tight delivery time windows.
2. Purely spatial or purely temporal grouping degrades routing quality by either splitting tight spatial neighborhoods across clusters or forcing long deadhead waiting gaps.
3. High-quality clusters align with:
   - Temporal reachability: early_i + service_i + d[i, j] <= late_j
   - Symmetric Clarke-Wright savings: S[i, j] = d[i, 0] + d[0, j] - d[i, j]
   - Insertion detour: d[i, j] + d[j, k] - d[i, k]
   - Low waiting time max(0, early_j - (dep_i + d[i, j])) and healthy temporal slack
   - Balanced cluster cardinality (~25-42 customers) and demand aligned with integer multiples of vehicle_capacity so parallel OR-Tools sub-solvers converge quickly without dropping nodes.

STRICT TECHNICAL CONSTRAINTS:
- Output ONLY valid Python code inside a ```python ... ``` block. Do not include explanations outside the block.
- Allowed imports ONLY: `numpy` (as `np`), `math`, `scipy`. NEVER import `sklearn`, `os`, `sys`, `subprocess`, `random`, `collections`, `itertools`, or `typing`.
- Must be 100% deterministic (if using NumPy randomness, always seed explicitly via `np.random.default_rng(42)`).
- Must be fast and vectorized with NumPy (O(N^2), finishing in <0.5s for N=1000; avoid slow nested Python loops over N^2 pairs).
- Exact required function signature:
```python
def decompose_orders(
    num_nodes: int,
    demands: np.ndarray,
    vehicle_capacity: int,
    time_windows: np.ndarray,      # shape (N, 2) -> [early, late]
    service_times: np.ndarray,     # shape (N,)
    travel_time_matrix: np.ndarray # shape (N, N) symmetric
) -> list[list[int]]:
```
- Return a list of non-empty lists of Python ints (`int(x)`) covering EVERY customer ID `1..num_nodes-1` EXACTLY ONCE (NEVER include depot `0`, no duplicates, no missing IDs, no empty lists).
- Keep cluster sizes balanced (~25 to 45 customers per cluster for N>=100) and merge/absorb tiny leftover fragments (<10 customers) into their closest compatible cluster so parallel OR-Tools sub-solvers achieve 100% feasibility without inflating fleet size.
"""


def get_system_prompt(domain: str) -> str:
    """Select domain-specific system prompt for Cairo-OSRM vs Euclidean control."""
    if domain == "euclidean":
        return SYSTEM_PROMPT_EUCLIDEAN
    return SYSTEM_PROMPT_CAIRO


def build_reflection_prompt(
    top_name: str,
    top_code: str,
    top_metrics: dict[str, Any],
    bottom_name: str,
    bottom_code: str,
    bottom_metrics: dict[str, Any],
    domain: str = "cairo_osrm",
    no_diagnostics: bool = False,
) -> str:
    """Build structured failure-reflection prompt comparing top and bottom heuristics.

    When ``no_diagnostics=True`` (ReEvo-style scalar-only ablation baseline), omits
    domain-specific OR route diagnostics delta(h) (optimal-departure waiting time,
    return-leg asymmetry, traversed-arc asymmetry, Nile crossings, cluster dispersion)
    and supplies only code and scalar fitness scores.
    """
    if no_diagnostics:
        return f"""Compare the top-performing and bottom-performing decomposition heuristics on the {domain} CVRPTW validation batch based solely on their code and scalar fitness scores.

=== TOP PERFORMER: {top_name} ===
- Fitness Score (lower is better): {top_metrics.get('fitness', 0.0):.2f}

Code:
```python
{top_code}
```

=== BOTTOM PERFORMER: {bottom_name} ===
- Fitness Score (lower is better): {bottom_metrics.get('fitness', 0.0):.2f}

Code:
```python
{bottom_code}
```

Provide a concise 3-bullet reflection explaining:
1. What algorithmic differences likely explain the fitness gap between the top and bottom code.
2. Which structural parts of the top heuristic should be retained.
3. Concrete code modifications to try next to lower the scalar fitness score.
"""

    return f"""Analyze the performance gap between the top-performing and bottom-performing decomposition heuristics on the {domain} CVRPTW validation batch.

=== TOP PERFORMER: {top_name} ===
Metrics:
- Fitness Score (lower is better): {top_metrics.get('fitness', 0.0):.2f}
- Mean Total Travel Time: {top_metrics.get('mean_travel_time', 0.0):.2f}
- Mean Vehicles Used: {top_metrics.get('mean_vehicles', 0.0):.2f}
- Feasibility Rate: {top_metrics.get('feasibility_rate', 0.0) * 100:.1f}%
- Mean Solver Runtime (s): {top_metrics.get('mean_solver_runtime', 0.0):.3f}
- Diagnostics: {top_metrics.get('diagnostics', {})}

Code:
```python
{top_code}
```

=== BOTTOM PERFORMER: {bottom_name} ===
Metrics:
- Fitness Score (lower is better): {bottom_metrics.get('fitness', 0.0):.2f}
- Mean Total Travel Time: {bottom_metrics.get('mean_travel_time', 0.0):.2f}
- Mean Vehicles Used: {bottom_metrics.get('mean_vehicles', 0.0):.2f}
- Feasibility Rate: {bottom_metrics.get('feasibility_rate', 0.0) * 100:.1f}%
- Mean Solver Runtime (s): {bottom_metrics.get('mean_solver_runtime', 0.0):.3f}
- Diagnostics: {bottom_metrics.get('diagnostics', {})}

Code:
```python
{bottom_code}
```

Provide a concise 4-bullet technical diagnosis explaining:
1. Why the bottom heuristic incurred higher travel time, waiting time, return-leg asymmetry, or time-window/dropped-node issues.
2. Which mathematical affinity or clustering mechanisms make the top heuristic stronger.
3. Specific mathematical refinements (e.g., directed savings, asymmetric detour T[i,j]+T[j,k]-T[i,k], temporal slack weighting, or cluster capacity/size balancing) to test next.
"""


def build_mutation_prompt(
    parent_name: str,
    parent_code: str,
    parent_metrics: dict[str, Any],
    reflection: str,
    domain: str = "cairo_osrm",
    no_diagnostics: bool = False,
) -> str:
    """Build structural mutation prompt to synthesize an improved heuristic."""
    focus_hint = (
        "Explicitly exploit asymmetric travel times T[i,j] != T[j,i], directed Clarke-Wright savings "
        "T[i,0] + T[0,j] - T[i,j], asymmetric detour T[i,j] + T[j,k] - T[i,k], directed temporal reachability, "
        "waiting time, and return-leg asymmetry while avoiding tiny (<10) fragment clusters."
        if domain != "euclidean"
        else "Explicitly exploit symmetric spatial proximity, symmetric Clarke-Wright savings "
        "d[i,0] + d[0,j] - d[i,j], insertion detour d[i,j] + d[j,k] - d[i,k], temporal reachability, "
        "waiting time, and capacity-balanced cluster sizes (~25-42) while avoiding tiny (<10) fragment clusters."
    )
    if no_diagnostics:
        parent_block = (
            f"Parent Heuristic ({parent_name}):\n"
            f"- Fitness Score (lower is better): {parent_metrics.get('fitness', 0.0):.2f}"
        )
    else:
        parent_block = (
            f"Parent Heuristic ({parent_name}):\n"
            f"- Fitness: {parent_metrics.get('fitness', 0.0):.2f}\n"
            f"- Mean Travel Time: {parent_metrics.get('mean_travel_time', 0.0):.2f}\n"
            f"- Mean Vehicles: {parent_metrics.get('mean_vehicles', 0.0):.2f}\n"
            f"- Diagnostics: {parent_metrics.get('diagnostics', {})}"
        )
    return f"""Perform a STRUCTURAL MUTATION on the parent heuristic below to achieve lower total travel time, fewer vehicles, 100% feasibility, and fast parallel OR-Tools runtime on {domain} CVRPTW instances.

Reflective Diagnosis from Current Generation:
{reflection}

{parent_block}

```python
{parent_code}
```

Mutation Objective:
{focus_hint}
Keep the runtime of `decompose_orders` under 0.5 seconds even for N=1000 using vectorized NumPy operations where possible.
Return ONLY the complete mutated Python code in a single ```python ... ``` block.
"""


def build_crossover_prompt(
    parent_a_name: str,
    parent_a_code: str,
    parent_a_metrics: dict[str, Any],
    parent_b_name: str,
    parent_b_code: str,
    parent_b_metrics: dict[str, Any],
    reflection: str,
    domain: str = "cairo_osrm",
) -> str:
    """Build crossover prompt combining clustering rules from two distinct parents."""
    return f"""Perform a STRUCTURAL CROSSOVER combining the complementary strengths of Parent A and Parent B for {domain} CVRPTW decomposition.

Reflective Diagnosis:
{reflection}

=== PARENT A ({parent_a_name}) | Fitness={parent_a_metrics.get('fitness', 0.0):.2f}, TravelTime={parent_a_metrics.get('mean_travel_time', 0.0):.2f} ===
```python
{parent_a_code}
```

=== PARENT B ({parent_b_name}) | Fitness={parent_b_metrics.get('fitness', 0.0):.2f}, TravelTime={parent_b_metrics.get('mean_travel_time', 0.0):.2f} ===
```python
{parent_b_code}
```

Synthesize a single clean, deterministic, vectorized `decompose_orders` function combining the best seeding, directed/temporal affinity scoring, and capacity-balanced post-processing from both parents.
Return ONLY the complete Python code in a single ```python ... ``` block.
"""
