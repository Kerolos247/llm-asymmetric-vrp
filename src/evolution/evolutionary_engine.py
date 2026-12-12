"""Population-based LLM-driven evolutionary engine for Asymmetric TD-CVRPTW heuristics."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.data_pipeline.instance_schema import VRPInstance, ensure_project_directories, load_settings
from src.evolution.llm_client import LLM_API_ERROR_PREFIX, LLMClient
from src.evolution.prompts import (
    build_crossover_prompt,
    build_mutation_prompt,
    build_reflection_prompt,
    get_system_prompt,
)
from src.evolution.sandbox import execute_heuristic_in_sandbox
from src.solver.baseline_heuristics import get_generation_zero_seeds
from src.solver.ortools_subsolver import solve_decomposed

logger = logging.getLogger(__name__)


@dataclass
class Individual:
    """Single candidate decomposition heuristic in the evolutionary population."""

    name: str
    code: str
    generation: int
    operator: str
    fitness: float = float("inf")
    mean_travel_time: float = float("inf")
    mean_vehicles: float = float("inf")
    mean_solver_runtime: float = float("inf")
    mean_decomp_runtime: float = float("inf")
    feasibility_rate: float = 0.0
    is_valid: bool = False
    error_message: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_metrics_dict(self) -> dict[str, Any]:
        """Export summary metrics for prompt reflection and convergence logging."""
        return {
            "name": self.name,
            "generation": self.generation,
            "operator": self.operator,
            "fitness": round(self.fitness, 3) if np.isfinite(self.fitness) else 1e12,
            "mean_travel_time": (
                round(self.mean_travel_time, 3) if np.isfinite(self.mean_travel_time) else 1e12
            ),
            "mean_vehicles": (
                round(self.mean_vehicles, 3) if np.isfinite(self.mean_vehicles) else 0.0
            ),
            "mean_solver_runtime": (
                round(self.mean_solver_runtime, 4) if np.isfinite(self.mean_solver_runtime) else 0.0
            ),
            "mean_decomp_runtime": (
                round(self.mean_decomp_runtime, 4) if np.isfinite(self.mean_decomp_runtime) else 0.0
            ),
            "feasibility_rate": round(self.feasibility_rate, 4),
            "is_valid": self.is_valid,
            "error_message": self.error_message,
            "diagnostics": self.diagnostics,
        }


class EvolutionaryEngine:
    """Offline LLM-driven evolutionary search over deterministic Python decomposition heuristics."""

    def __init__(
        self,
        validation_instances: list[VRPInstance],
        domain: str = "cairo_osrm",
        settings: dict[str, Any] | None = None,
        mock_evolution: bool = False,
        population_size: int | None = None,
        generations: int | None = None,
        history_output_path: Path | None = None,
        seed: int | None = None,
        no_diagnostics: bool = False,
    ) -> None:
        self.settings = settings if settings is not None else load_settings()
        self.dirs = ensure_project_directories(self.settings)
        self.validation_instances = validation_instances
        self.domain = domain
        self.no_diagnostics = bool(no_diagnostics)
        self.seed = int(
            seed if seed is not None else self.settings.get("project", {}).get("random_seed", 42)
        )
        self.history_output_path: Path = (
            Path(history_output_path)
            if history_output_path is not None
            else self.dirs["processed_dir"] / f"evolution_history_{self.domain}.json"
        )

        evo_cfg = self.settings.get("evolution", {})
        solver_cfg = self.settings.get("solver", {})

        self.population_size = int(population_size or evo_cfg.get("population_size", 8))
        self.generations = int(generations or evo_cfg.get("generations", 15))
        self.elite_count = min(
            int(evo_cfg.get("elite_count", 2)),
            max(1, self.population_size // 2),
        )
        self.mutation_rate = float(evo_cfg.get("mutation_rate", 0.65))
        self.sandbox_timeout_sec = float(evo_cfg.get("sandbox_timeout_sec", 8.0))
        self.subproblem_time_limit_sec = float(solver_cfg.get("subproblem_time_limit_sec", 0.8))
        self.max_workers = int(solver_cfg.get("max_workers", 4))

        self.llm_client = LLMClient(
            settings=self.settings,
            mock_mode=mock_evolution,
            domain=domain,
        )
        self.system_prompt = get_system_prompt(domain)
        self.rng = np.random.default_rng(self.seed)

        self.history: list[dict[str, Any]] = []
        self.seen_code_hashes: set[int] = set()

    def evaluate_individual(self, ind: Individual) -> Individual:
        """Execute candidate inside AST sandbox and evaluate across the validation batch."""
        if ind.is_valid and np.isfinite(ind.fitness):
            return ind

        if ind.name.startswith(LLM_API_ERROR_PREFIX) or not ind.code.strip():
            ind.is_valid = False
            ind.fitness = 1e12
            ind.error_message = (
                f"LLM API generation failed: {self.llm_client.last_error_message or 'empty response'}"
            )
            return ind

        fitnesses: list[float] = []
        travel_times: list[float] = []
        vehicles: list[float] = []
        solver_runtimes: list[float] = []
        decomp_runtimes: list[float] = []
        feasible_flags: list[float] = []
        diag_accum: dict[str, list[float]] = {
            "dropped_rate": [],
            "tw_violation_rate": [],
            "avg_return_leg_asymmetry": [],
            "avg_traversed_arc_asymmetry": [],
            "avg_waiting_time_per_route": [],
            "cluster_size_mean": [],
            "cluster_size_std": [],
            "nile_crossings_per_route": [],
        }

        for inst in self.validation_instances:
            # Enforce OS-level subprocess isolation and determinism verification across
            # every validation instance/scale (not only the smallest instance).
            sb_res = execute_heuristic_in_sandbox(
                code=ind.code,
                num_nodes=inst.num_nodes,
                demands=inst.demands,
                vehicle_capacity=inst.vehicle_capacity,
                time_windows=inst.time_windows,
                service_times=inst.service_times,
                travel_time_matrix=inst.travel_time_matrix,
                timeout_sec=self.sandbox_timeout_sec,
                check_determinism=True,
                isolate_process=True,
            )
            if not sb_res.success or sb_res.clusters is None or not sb_res.is_deterministic:
                ind.is_valid = False
                ind.fitness = 1e12
                ind.error_message = sb_res.error_message or "Non-deterministic or invalid output."
                return ind

            sub_limit = min(0.75, self.subproblem_time_limit_sec)
            sol = solve_decomposed(
                instance=inst,
                clusters=sb_res.clusters,
                method_name=ind.name,
                time_limit_per_cluster=sub_limit,
                max_workers=self.max_workers,
                decomposition_runtime_sec=sb_res.runtime_sec,
                settings=self.settings,
            )

            fitnesses.append(sol.objective_score)
            travel_times.append(sol.total_travel_time)
            vehicles.append(float(sol.num_vehicles))
            solver_runtimes.append(sol.solver_runtime_sec)
            decomp_runtimes.append(sb_res.runtime_sec)
            feasible_flags.append(1.0 if sol.is_feasible else 0.0)

            for key in diag_accum:
                if key in sol.diagnostics:
                    diag_accum[key].append(float(sol.diagnostics[key]))

        ind.is_valid = True
        ind.error_message = ""
        ind.fitness = float(np.mean(fitnesses))
        ind.mean_travel_time = float(np.mean(travel_times))
        ind.mean_vehicles = float(np.mean(vehicles))
        ind.mean_solver_runtime = float(np.mean(solver_runtimes))
        ind.mean_decomp_runtime = float(np.mean(decomp_runtimes))
        ind.feasibility_rate = float(np.mean(feasible_flags))
        ind.diagnostics = {
            k: round(float(np.mean(v)), 4) for k, v in diag_accum.items() if v
        }
        return ind

    def _initialize_population(self) -> list[Individual]:
        """Build Generation 0 from strong hand-crafted seeds + initial mutations."""
        population: list[Individual] = []
        seeds = get_generation_zero_seeds()
        for name, code in seeds:
            if len(population) >= self.population_size:
                break
            ind = Individual(name=name, code=code, generation=0, operator="seed")
            self.seen_code_hashes.add(hash(code))
            population.append(ind)

        # Fill remaining Gen-0 slots with initial structural variations
        seed_idx = 0
        while len(population) < self.population_size:
            parent = population[seed_idx % len(seeds)]
            seed_idx += 1
            prompt = build_mutation_prompt(
                parent_name=parent.name,
                parent_code=parent.code,
                parent_metrics={"fitness": 0.0, "mean_travel_time": 0.0, "mean_vehicles": 0.0, "diagnostics": {}},
                reflection="Initial diversity exploration for Generation 0.",
                domain=self.domain,
                no_diagnostics=self.no_diagnostics,
            )
            name, code = self.llm_client.generate_heuristic(
                system_prompt=self.system_prompt,
                user_prompt=prompt,
                operator_tag=f"g0_init_{len(population)}",
            )
            ind = Individual(name=name, code=code, generation=0, operator="init_mutation")
            self.seen_code_hashes.add(hash(code))
            population.append(ind)

        return population

    def run(self) -> Individual:
        """Execute the full evolutionary optimization loop and return the best Individual."""
        start_wall = time.perf_counter()
        logger.info(
            "Starting Evolutionary Engine | domain=%s | P=%d | G=%d | mock=%s | val_instances=%d",
            self.domain,
            self.population_size,
            self.generations,
            self.llm_client.mock_mode,
            len(self.validation_instances),
        )

        population = self._initialize_population()
        best_overall: Individual | None = None

        for gen in range(self.generations):
            gen_t0 = time.perf_counter()

            # Evaluate all individuals (with one automatic AST/sandbox repair retry in live LLM mode)
            for idx, ind in enumerate(population):
                self.evaluate_individual(ind)
                if (
                    not ind.is_valid
                    and not self.llm_client.mock_mode
                    and ind.operator != "seed"
                    and not ind.name.startswith(LLM_API_ERROR_PREFIX)
                    and ind.code.strip()
                ):
                    repair_prompt = (
                        f"Your previous candidate `{ind.name}` failed validation with error:\n"
                        f"{ind.error_message}\n\n"
                        f"Previous code:\n```python\n{ind.code}\n```\n\n"
                        "Fix the bug strictly adhering to the allowed imports (ONLY `numpy`, `math`, `scipy`), "
                        "exact 6-argument `decompose_orders` signature, deterministic execution, and exact disjoint "
                        "partition of customer IDs 1..num_nodes-1 (excluding depot 0). Return ONLY a ```python ... ``` block."
                    )
                    rep_name, rep_code = self.llm_client.generate_heuristic(
                        system_prompt=self.system_prompt,
                        user_prompt=repair_prompt,
                        operator_tag=f"g{gen}_fix_{idx + 1}",
                    )
                    repaired = Individual(
                        name=rep_name,
                        code=rep_code,
                        generation=gen,
                        operator=f"{ind.operator}_repaired",
                    )
                    self.evaluate_individual(repaired)
                    if repaired.is_valid:
                        population[idx] = repaired
                        ind = repaired

                logger.info(
                    "  [Gen %d | %d/%d] %-42s valid=%s fit=%10.2f time=%9.2f veh=%5.1f feas=%.0f%%%s",
                    gen,
                    idx + 1,
                    len(population),
                    ind.name[:42],
                    ind.is_valid,
                    ind.fitness if ind.is_valid else -1.0,
                    ind.mean_travel_time if ind.is_valid else -1.0,
                    ind.mean_vehicles if ind.is_valid else 0.0,
                    ind.feasibility_rate * 100.0,
                    f" err={ind.error_message[:80]}" if not ind.is_valid else "",
                )

            population.sort(key=lambda x: x.fitness)
            valid_pop = [ind for ind in population if ind.is_valid]
            if not valid_pop:
                raise RuntimeError(f"Generation {gen} produced zero valid heuristics.")

            gen_best = valid_pop[0]
            gen_worst = valid_pop[-1]
            if best_overall is None or gen_best.fitness < best_overall.fitness:
                best_overall = gen_best

            gen_elapsed = time.perf_counter() - gen_t0
            gen_record = {
                "generation": gen,
                "best_fitness": round(gen_best.fitness, 3),
                "mean_fitness": round(float(np.mean([x.fitness for x in valid_pop])), 3),
                "worst_fitness": round(gen_worst.fitness, 3),
                "best_travel_time": round(gen_best.mean_travel_time, 3),
                "mean_travel_time": round(float(np.mean([x.mean_travel_time for x in valid_pop])), 3),
                "best_vehicles": round(gen_best.mean_vehicles, 3),
                "best_solver_runtime": round(gen_best.mean_solver_runtime, 4),
                "best_name": gen_best.name,
                "valid_count": len(valid_pop),
                "population_size": len(population),
                "elapsed_sec": round(gen_elapsed, 3),
                "individuals": [ind.to_metrics_dict() for ind in population],
            }
            self.history.append(gen_record)

            logger.info(
                "Generation %d summary: best=%s (fitness=%.2f, travel=%.2f, veh=%.2f) | mean_fit=%.2f | %.1fs",
                gen,
                gen_best.name,
                gen_best.fitness,
                gen_best.mean_travel_time,
                gen_best.mean_vehicles,
                gen_record["mean_fitness"],
                gen_elapsed,
            )

            if gen == self.generations - 1:
                break

            # Reflective diagnosis comparing top vs bottom valid individuals
            refl_prompt = build_reflection_prompt(
                top_name=gen_best.name,
                top_code=gen_best.code,
                top_metrics=gen_best.to_metrics_dict(),
                bottom_name=gen_worst.name,
                bottom_code=gen_worst.code,
                bottom_metrics=gen_worst.to_metrics_dict(),
                domain=self.domain,
                no_diagnostics=self.no_diagnostics,
            )
            reflection = self.llm_client.generate_reflection(self.system_prompt, refl_prompt)

            # Elitism: preserve top elite_count individuals
            next_population: list[Individual] = list(valid_pop[: self.elite_count])

            # Produce offspring via Structural Mutation and Crossover
            offspring_idx = 0
            while len(next_population) < self.population_size:
                offspring_idx += 1
                do_crossover = (
                    len(valid_pop) >= 2 and float(self.rng.random()) > self.mutation_rate
                )
                if do_crossover:
                    p_a = valid_pop[0]
                    other_idx = int(self.rng.integers(1, min(len(valid_pop), 4)))
                    p_b = valid_pop[other_idx]
                    user_prompt = build_crossover_prompt(
                        parent_a_name=p_a.name,
                        parent_a_code=p_a.code,
                        parent_a_metrics=p_a.to_metrics_dict(),
                        parent_b_name=p_b.name,
                        parent_b_code=p_b.code,
                        parent_b_metrics=p_b.to_metrics_dict(),
                        reflection=reflection,
                        domain=self.domain,
                    )
                    op_name = "crossover"
                else:
                    parent_pool = valid_pop[: max(2, min(4, len(valid_pop)))]
                    parent = parent_pool[int(self.rng.integers(0, len(parent_pool)))]
                    user_prompt = build_mutation_prompt(
                        parent_name=parent.name,
                        parent_code=parent.code,
                        parent_metrics=parent.to_metrics_dict(),
                        reflection=reflection,
                        domain=self.domain,
                        no_diagnostics=self.no_diagnostics,
                    )
                    op_name = "mutation"

                cand_name, cand_code = self.llm_client.generate_heuristic(
                    system_prompt=self.system_prompt,
                    user_prompt=user_prompt,
                    operator_tag=f"g{gen + 1}_{op_name[:3]}_{offspring_idx}",
                )
                child = Individual(
                    name=cand_name,
                    code=cand_code,
                    generation=gen + 1,
                    operator=op_name,
                )
                next_population.append(child)

            population = next_population

        total_wall = time.perf_counter() - start_wall
        assert best_overall is not None
        logger.info(
            "Evolution complete in %.1fs | domain=%s | winner=%s | fitness=%.2f | travel=%.2f",
            total_wall,
            self.domain,
            best_overall.name,
            best_overall.fitness,
            best_overall.mean_travel_time,
        )

        # Save convergence history JSON to configured output path
        history_path = self.history_output_path
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "domain": self.domain,
                    "seed": self.seed,
                    "no_diagnostics": self.no_diagnostics,
                    "validation_scales": [inst.num_customers for inst in self.validation_instances],
                    "mock_evolution": self.llm_client.mock_mode,
                    "llm_primary_model": self.llm_client.model,
                    "llm_fallback_model": self.llm_client.fallback_model,
                    "llm_model_usage": self.llm_client.model_usage_counts,
                    "llm_api_error_count": self.llm_client.api_error_count,
                    "population_size": self.population_size,
                    "generations": self.generations,
                    "total_wall_sec": round(total_wall, 3),
                    "winner": best_overall.to_metrics_dict(),
                    "winner_code": best_overall.code,
                    "history": self.history,
                },
                handle,
                indent=2,
            )

        return best_overall

    def export_best_heuristic(self, winner: Individual, output_path: Path) -> Path:
        """Export winning heuristic as a standalone deterministic zero-LLM-latency module."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        header = (
            '"""Auto-exported standalone deterministic CVRPTW decomposition heuristic.\n'
            "\n"
            f"Domain:            {self.domain}\n"
            f"Candidate Name:    {winner.name}\n"
            f"Discovered Gen:    {winner.generation}\n"
            f"Operator:          {winner.operator}\n"
            f"Validation Fit:    {winner.fitness:.3f}\n"
            f"Mean Travel Time:  {winner.mean_travel_time:.3f}\n"
            f"Mean Vehicles:     {winner.mean_vehicles:.2f}\n"
            f"Feasibility Rate:  {winner.feasibility_rate * 100:.1f}%\n"
            f"Exported UTC:      {timestamp}\n"
            "\n"
            "Zero-LLM-latency production deployment artifact.\n"
            '"""\n\n'
        )
        content = header + winner.code.strip() + "\n"
        output_path.write_text(content, encoding="utf-8")
        logger.info("Exported standalone heuristic artifact to %s", output_path)
        return output_path
