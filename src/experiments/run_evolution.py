"""Main evolutionary training runner for Cairo-OSRM and Euclidean CVRPTW heuristics.

Usage:
    python -m src.experiments.run_evolution --mock-evolution --generations 3
    python -m src.experiments.run_evolution --generations 15 --population 8
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.data_pipeline.cairo_osrm_generator import load_or_generate_cairo_suite
from src.data_pipeline.instance_schema import ensure_project_directories, load_settings
from src.data_pipeline.standard_loader import load_or_generate_standard_suite
from src.evolution.evolutionary_engine import EvolutionaryEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evolve CVRPTW decomposition heuristics on Cairo-OSRM and Euclidean sets."
    )
    parser.add_argument(
        "--mock-evolution",
        action="store_true",
        help="Run deterministic programmatic evolution without requiring an LLM API key.",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=None,
        help="Override number of evolutionary generations (default from config/settings.yaml).",
    )
    parser.add_argument(
        "--population",
        type=int,
        default=None,
        help="Override population size P (default from config/settings.yaml).",
    )
    parser.add_argument(
        "--domain",
        choices=["both", "cairo_osrm", "euclidean"],
        default="both",
        help="Which domain(s) to evolve heuristics for (default: both for transfer ablation).",
    )
    parser.add_argument(
        "--no-live-osrm",
        action="store_true",
        help="Skip live OSRM probe and use synthetic Greater Cairo fallback directly.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override evolutionary RNG seed (e.g., 42, 102, 202 for multi-seed variance).",
    )
    parser.add_argument(
        "--no-diagnostics",
        action="store_true",
        help="ReEvo-style scalar-only reflection baseline omitting domain OR diagnostics delta(h).",
    )
    parser.add_argument(
        "--history-output",
        type=str,
        default=None,
        help="Explicit JSON path to save evolutionary history.",
    )
    parser.add_argument(
        "--artifact-output",
        type=str,
        default=None,
        help="Explicit Python path to export the winning heuristic artifact.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_settings()
    dirs = ensure_project_directories(settings)
    evo_cfg = settings.get("evolution", {})
    val_scales = evo_cfg.get("validation_scales", [100, 200])
    val_per_scale = int(evo_cfg.get("validation_instances_per_scale", 2))
    seed = int(settings.get("project", {}).get("random_seed", 42))

    # Separate validation seed (+700) from held-out benchmark test seed (42) to prevent data leakage
    val_seed = seed + 700
    use_live = False if args.no_live_osrm else None

    if args.domain in ("both", "cairo_osrm"):
        logger.info("=== Evolving Asymmetric Heuristic on Greater Cairo-OSRM Validation Set ===")
        cairo_val_dir = dirs["processed_dir"] / "val_cairo"
        cairo_val_dir.mkdir(parents=True, exist_ok=True)
        from src.data_pipeline.cairo_osrm_generator import generate_cairo_osrm_instance

        cairo_val_instances = []
        for n_cust in val_scales:
            for idx in range(1, val_per_scale + 1):
                inst_id = f"CAIRO_TD_{n_cust}_{idx:02d}"
                if (cairo_val_dir / f"{inst_id}.json").exists():
                    from src.data_pipeline.instance_schema import VRPInstance

                    cairo_val_instances.append(VRPInstance.load(cairo_val_dir, inst_id))
                else:
                    cairo_val_instances.append(
                        generate_cairo_osrm_instance(
                            num_customers=n_cust,
                            instance_index=idx,
                            seed=val_seed,
                            settings=settings,
                            use_live_osrm=use_live,
                            save_dir=cairo_val_dir,
                        )
                    )

        cairo_engine = EvolutionaryEngine(
            validation_instances=cairo_val_instances,
            domain="cairo_osrm",
            settings=settings,
            mock_evolution=args.mock_evolution,
            population_size=args.population,
            generations=args.generations,
            history_output_path=Path(args.history_output) if args.history_output else None,
            seed=args.seed,
            no_diagnostics=args.no_diagnostics,
        )
        cairo_winner = cairo_engine.run()
        out_cairo = (
            Path(args.artifact_output)
            if args.artifact_output
            else dirs["evolved_artifacts_dir"] / "best_cairo_heuristic.py"
        )
        cairo_engine.export_best_heuristic(cairo_winner, out_cairo)

    if args.domain in ("both", "euclidean"):
        logger.info("=== Evolving Control Heuristic on Symmetric Euclidean Validation Set ===")
        euc_val_dir = dirs["processed_dir"] / "val_euclidean"
        euc_val_instances = load_or_generate_standard_suite(
            scales=val_scales,
            instances_per_scale=val_per_scale,
            seed=val_seed,
            save_dir=euc_val_dir,
        )

        euc_engine = EvolutionaryEngine(
            validation_instances=euc_val_instances,
            domain="euclidean",
            settings=settings,
            mock_evolution=args.mock_evolution,
            population_size=args.population,
            generations=args.generations,
        )
        euc_winner = euc_engine.run()
        out_euc = dirs["evolved_artifacts_dir"] / "best_euclidean_heuristic.py"
        euc_engine.export_best_heuristic(euc_winner, out_euc)

    logger.info("Evolution pipeline finished successfully.")


if __name__ == "__main__":
    main()
