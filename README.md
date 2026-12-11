# LLM-Driven Evolutionary Heuristic Design for Large-Scale Asymmetric Time-Dependent Vehicle Routing Problems

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![OR-Tools](https://img.shields.io/badge/solver-OR--Tools-green.svg)](https://developers.google.com/optimization)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Complete, reproducible research codebase and IEEE two-column LaTeX manuscript accompanying the paper:
**"LLM-Driven Evolutionary Heuristic Design for Large-Scale Asymmetric Time-Dependent Vehicle Routing Problems"**

## Scientific Motivation

Recent LLM-based Automatic Heuristic Design (LLM-AHD) frameworks such as FunSearch and ReEvo synthesize heuristics primarily on symmetric Euclidean `(x, y)` VRP benchmarks where `d(i, j) = d(j, i)`. Real urban delivery networks—exemplified by Greater Cairo and Giza—exhibit pronounced **asymmetry** (`T[i, j] != T[j, i]`) caused by one-way thoroughfares, Nile bridge crossings, U-turn detours, and **time-dependent rush-hour bottlenecks**. At scale (`N = 400` to `1,000` orders) with tight time windows (CVRPTW), monolithic solvers such as Google OR-Tools suffer sharp degradation in wall-clock runtime and solution quality.

This framework conducts **offline LLM-driven evolution** with structured failure-reflection and AST-sandboxed execution to automatically discover deterministic Python decomposition heuristics (`decompose_orders`) that partition large asymmetric instances into balanced, temporally coherent sub-problems solved in parallel via OR-Tools. The winning heuristic is exported to [`evolved_artifacts/best_cairo_heuristic.py`](evolved_artifacts/best_cairo_heuristic.py) for **zero-LLM-latency** production deployment.

## Repository Structure

```text
├── config/
│   └── settings.yaml                 # Hyperparameters, LLM config, OSRM URL, solver limits
├── data/
│   ├── benchmarks/                   # Solomon & Gehring-Homberger CVRPTW instances
│   ├── cairo_osrm/                   # Greater Cairo & Giza asymmetric road instances
│   └── processed/                    # Cached matrices & experiment results (.npy / .json)
├── src/
│   ├── data_pipeline/
│   │   ├── instance_schema.py        # Unified VRPInstance & Solution dataclasses
│   │   ├── standard_loader.py        # Solomon & Gehring-Homberger loader/generator (100..1000)
│   │   └── cairo_osrm_generator.py   # Cairo-Giza sampler + OSRM Table API + rush-hour profiles
│   ├── solver/
│   │   ├── ortools_subsolver.py      # Parallel Google OR-Tools CVRPTW sub-solver & monolithic baseline
│   │   ├── baseline_heuristics.py    # Random, Spatial K-Means, Temporal-Greedy, Seed heuristics
│   │   └── evaluator.py              # Feasibility, travel time, TW penalty, vehicles, runtime
│   ├── evolution/
│   │   ├── sandbox.py                # AST security validator, timeout enforcement, partition checks
│   │   ├── prompts.py                # Structured reflection, mutation, and crossover prompts
│   │   ├── llm_client.py             # Gemini / Groq / OpenAI-compatible client + mock evolution mode
│   │   └── evolutionary_engine.py    # Elitism, population loop, failure diagnostics, artifact export
│   └── experiments/
│       ├── run_evolution.py          # Train heuristics on Cairo-OSRM vs. Euclidean benchmarks
│       ├── run_benchmarks.py         # Scale evaluation (100..1000) + cross-domain transfer ablation
│       ├── statistical_tests.py      # Paired Wilcoxon tests, win/tie/loss, LaTeX table export
│       └── plot_figures.py           # 300-DPI IEEE plots (convergence, scaling, transfer, map)
├── evolved_artifacts/
│   └── best_cairo_heuristic.py       # Exported standalone zero-LLM-latency heuristic
├── paper/
│   ├── main.tex                      # Complete IEEE two-column LaTeX manuscript
│   ├── references.bib                # BibTeX bibliography
│   ├── tables/                       # Auto-generated LaTeX result tables (.tex)
│   └── figures/                      # Auto-generated 300-DPI publication figures
├── tests/
│   └── test_pipeline.py              # Comprehensive pytest suite
├── .env.example
└── requirements.txt
```

## Quick Start (Windows 11 / PowerShell)

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Configure Environment (Optional for Live LLM / OSRM)
Copy `.env.example` to `.env` and set your `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, and `OSRM_BASE_URL`. If no API key or local OSRM server is active, the pipeline runs seamlessly in deterministic `--mock-evolution` and calibrated synthetic Cairo asymmetric road-network fallback modes.

### 3. Run the Verification Test Suite
```powershell
pytest tests/test_pipeline.py -v
```

### 4. Run End-to-End Evolution, Benchmarks, Statistical Tests, and Figures
```powershell
# 1. Evolve asymmetric Cairo heuristic (plus Euclidean control for transfer ablation)
python -m src.experiments.run_evolution --mock-evolution --generations 3

# 2. Run full multi-scale benchmarks (N = 100..1000) and cross-domain transfer ablation
python -m src.experiments.run_benchmarks

# 3. Compute paired Wilcoxon signed-rank tests and export LaTeX tables
python -m src.experiments.statistical_tests

# 4. Generate 300-DPI IEEE publication figures
python -m src.experiments.plot_figures
```

### 5. Run Live LLM Evolution
Once `.env` is populated with a valid Gemini, Groq, or OpenAI-compatible key:
```powershell
python -m src.experiments.run_evolution --generations 15 --population 8
```

## Plug-and-Play Production Interface
Every evolved heuristic conforms to the exact signature in [`evolved_artifacts/best_cairo_heuristic.py`](evolved_artifacts/best_cairo_heuristic.py):
```python
def decompose_orders(
    num_nodes: int,
    demands: np.ndarray,
    vehicle_capacity: int,
    time_windows: np.ndarray,       # shape (N, 2) -> [early, late]
    service_times: np.ndarray,      # shape (N,)
    travel_time_matrix: np.ndarray, # shape (N, N) asymmetric
) -> list[list[int]]:
```
External traffic forecasts or POI congestion multipliers can be applied directly to `travel_time_matrix` before calling `decompose_orders`, requiring zero modifications to the heuristic or solver logic.
