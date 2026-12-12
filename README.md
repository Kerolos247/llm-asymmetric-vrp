# LLM-Driven Evolutionary Heuristic Design for Large-Scale Asymmetric Vehicle Routing Problems

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![OR-Tools](https://img.shields.io/badge/solver-OR--Tools-green.svg)](https://developers.google.com/optimization)
[![PyVRP](https://img.shields.io/badge/solver-PyVRP%20HGS-blue.svg)](https://pyvrp.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Complete, reproducible research codebase and IEEE two-column LaTeX manuscript accompanying the paper:
**"LLM-Driven Evolutionary Heuristic Design for Large-Scale Asymmetric Time-Window-Modulated Vehicle Routing Problems"**

## Scientific Overview

Existing LLM-driven Automatic Heuristic Design (LLM-AHD) frameworks (FunSearch, EoH, ReEvo) evaluate routing heuristics predominantly on symmetric Euclidean `(x, y)` benchmarks. Real metropolitan road networks---exemplified by Greater Cairo and Giza queried via a live Open Source Routing Machine (OSRM) backend---exhibit directional asymmetry (`9.47%` mean relative asymmetry on pure OSRM durations; `22.93%` when modulated by directional rush-hour and Nile bridge congestion profiles).

This framework runs **12 generations of offline, pure-live LLM OR-diagnostic reflective evolution** (Google Gemini `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite`, zero mock fallback in live mode) across 3 independent seeds on multi-scale live Cairo–OSRM validation (`n ∈ {100, 200, 400, 600}`) with hardened AST validation and all-scale OS-level subprocess timeout/determinism checks to synthesize standalone, zero-LLM-latency Python decomposition heuristics (`decompose_orders`). The exported multi-seed winning artifact ([`evolved_artifacts/best_cairo_heuristic.py`](evolved_artifacts/best_cairo_heuristic.py), **ADSM**) partitions large asymmetric CVRPTW instances for parallel execution on Google OR-Tools or PyVRP (Hybrid Genetic Search, HGS) under equal-compute budgets (`TIME_SCALE = 1000` with conservative `ceil`/`floor` rounding guaranteeing `100.0%` exact float64 feasibility across all 625 benchmark evaluations, including a controlled ReEvo-style `no_diagnostics=True` baseline).

## Repository Structure

```text
├── config/
│   └── settings.yaml                 # Hyperparameters (G=12, P=8), LLM config, OSRM URL, budgets
├── data/
│   ├── benchmarks/                   # 25 canonical SINTEF Solomon (n=100) & Gehring-Homberger (n=200..1000) files
│   ├── cairo_osrm/                   # 25 live OSRM Greater Cairo & Giza asymmetric instances (n=100..1000)
│   └── processed/                    # Disjoint val sets, evolution histories, benchmark_results.json, ablation_results.json
├── src/
│   ├── data_pipeline/
│   │   ├── instance_schema.py        # Unified VRPInstance & VRPSolution dataclasses + POI cost modifier
│   │   ├── standard_loader.py        # Canonical SINTEF Solomon/GH parser & loader
│   │   └── cairo_osrm_generator.py   # Cairo-Giza sampler + chunked OSRM Table API + rush-hour profiles
│   ├── solver/
│   │   ├── ortools_subsolver.py      # Parallel & monolithic Google OR-Tools CVRPTW (TIME_SCALE=1000)
│   │   ├── pyvrp_subsolver.py        # Parallel & monolithic PyVRP (HGS) CVRPTW (TIME_SCALE=1000)
│   │   ├── baseline_heuristics.py    # Random, K-Means Spatial, Symmetric PAM, Temporal-Greedy, 5 Gen-0 seeds
│   │   └── evaluator.py              # Exact float64 verifier, optimal depot departure wait, global fixed cost
│   ├── evolution/
│   │   ├── sandbox.py                # Hardened AST validator, all-scale subprocess timeout & determinism checks
│   │   ├── prompts.py                # Symmetrized Cairo & Euclidean reflection/mutation/crossover prompts
│   │   ├── llm_client.py             # Live OpenAI-compatible Gemini client (strictly zero mock fallback)
│   │   └── evolutionary_engine.py    # Elitism, population loop, API-error handling, isolated history export
│   └── experiments/
│       ├── run_evolution.py          # 12-gen live evolution (multi-seed + ReEvo --no-diagnostics mode)
│       ├── run_benchmarks.py         # 625-eval equal-compute benchmarks (EqWall, EqCPU, ReEvo controls)
│       ├── run_ablations.py          # Pure OSRM, 1.5x POI surge, component knockouts, W={1,4,8,16} scaling
│       ├── statistical_tests.py      # Friedman + Nemenyi, Holm-adjusted normalized Wilcoxon, LaTeX tables
│       └── plot_figures.py           # 300-DPI IEEE plots (3-seed Mean±SD convergence, gap/thread scaling, transfer, map)
├── evolved_artifacts/
│   ├── best_cairo_heuristic.py       # Exported multi-seed Cairo winner (ADSM, gem_lite_g7_mut_6_46)
│   ├── best_reevo_baseline.py        # Exported ReEvo-style scalar-only baseline (gem_lite_g10_mut_2_60)
│   └── best_euclidean_heuristic.py   # Exported live Euclidean transfer control (gem_lite_g10_mut_1_59)
├── paper/
│   ├── main.tex                      # Revised IEEE two-column LaTeX manuscript
│   ├── references.bib                # BibTeX bibliography
│   ├── tables/                       # Auto-generated LaTeX result tables (.tex)
│   └── figures/                      # Auto-generated 300-DPI publication figures (.pdf & .png)
├── tests/
│   ├── mock_heuristics.py            # Test-only offline mock templates (strictly isolated under tests/)
│   └── test_pipeline.py              # 24-test pytest verification suite (writes only to tmp_path)
├── .env.example
└── requirements.txt
```

## Quick Start (Windows 11 / PowerShell)

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Run the Verification Test Suite (Never Touches `data/processed/`)
```powershell
pytest tests/test_pipeline.py -v
```

### 3. Run Live 12-Generation Evolution, Fair Benchmarks, Ablations, Tables & Figures
Configure `.env` (see `.env.example`) with your `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL`:
```powershell
# 1. Pure live 12-generation evolution on Cairo-OSRM (multi-seed, n in {100, 200, 400, 600}) & ReEvo baseline
python -m src.experiments.run_evolution --domain cairo_osrm --generations 12 --population 8 --seed 42 --history-output data/processed/evolution_history_cairo_seed42.json
python -m src.experiments.run_evolution --domain cairo_osrm --generations 12 --population 8 --seed 42 --no-diagnostics --history-output data/processed/evolution_history_cairo_reevo_baseline.json --artifact-output evolved_artifacts/best_reevo_baseline.py

# 2. Run 625 fair-budget multi-scale benchmark evaluations (EqWall, EqCPU, ReEvo controls, n = 100..1000)
python -m src.experiments.run_benchmarks

# 3. Run domain stress tests (pure OSRM, 1.5x POI surge), component knockouts, and multi-thread scaling
python -m src.experiments.run_ablations

# 4. Compute Friedman/Nemenyi + Holm-Bonferroni Wilcoxon tests and export LaTeX tables
python -m src.experiments.statistical_tests

# 5. Generate 300-DPI IEEE publication figures
python -m src.experiments.plot_figures
```
