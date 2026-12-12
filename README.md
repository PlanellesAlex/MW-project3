# RCPSP solver comparison

Scheduling construction projects (the Resource-Constrained Project Scheduling
Problem, RCPSP) modelled and solved with three approaches:

- time-indexed **MIP** (HiGHS through OR-Tools, plus the original docplex/CPLEX model),
- **CP Optimizer** (IBM, via `docplex.cp`),
- **OR-Tools CP-SAT**.

The full assignment and the report are in `docs/` and `report/`.

## Setup

Python 3.12 is required (the solver wheels do not support newer interpreters).

```bash
python3.12 -m venv .venv
.venv/bin/pip install docplex cplex ortools pandas matplotlib pytest
```

The CP Optimizer executable ships with the `cplex` wheel next to the Python
interpreter; the code adds it to `PATH` automatically.

## Running

```bash
# one instance, one solver, quick check
.venv/bin/python main.py --sets j30 --instances 1 --time-limits 10 --solvers cpsat

# full experiment matrix (3 solvers x 4 sizes x 10 instances x 2 time limits)
.venv/bin/python main.py --sets j30,j60,j90,j120 --time-limits 10,120

# analysis: summary tables and figures in output/analysis/
.venv/bin/python analysis/analyze.py

# tests
.venv/bin/python -m pytest
```

`main.py --help` lists all options (`--workers`, `--output`, `--resume`, seeds, …).
Results are written to `output/results.csv` and resumed automatically if the run
is interrupted.

## Report

```bash
cd report && tectonic report.tex     # -> report.pdf
```

`report/presentation.tex` (beamer source) and `report/presentation.html`
(slides) summarise the same material.
