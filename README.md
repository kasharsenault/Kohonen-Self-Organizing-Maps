# Kohonen Self-Organizing Maps

A Python implementation of a conventional Kohonen Self-Organizing Map (SOM)
using NumPy. The project studies how a two-dimensional grid of learned prototypes
represents data, preserves neighbourhood relationships, and responds to different
training settings. Later stages apply the model to company financial features.

The baseline includes synthetic datasets, map initialization, Euclidean BMU
selection, a Gaussian neighbourhood, online weight updates, training schedules,
and reproducible validation experiments. Company-level financial analysis and
method comparisons remain future work.

## Getting started

Requires Python 3.10 or newer. Run commands from the repository root, the folder
containing `pyproject.toml`.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m ksom.demo
.\.venv\Scripts\python.exe -m pytest -q
```

### macOS / Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[test]"
.venv/bin/python -m ksom.demo
.venv/bin/python -m pytest -q
```

No environment activation is required. Installation downloads dependencies; the
synthetic demo and validation do not require network access. The commands below
use the Windows interpreter path; on macOS/Linux replace it with `.venv/bin/python`.

## Run experiments

```powershell
# Train a synthetic dataset and save a figure, history, and learned map.
.\.venv\Scripts\python.exe -m ksom.demo --dataset nonlinear_moons --seed 42

# Evaluate all four datasets across three initialization/training seeds.
.\.venv\Scripts\python.exe -m ksom.validation --seeds 7 42 6767

# Save a separate experiment without replacing the included results.
.\.venv\Scripts\python.exe -m ksom.demo --epochs 60 --output output/experiment-01
```

Available datasets are `separated_clusters`, `overlapping_clusters`,
`nonlinear_moons`, and `noisy_clusters`. Defaults use 600 observations, an 8 x 8
map, 40 epochs, and seed 6767. Validation fixes the data while varying the
model/training seed. Reusing an output directory replaces matching files.

## Check the project

After setup, run these commands from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ksom.demo --output output/check/demo
.\.venv\Scripts\python.exe -m ksom.validation --output output/check/validation
```

All tests should pass. The demo should print initial/final quantization error and
final topographic error, then create `demo.png`, `history.csv`, and `map.npz` in
`output/check/demo/`. Open the figure to inspect the learned grid and error curves.

Validation should finish all four datasets and write `report.md`, `runs.csv`,
`stability.csv`, and per-run files in `output/check/validation/`. With defaults,
`runs.csv` contains 12 runs: four datasets times three seeds. Read the report
alongside the figures; a successful run does not guarantee perfect topology.

These separate output folders preserve the included results. Check the
[project plan](docs/project-plan.md) for implemented versus unfinished tasks and
the layout below for each type of file. Reserved folders containing `.gitkeep`
are intentionally empty; they are not missing implementations by accident.

## Repository layout

```text
src/ksom/                     SOM implementation and command entry points
tests/                        Component, repeatability, and integration checks
docs/                         Theory, development guide, and project plan
data/raw/                     Reserved for downloaded financial source data
data/processed/               Reserved for cleaned financial features
experiments/comparisons/      Reserved for SOM, K-means, and PCA experiments
experiments/performance/      Reserved for speed and memory benchmarks
reports/                      Reserved for final analysis and report sources
presentations/                Reserved for the final presentation
extensions/interactive_map/   Reserved for the optional interactive map
extensions/market_regimes/    Reserved for the optional market-regime study
output/                       Saved demo and validation results
pyproject.toml                Package metadata and dependencies
requirements-reproduce.txt    Main package versions used for included results
```

Reserved directories contain `.gitkeep` files so Git includes them. They do not
contain implemented features. Reusable Python functionality belongs in
`src/ksom/`; experiment drivers, datasets, and report material have their own
locations above. Local environments, caches, archived ZIPs, and generated financial
data are excluded from version control.

## Project tasks and ownership

The [project plan](docs/project-plan.md) tracks **T01–T14 and S01–S03**, including
owners, implementation locations, status, and remaining deliverables.
Tasks without an assigned owner are marked **Unassigned**.

Each project folder also has a README explaining its tasks and current contents.
For the learning steps, see the [package task map](src/ksom/README.md); for
theory and experiment write-ups, see the [documentation index](docs/README.md).

The baseline learning components T01–T07 and demo T10 are implemented. T11 has a
four-dataset validation baseline. T08 and T09 have supporting work, with dedicated
map visualizations and broader tests still to complete. T12, T14, and the optional
extensions remain planned. T13 is partial, with a daily-return loader only.

## Results and documentation

- [Theory notes](docs/theory.md): concepts, equations, assumptions, and pseudocode.
- [Development guide](docs/developer-guide.md): Python API, array shapes, and integration details.
- [Saved-results guide](output/README.md): figures, histories, and NumPy archives.
- [Validation report](output/validation/report.md): settings and numerical summary.
- [Validation findings](docs/validation_findings.md): observed behaviour and limitations.

Included validation covers four two-dimensional synthetic datasets and three
seeds. Quantization error measures prototype coverage; topographic error uses
four-neighbour grid adjacency. These are in-sample diagnostics, not evidence of
financial usefulness or held-out prediction accuracy.
