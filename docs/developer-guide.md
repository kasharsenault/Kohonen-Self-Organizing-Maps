# Development guide

This guide covers installation and commands for the added SOM implementation.
The [project plan](project-plan.md) lists all tasks, owners, and remaining work.
The original team README and pytest configuration are preserved at the repository
root. Package metadata for T10 is in `setup.py`.

## Getting started

From the repository root in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ksom.demo
.\.venv\Scripts\python.exe -m ksom.validation
```

On macOS/Linux, create the environment with `python3 -m venv .venv` and use
`.venv/bin/python` for the remaining commands. Installation requires network
access; the synthetic demo and validation run offline.

## Python API

```python
from ksom import SOM
from ksom.datasets import generate_datasets

data, labels = generate_datasets(seed=6767)["separated_clusters"]
model = SOM(rows=8, cols=8, input_dim=data.shape[1], seed=6767)
model.fit(data, epochs=40, seed=6767)
winner = model.bmu(data[0])
coordinates = model.transform(data)
print(model.quantization_error(data))
print(model.topographic_error(data))
```

## Array and training contracts

| Value | Shape or convention |
| --- | --- |
| Input data | `(n_samples, input_dim)`; nonempty and finite |
| Node weights | `(rows, cols, input_dim)` |
| Fixed grid positions | `(rows, cols, 2)` |
| `bmu(sample)` | `(row, column)`; ties choose the first row-major node |
| `transform(data)` | `(n_samples, 2)` BMU coordinates |
| `distances(sample)` | `(rows, cols)` Euclidean feature-space distances |
| `history_` | Initial metrics plus one record per completed epoch |

Scale input features before training. `SOM` extends `SOMMap` and preserves its
seeded random initialization. Training converts the BMU coordinate to a flat
index and flattens positions for `gaussian_neighbourhood`, then reshapes the
influence back to the grid. Every epoch visits each observation once.

Each `fit` call continues current weights but starts a fresh schedule and history.
Use the same initialization seed, training seed, data, and settings to reproduce
a run in the same environment. Learning rate defaults to 0.5 -> 0.05 and radius
to `max(rows, cols) / 2` -> 0.5 over individual updates.

## Visualization integration

Load saved maps with `numpy.load`. `weights[..., feature]` provides values for
a component plane; `bmus` provides the node assignments needed for a hit map.
The demo plots the grid over 2D data and training-error history. Dedicated
hit-map and component-plane plotting is tracked under T08. Jaden's original
`visualization.py` is preserved but unfinished and currently has syntax errors;
the demo does not import it. The three T08/T09 placeholder test files are empty.

The synthetic noise label is -1. Labels colour figures and never enter training.
Code that plots input feature coordinates should account for feature count
rather than assume that all future datasets are 2D.

## Validation and reproducibility

`python -m ksom.validation` fixes each synthetic dataset and varies model/training
seeds. It records quantization error, four-neighbour topographic error, occupancy,
and a descriptive grid-distance correlation across runs. See the
[saved-results guide](../output/README.md) for formats and the
[theory notes](theory.md) for definitions.

The included experiment uses the main dependency versions in
`requirements-reproduce.txt` with Python 3.12.14. To install those versions in
an environment that supports them, run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-reproduce.txt -e .
```

The normal package installation supports Python 3.10 or newer; pinned experiment
versions may require a newer interpreter. Exact floating-point results across
dependency versions are not guaranteed.

## Financial-data starting point

The existing `market_data.load_market_data` function requires optional dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[market]"
```

It downloads closing prices and returns scaled daily-return vectors with dates
and ticker metadata. Rows are dates and columns are tickers. This is a starting
point for financial experiments, not the company-feature dataset in T13.
Keep downloads and generated features in `data/raw/` and `data/processed/`;
keep source and preprocessing instructions in version control.
