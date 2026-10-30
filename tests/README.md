# T09 - Component and integration tests

T09 is assigned to Jaden. This directory contains the existing Gaussian tests
and the checks added alongside the SOM and demo implementation.

| File | What it checks |
| --- | --- |
| [test_neighbourhood.py](test_neighbourhood.py) | Gaussian shape, winner influence, symmetry, radius, and invalid sigma |
| [test_som.py](test_som.py) | BMU selection, update equations, decay schedules, error definitions, and repeatability |
| [test_experiments.py](test_experiments.py) | Demo and validation commands; agreement between reports, histories, and saved maps |

After installing the project with its test dependencies, run from the repository
root with `python -m pytest -q` in the project environment. Setup commands are in
the [main README](../README.md#getting-started).

T09 remains partial: add coverage for dedicated T08 visualizations and future
components as they are implemented. Passing the current tests does not mean the
planned financial analysis or optional extensions are complete.
