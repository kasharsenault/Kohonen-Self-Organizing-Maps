# Project plan

This plan covers the full team project. Status describes the code and results
currently in the repository; a reserved path is not a completed implementation.

## Core tasks

| Task | Owner | Status | Implementation and deliverable |
| --- | --- | --- | --- |
| T01 - Theory notes | Tac100 | Implemented | [Theory notes](theory.md): concepts, equations, assumptions, and training pseudocode. |
| T02 - Synthetic data | K | Implemented | [datasets.py](../src/ksom/datasets.py): four synthetic datasets and min-max scaling. |
| T03 - Map setup | K | Implemented | [map.py](../src/ksom/map.py): rectangular grid, weights, and seeded initialization. |
| T04 - Distance and BMU | Tac100 | Implemented | [som.py](../src/ksom/som.py): `distances`, `bmu`, and `transform`. |
| T05 - Neighbourhood function | Jaden | Implemented | [neighbourhood.py](../src/ksom/neighbourhood.py): Gaussian influence around the winner. |
| T06 - Weight updates | Tac100 | Implemented | `SOM.update` in [som.py](../src/ksom/som.py): neighbourhood-weighted updates. |
| T07 - Training loop | Tac100 | Implemented | `SOM.fit` and `exponential_decay` in [som.py](../src/ksom/som.py): seeded epochs and learning-rate/radius schedules. |
| T08 - Visualizations | Jaden | Partial | [visualization.py](../src/ksom/visualization.py) contains Jaden's unfinished hit-map/component-plane work, preserved from `neighbourhood`. It currently has syntax errors. The T10 demo separately plots the grid and errors. |
| T09 - Testing | Jaden | Partial | [tests](../tests) preserves Jaden's Gaussian tests and empty `test_.py`, `test_training.py`, and `test_visualization.py` files. Tac100 added SOM, repeatability, and command integration checks; visualization coverage remains unfinished. |
| T10 - Integration and demo | Tac100 | Implemented | [demo.py](../src/ksom/demo.py), [setup.py](../setup.py), and [development guide](developer-guide.md): working demo, package setup, and run instructions. |

## Later project tasks

| Task | Owner | Status | Implementation and deliverable |
| --- | --- | --- | --- |
| T11 - Validation | Tac100 | Baseline implemented | [validation.py](../src/ksom/validation.py) and [findings](validation_findings.md): errors and stability across four fixed datasets and three model seeds. More data realizations and high-dimensional cases remain follow-up work. |
| T12 - Parameters and comparisons | Unassigned | Planned | Use [experiments/comparisons](../experiments/comparisons) for parameter studies and SOM/K-means/PCA comparison drivers. Save metrics and figures under `output/comparisons/`. |
| T13 - Financial data | Unassigned | Partial | [market_data.py](../src/ksom/market_data.py) loads aligned daily returns by date. Company-level features, cleaning decisions, and provenance are not implemented. Use [data/raw](../data/raw) and [data/processed](../data/processed) for local data. |
| T14 - Final analysis | Unassigned | Planned | Use [reports](../reports) for the report and [presentations](../presentations) for slides, supported by measured results. |

## Optional extensions

| Task | Owner | Status | Reserved workspace and deliverable |
| --- | --- | --- | --- |
| S01 - Interactive map | Unassigned | Planned | [extensions/interactive_map](../extensions/interactive_map): explore companies, node assignments, and feature values. |
| S02 - Market regimes | Unassigned | Planned | [extensions/market_regimes](../extensions/market_regimes): rolling-window features, market regimes, and changes over time. |
| S03 - Performance | Unassigned | Planned | [experiments/performance](../experiments/performance): compare speed, memory, and output quality for faster training approaches. |

## Remaining deliverables

- **T08:** finish the existing `src/ksom/visualization.py` work for hit maps and one component plane per feature. Consume the
  existing `weights`, `positions`, and `bmus` arrays. Place reusable plotting code
  in `src/ksom/` and figures in `output/visualizations/`.
- **T09:** extend `tests/` as components are added, including T08 plots, data/map
  boundaries, repeatability, and new experiment entry points.
- **T12:** record settings, seeds, preprocessing, and comparable evaluation
  measures. Document how clustering and dimensionality-reduction methods answer
  different questions instead of treating all scores as interchangeable.
- **T13:** decide the unit of observation and financial feature definitions.
  Record sources, acquisition dates, missing-data treatment, and scaling.
  The current loader maps dates to return vectors; it does not yet construct
  one observation per company. Fit preprocessing on training data if a held-out
  evaluation is introduced.
- **T14:** assemble methods, results, figures, limitations, and conclusions.
  Keep report and presentation sources with reproducible experiment instructions.
  Financial claims require results from T13 rather than synthetic results alone.
- **S01–S03:** define each experiment or interface before adding dependencies;
  keep extensions optional so the baseline demo continues to run alone.

## Team workflow

1. Update the relevant row when work starts, an owner is assigned, or a deliverable
   is completed. Keep owner names consistent with the agreed task list.
2. Put reusable algorithms in `src/ksom/` and tests in `tests/`. Use the reserved
   directories for experiments, data, and final artifacts rather than separate
   copies of the SOM code for each contributor.
3. Record settings and seeds alongside results. Keep financial data files local; commit acquisition/processing instructions and deliberately
   chosen shareable fixtures separately.
4. Run `python -m pytest -q` with the installed project environment before opening
   a pull request. Include a short description of the change and checks run.
