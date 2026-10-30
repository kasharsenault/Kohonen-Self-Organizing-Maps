# T02-T07 - SOM data, grid, and learning steps

The package combines the team's components in one online SOM. Each sample finds
a winning node, receives a Gaussian neighbourhood around that winner, and moves
node weights towards the sample. Training repeats these steps while reducing
the learning rate and radius.

| Task | Owner | File and entry points |
| --- | --- | --- |
| T02 - Synthetic data | K | [datasets.py](datasets.py): `generate_datasets`, `minmax_scale` |
| T03 - Map setup | K | [map.py](map.py): `SOMMap` |
| T04 - Distance and BMU | Tac100 | [som.py](som.py): `distances`, `bmu`, `transform` |
| T05 - Neighbourhood | Jaden | [neighbourhood.py](neighbourhood.py): `gaussian_neighbourhood` |
| T06 - Weight updates | Tac100 | [som.py](som.py): `update` |
| T07 - Training loop | Tac100 | [som.py](som.py): `fit`, `exponential_decay` |

## Experiment entry points

- **T10:** [demo.py](demo.py) connects the data generator, map, training, and saved
  results. Run it from the repository root with `python -m ksom.demo` using the
  installed project environment.
- **T11:** [validation.py](validation.py) evaluates errors and stability across
  datasets and seeds. Run `python -m ksom.validation`.
- **T13:** [market_data.py](market_data.py) is the existing daily-return loader.
  The company-feature pipeline remains unfinished.

T08's dedicated hit maps and component planes are still to implement. Add reusable
plotting functions here and tests in the repository's `tests/` directory.
See the [development guide](../../docs/developer-guide.md) for array shapes.
