# T10 and T11 - Saved demo and validation results

Start with the figures and reports. The CSV and NPZ files let you inspect or
reproduce the numerical results; you do not need to open every file.

The [demo directory](demo/README.md) belongs to T10. The
[validation directory](validation/README.md) belongs to T11. Their READMEs explain
the settings and files saved by each command.

## Demo

| File | Purpose |
| --- | --- |
| [demo/demo.png](demo/demo.png) | Learned grid and training-error curves |
| [demo/history.csv](demo/history.csv) | Error, learning rate, and radius after each epoch |
| `demo/map.npz` | NumPy archive containing data, weights, grid positions, labels, and BMUs |

## Validation

| File | Purpose |
| --- | --- |
| [validation/report.md](validation/report.md) | Settings and summary across four datasets and three seeds |
| [validation/runs.csv](validation/runs.csv) | Final errors and occupied-node counts for each run |
| [validation/stability.csv](validation/stability.csv) | Layout similarity between pairs of seeds |
| `validation/<dataset>_seed7.png` | Example learned grid for each dataset |
| `validation/<dataset>_seed<seed>.csv` | Training history for one run |
| `validation/<dataset>_seed<seed>.npz` | Data and learned map for one run |

For a written explanation, read [validation findings](../docs/validation_findings.md).
The supplied results are a fixed experiment; a new run with different settings
will change the numerical results. Use `--output output/my-experiment` to save
another run separately.
