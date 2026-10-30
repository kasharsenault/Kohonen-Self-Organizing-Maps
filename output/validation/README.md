# T11 - Validation errors and stability

The included experiment uses four fixed synthetic datasets, 600 observations
per dataset, an 8 x 8 grid, and 40 epochs. Model initialization and training seeds
are 7, 42, and 6767, producing 12 runs. The data seed stays fixed at 6767.

| File | Contents |
| --- | --- |
| [report.md](report.md) | Configuration, error means and standard deviations, and limitations |
| [runs.csv](runs.csv) | Initial/final quantization error, final topographic error, and occupied nodes for each run |
| [stability.csv](stability.csv) | Pairwise grid-distance correlations between model seeds |
| `<dataset>_seed<seed>.csv` | Training history for one dataset and seed |
| `<dataset>_seed<seed>.npz` | Data, labels, weights, BMUs, positions, and seed metadata |
| `<dataset>_seed7.png` | Learned grid and training curves for the first seed |

Run `python -m ksom.validation` in the installed project environment. Use
`--output output/another-validation` for a separate experiment. These are
in-sample diagnostics on 2D data; the company-data study is still pending.

Read the [findings](../../docs/validation_findings.md) for interpretation and the
[theory notes](../../docs/theory.md#6-quantization-topology-and-stability-t11)
for metric definitions.
