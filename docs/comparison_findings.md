# T12 parameter and model comparisons

```text
python -m pip install -r requirements-reproduce.txt -e ".[comparison]"
python -m ksom.comparison
python -m ksom.comparison --financial-data data/sp500_X_scaled.csv
```

[Synthetic summary](../output/comparison/summary.csv) and [runs](../output/comparison/runs.csv) · [S&P 500 summary](../output/comparison/sp500/summary.csv) and [runs](../output/comparison/sp500/runs.csv)

The sweep changes one setting at a time from the 8×8, 40-epoch baseline. The learning rate goes from 0.5 to 0.05 and the Gaussian radius from 4 to 0.5. We used 300 observations per synthetic dataset with data seed 6767, or all 503 ticker rows from the saved financial snapshot. SOM and K-means results are means across seeds 7, 42, and 6767. PCA uses two components and is run once per dataset.

| Dataset | 8×8 QE | 12×12 QE | 8×8 TE | 12×12 TE |
| --- | ---: | ---: | ---: | ---: |
| Separated clusters | 0.01801 | 0.01111 | 0.10889 | 0.11444 |
| Overlapping clusters | 0.03398 | 0.02202 | 0.09222 | 0.09778 |
| Nonlinear moons | 0.02507 | 0.01501 | 0.20222 | 0.35222 |
| Noisy clusters | 0.02465 | 0.01514 | 0.12778 | 0.12111 |
| S&P 500 snapshot | 1.14399 | 0.93999 | 0.22598 | 0.19019 |

QE measures distance to the winning prototype. TE is the fraction of points whose two closest nodes are not direct grid neighbours. Both are better when lower. Compare errors within a dataset because the feature scales differ.

- **Grid size:** The 12×12 map had the lowest QE of the tested settings in every dataset. On moons, its TE rose from 0.202 to 0.352, so the finer map fit points more closely while breaking more grid adjacencies.
- **Radius, rate and epochs:** Ending at radius 1.0 improved TE on all five datasets, at the cost of higher QE. Lowering the starting rate, narrowing the starting radius, or doubling epochs produced smaller changes in QE than changing grid size, with mixed effects on TE.
- **K-means:** At every matched prototype count, K-means had lower QE. On the financial snapshot with 144 prototypes, QE was 0.568 for K-means and 0.940 for SOM. K-means has no grid, so SOM topographic error does not apply to it.
- **PCA:** Two components retain the original 2D synthetic space. On the nine-feature financial data, they retained 41.4% of variance. Neighbourhood trustworthiness was 0.770 for PCA and 0.926 for the 12×12 SOM on that snapshot. This metric measures whether neighbours in the 2D result were also close in the original data.

For T14, start with the **12×12 map and 40 epochs**. It had the best financial QE and trustworthiness in this sweep. Keep the wider final radius as a comparison if grid adjacency matters more. These are exploratory results on one financial snapshot. The sweep did not test combinations of settings or performance on held-out data.
