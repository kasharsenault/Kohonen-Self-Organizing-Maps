# T11: synthetic validation results

Configuration: 600 observations per dataset; 8 x 8 grid; 40 epochs; data seed 6767; model/training seeds [7, 42, 6767].

All runs use learning rate 0.5 -> 0.05 and Gaussian radius 4 -> 0.5, exponentially over individual updates. Data remain fixed across model seeds. Errors are in-sample diagnostics, not held-out prediction estimates. Std is population standard deviation.

| Dataset | Initial QE mean | Final QE mean +/- std | Final TE mean +/- std | Grid-distance correlation mean |
| --- | ---: | ---: | ---: | ---: |
| separated_clusters | 0.05605 | 0.01819 +/- 0.00008 | 0.14056 +/- 0.01322 | 0.9550 |
| overlapping_clusters | 0.06004 | 0.03389 +/- 0.00008 | 0.07778 +/- 0.00567 | 0.9888 |
| nonlinear_moons | 0.06220 | 0.02593 +/- 0.00014 | 0.24333 +/- 0.00892 | 0.9787 |
| noisy_clusters | 0.06288 | 0.02620 +/- 0.00026 | 0.11667 +/- 0.02985 | 0.8603 |

## Interpretation and limits

Final QE is below initialization in 12/12 runs. This measures improved prototype coverage; it does not prove correct clusters or convergence.

TE uses four-neighbour adjacency (diagonals do not count). Lower is better. A one-node map has undefined TE, written as NaN. Inspect the curves and grid figures alongside the numbers: a low QE can coexist with a folded map.

Stability is Pearson correlation of pairwise Manhattan distances between the first 200 observations' BMUs across seeds. Rotation and reflection of a map preserve these distances. Values near 1 indicate similar relative layouts, not identical node assignments. Constant pair distances give NaN. Error variability and distance correlation measure different kinds of stability.

Separated clusters probe clear groups; overlapping clusters probe ambiguous boundaries; moons probe nonlinear structure; noisy clusters probe outliers. Labels are used only to colour figures and never enter training. Noise has label -1.

Each dataset is independently min-max scaled by the supplied generator. QE magnitudes across datasets therefore have different scaling contexts. These four 2D cases and three default seeds are a baseline, not evidence about high-dimensional company data. No parameter selection or K-means/PCA comparison is performed (T12). More seeds and high-dimensional cases would strengthen validation.

See runs.csv for individual errors and occupancy; stability.csv for seed pairs; each run's CSV for error curves, NPZ for arrays, and first-seed PNGs for learned grids.
