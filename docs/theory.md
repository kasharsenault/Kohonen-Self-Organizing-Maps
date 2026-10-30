# T01 - Kohonen Self-Organizing Map theory notes

These notes describe the conventional online SOM implemented here. KSOM means
**Kohonen** SOM, not kernel SOM. A Kohonen SOM is the conventional
SOM itself; it does not extend a separate traditional SOM.

For the implementation, see [som.py](../src/ksom/som.py): section 3 explains
T04 (distance and BMU), section 4 explains T06 (weight updates), and section 5
explains T07 (training). The Gaussian neighbourhood used by those steps is T05
in [neighbourhood.py](../src/ksom/neighbourhood.py).

## 1. Learning problem and representation

Unsupervised learning looks for structure without target labels. Clustering groups
similar observations, while dimensionality reduction represents them with fewer
coordinates. A SOM combines prototype learning with a fixed low-dimensional grid:
each observation maps to the grid location of its closest prototype. Neighbouring
prototypes are encouraged to resemble each other.

Write an observation as x in R^d. Each of M nodes has a codebook (weight) vector
w_i in R^d and a fixed grid coordinate r_i = (row_i, col_i). The codebook lives in
feature space; the grid coordinate lives in map space. Learning changes w_i, never
r_i. Our rectangular R x C grid has M = R*C nodes, open boundaries, and no wrapping.
The default 8 x 8 map contains 64 prototypes, each with d components.

The grid is not automatically a set of discrete clusters. Several neighbouring
nodes may represent one cluster; some nodes receive no observations. Mapping x
to a BMU gives a discrete 2D representation and loses information. Nearby map
locations suggest similarity, but grid distances are not exact input distances.
Folds and distortions remain possible.

## 2. Scaling, assumptions, and initialization

Euclidean distance is sensitive to units: a feature measured in thousands can
dominate one measured in fractions. The supplied generator scales each feature:

    x_scaled[j] = (x[j] - min_j) / (max_j - min_j)

For a constant feature, it uses denominator 1 so the result is zero. Nonfinite
inputs are rejected. For a future train/test study, fit scaling on training data
only and reuse those bounds on test data. Current synthetic experiments scale
each complete dataset and report in-sample diagnostics.

The supplied SOMMap initializes weights independently from Uniform[0,1) using a
local NumPy generator. This matches the generated data's ranges. For other data,
scale first or deliberately choose a different initialization in a later study.
Initialization and sample-order seeds both matter. Matching seeds and settings
reproduce a run in the same environment; exact floating-point equality across
NumPy versions is not promised.

Assumptions: observations are finite numeric vectors with a common dimension;
Euclidean feature distance is meaningful after scaling; a rectangular 2D grid is
appropriate; sample order has no intended temporal meaning. We use online updates,
shuffling each epoch, and a fixed epoch count. Synthetic labels colour plots only.

## 3. Competitive learning, distance, and the BMU (T04)

For every presented observation, nodes compete to be the closest prototype:

    d_i(x) = ||x - w_i||_2 = sqrt(sum_j (x[j] - w_i[j])^2)
    c(x) = argmin_i d_i(x)

Node c is the best matching unit (BMU). Squared Euclidean distance gives the same
winner, but our public function returns ordinary Euclidean distance. Exact ties
choose the earliest row-major node: (0,0), (0,1), and so on. This also specifies
tie handling for the first/second-BMU quality calculation.

`distances(x)` returns an R x C array; `bmu(x)` returns (row, column).
`transform(X)` returns one BMU coordinate per observation. Searching all nodes
costs O(M*d) per sample. Map coordinates are not used to choose the BMU.

## 4. Gaussian cooperation and weight updates (T05/T06)

After competition, nodes cooperate. A Gaussian sets how strongly node i learns
according to its distance from the winner on the grid:

    h_ci(t) = exp(-||r_c - r_i||_2^2 / (2*sigma(t)^2))
    w_i(t+1) = w_i(t) + alpha(t)*h_ci(t)*(x(t) - w_i(t))

Alpha is the learning rate; sigma is the radius in grid units. The BMU's influence
is 1. Distant nodes have less influence, with equal influence at equal distance.
The Gaussian includes every node, though distant effects may be negligible; it
does not have a hard cutoff at sigma. T05's existing function expects flattened
grid positions and a flat BMU index. T06 adapts the map to that interface and
reshapes the resulting influences.

All prototypes move towards the same observation using their previous values.
For example, scalar BMU w=0, x=0.2, alpha=0.5 becomes 0.1. A neighbour at grid
distance 1 with sigma=1 receives exp(-1/2) times the learning rate. For
0 < alpha <= 1 and 0 <= h <= 1, each new vector is a convex combination of the
old vector and x. Scaled inputs and weights therefore stay in [0,1]. Sigma must
remain positive; invalid rates and radii are rejected before training.

## 5. Schedules and the training procedure (T07)

An epoch presents all N observations once. E epochs give T=N*E online updates.
For update t=0,...,T-1, use p=t/(T-1) when T>1:

    alpha(t) = alpha_start * (alpha_end / alpha_start)^p
    sigma(t) = sigma_start * (sigma_end / sigma_start)^p

For T=1, use starting values. Otherwise both endpoints are reached, with decay
per observation. Defaults are alpha 0.5 -> 0.05 and sigma max(R,C)/2 -> 0.5.
Final values must not exceed starts. A large early radius encourages global
organization; a smaller late radius permits local adjustment. A smaller late
learning rate reduces the size of changes.

```text
initialize fixed rectangular grid and seeded random prototype vectors
record initial errors on all observations
for each epoch:
    shuffle observation indices using a local seeded generator
    for each observation x in that order:
        calculate alpha and sigma for the current update
        find c = argmin distance(x, w_i)
        calculate Gaussian h_ci from fixed grid distances
        update every w_i by alpha * h_ci * (x - w_i)
    record full-data quantization and topographic errors
return learned weights, history, and BMU mapping
```

Online training changes weights after every observation. Batch SOM gathers
assignments/influences before a batch-wide update; that separate procedure is not
implemented. Calling `fit` again continues current weights but starts a fresh
schedule and history.

Updates cost O(E*N*M*d). Error recording adds full-data passes each epoch;
sorting for topographic error adds O(E*N*M*log M). Weights occupy O(M*d) storage.
Fixed epochs are a stopping rule, not a convergence test. Plateaus and smaller
weight changes suggest stabilization but do not guarantee an optimal map.
QE may rise while broad neighbourhoods reorganize prototypes; it need not
decrease after every update or epoch.

## 6. Quantization, topology, and stability (T11)

Quantization error measures prototype coverage:

    QE = (1/N) * sum_n ||x_n - w_c(x_n)||_2

This is mean unsquared distance, not squared error or RMSE. Lower is better for
fixed data and scaling. Adding nodes can reduce QE without improving topology;
QE alone cannot establish correct clustering.

Let c1(x) and c2(x) be the closest and second-closest nodes. Topographic error is:

    TE = (1/N) * sum_n I[c1(x_n) and c2(x_n) are not adjacent]

We use four-neighbour adjacency: abs(delta_row)+abs(delta_col)=1. Diagonals are
not adjacent. The Gaussian still uses Euclidean grid distance; these are separate
choices. TE ranges from 0 to 1, with lower values preferred. A one-node map has
no second BMU, so its TE is undefined (NaN). Exact ties can affect the result.

Validation fixes each generated dataset and varies initialization/training seeds.
It reports QE, TE, occupancy, and error variability. It also correlates pairwise
Manhattan distances between the first 200 observations' BMUs across runs. This
extra descriptive stability statistic is invariant to grid rotations/reflections;
it is not a standard replacement for QE or TE. Values near 1 indicate similar
relative layouts. Constant distances make correlation undefined. Similar errors
alone do not imply similar layouts.

Four cases cover separated groups, overlapping groups, nonlinear moons, and
groups with noise. Results apply to these 2D synthetic cases. Generalization,
high-dimensional behaviour, parameter sensitivity, and financial meaning need
later experiments. A repeatable run can still consistently produce a poor map.

## 7. Visualization and interpretation handoff (T08/T10)

A hit map counts observations assigned to each node. A component plane colours
nodes by one codebook coordinate. A U-matrix summarizes distances between nearby
codebooks to help expose boundaries. These displays answer different questions
and should accompany numerical errors. High hit counts do not automatically
indicate a distinct cluster.

The demo saves weights, fixed grid positions, BMUs, data, and labels for Jaden's
plots. Its basic figure overlays the learned grid on the 2D input and plots error
history. A folded grid can expose failures hidden by a reasonable QE.

## References

These notes paraphrase the method and specify this implementation. They do not
quote the project proposal's linked Appendix A paper.

- Kohonen and Honkela (2007), [Kohonen Network, Scholarpedia](https://www.scholarpedia.org/article/Kohonen_networks): competitive learning and SOM equations.
- Kohonen (2013), [Essentials of the self-organizing map](https://hasler.ece.gatech.edu/Courses/MachineLearning/FoundationalPapers/KohonenSOM2013.pdf): codebook interpretation and overview.
- SOM Toolbox, [som_quality documentation](https://www.cis.hut.fi/somtoolbox/package/docs2/som_quality.html): QE and TE definitions. Our four-neighbour rule is specified above.
