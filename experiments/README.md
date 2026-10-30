# T12 and S03 - Comparisons and performance experiments

These workspaces are reserved for experiments that are not implemented yet:

- [comparisons/](comparisons/README.md): T12 parameter studies and comparisons of
  SOM with K-means and PCA.
- [performance/](performance/README.md): optional S03 measurements of faster
  implementations, memory use, and output quality.

Keep reusable algorithms in `src/ksom/` and experiment drivers here. Record the
dataset, preprocessing, settings, seeds, and commands alongside each experiment.
The existing T11 synthetic baseline runs through `python -m ksom.validation`;
it is not a substitute for these comparisons.
