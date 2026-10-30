# T11 - Initial findings from the included runs

These findings refer to the saved `output/validation/runs.csv`, `stability.csv`,
and `report.md`: four fixed datasets, 600 observations each, an 8 x 8 map, 40
epochs, and model/training seeds 7, 42, and 6767. They are descriptive in-sample
results. The data generator seed is fixed at 6767 across model runs.

To reproduce this baseline, run `python -m ksom.validation` from the repository
root in the installed project environment. The [validation results guide](../output/validation/README.md)
lists the saved files and the [development guide](developer-guide.md) defines
the command's reproducibility settings.

## Observed behaviour

Every one of the 12 runs finishes with lower quantization error (QE) than its
random initialization. Across seeds, mean QE changes from 0.05605 to 0.01819 for
separated clusters, 0.06004 to 0.03389 for overlapping clusters, 0.06220 to 0.02593
for moons, and 0.06288 to 0.02620 for noisy clusters. This supports successful
prototype adaptation in all four cases. It does not establish optimality or
correctly recovered clusters.

Final QE varies little across the three seeds: population standard deviations
range from about 0.00008 to 0.00026. Layouts show more variation than these small
error differences suggest. The descriptive grid-distance correlations average
0.9550 for separated groups, 0.9888 for overlapping groups, 0.9787 for moons, and
0.8603 for noisy groups. For the noisy case, two seed-pair correlations are about
0.80 while the third is 0.97. Noise therefore coincides with less consistent
relative layouts in these runs, despite similar final QE.

Moons have the highest mean four-neighbour topographic error (TE), 0.24333,
compared with 0.14056 for separated clusters, 0.07778 for overlapping clusters,
and 0.11667 for noisy clusters. About 24% of moon observations have first and
second BMUs that are not direct grid neighbours. This is a topology limitation
of this configuration, even though its cross-seed relative layouts are similar.
Repeatability and topology quality are different properties.

All 64 nodes are occupied in the overlapping cases. Separated groups occupy
52-53 nodes, moons 50-51, and noisy groups 61-63. The separated-data figure shows
prototypes bridging the empty space between the three groups. Unoccupied nodes
are therefore not automatically a bug: a connected grid can span gaps in the
input distribution. The learned grid and error histories should be inspected
together rather than treating occupied node counts as cluster counts.

The included demo's QE initially rises during broad-neighbourhood organization
and then falls to 0.01810. Training is not monotone in QE, and the fixed 40-epoch
budget is not proof of convergence.

## Limits and next steps

The four datasets are independently min-max scaled, so their QE magnitudes do
not share identical raw units. The observations above describe these settings;
they do not rank the underlying learning problems by difficulty. TE depends on
the chosen four-neighbour rule; an eight-neighbour definition would differ.

The stability correlation compares pairwise Manhattan grid distances for the
first 200 observations and ignores rotations/reflections. It is an additional
descriptive check, not a standard SOM quality metric or a test of statistical
significance. Only three seeds and one data realization per case were examined.

T12 should investigate settings before claiming the moon topology is intrinsic
to SOMs. Additional data seeds, high-dimensional cases, and a train-only fitted
scaler with held-out evaluation would strengthen the evidence. K-means/PCA
comparisons, company financial features, and final project conclusions remain
T12-T14 work.
