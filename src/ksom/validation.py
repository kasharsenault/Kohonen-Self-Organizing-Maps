"""T11: fixed-data, multiple-seed validation with an automatically written report."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from .datasets import generate_datasets
from .demo import _write_csv, plot_run, positive_int, save_history
from .som import SOM


def grid_distance_correlation(first, second):
    """Correlate corresponding pairwise grid distances, ignoring map orientation.

    This descriptive statistic is not a standard SOM quality score. Return NaN
    when either map has constant pair distances (e.g. all points share one BMU).
    """
    first, second = np.asarray(first), np.asarray(second)
    if first.shape != second.shape or first.ndim != 2 or first.shape[1] != 2:
        raise ValueError("BMU arrays must have matching shape (n_samples, 2)")
    upper = np.triu_indices(len(first), k=1)
    distances = [np.abs(x[:, None, :] - x[None, :, :]).sum(axis=-1)[upper]
                 for x in (first, second)]
    if any(len(d) == 0 or np.std(d) == 0 for d in distances):
        return float("nan")
    return float(np.corrcoef(*distances)[0, 1])


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        _write_csv(stream, records)


def run_validation(output, samples=600, epochs=40, rows=8, cols=8,
                   seeds=(7, 42, 6767), data_seed=6767):
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least two distinct model seeds")
    datasets = generate_datasets(samples, data_seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records, stability_records = [], []
    report = ["# T11: synthetic validation results", "",
              f"Configuration: {samples} observations per dataset; {rows} x {cols} grid; "
              f"{epochs} epochs; data seed {data_seed}; model/training seeds {list(seeds)}.", "",
              "All runs use learning rate 0.5 -> 0.05 and Gaussian radius "
              f"{max(rows, cols) / 2:g} -> 0.5, exponentially over individual updates. "
              "Data remain fixed across model seeds. Errors are in-sample diagnostics, "
              "not held-out prediction estimates. Std is population standard deviation.", "",
              "| Dataset | Initial QE mean | Final QE mean +/- std | Final TE mean +/- std | Grid-distance correlation mean |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for name, (data, labels) in datasets.items():
        bmus, dataset_records, correlations = [], [], []
        for seed in seeds:
            model = SOM(rows, cols, data.shape[1], seed=seed).fit(data, epochs=epochs, seed=seed)
            mapped = model.transform(data)
            bmus.append(mapped[:min(200, len(data))])
            final_metrics = model.history_[-1]
            record = {"dataset": name, "seed": seed,
                      "initial_qe": model.history_[0]["quantization_error"],
                      "final_qe": final_metrics["quantization_error"],
                      "final_te": final_metrics["topographic_error"],
                      "occupied_nodes": len(np.unique(mapped, axis=0))}
            records.append(record)
            dataset_records.append(record)
            prefix = output / f"{name}_seed{seed}"
            save_history(prefix.with_suffix(".csv"), model.history_)
            np.savez_compressed(prefix.with_suffix(".npz"), data=data, labels=labels,
                                weights=model.weights, bmus=mapped,
                                positions=model.positions, seed=seed, data_seed=data_seed)
            if seed == seeds[0]:
                plot_run(model, data, labels, prefix.with_suffix(".png"), name)
        for a, b in combinations(range(len(seeds)), 2):
            correlation = grid_distance_correlation(bmus[a], bmus[b])
            correlations.append(correlation)
            stability_records.append({"dataset": name, "seed_a": seeds[a],
                                      "seed_b": seeds[b], "correlation": correlation})
        initial = np.mean([r["initial_qe"] for r in dataset_records])
        qe = [r["final_qe"] for r in dataset_records]
        te = [r["final_te"] for r in dataset_records]
        report.append(f"| {name} | {initial:.5f} | {np.mean(qe):.5f} +/- {np.std(qe):.5f} "
                      f"| {np.mean(te):.5f} +/- {np.std(te):.5f} | {np.mean(correlations):.4f} |")
        print(f"{name}: QE={np.mean(qe):.5f}, TE={np.mean(te):.5f}", flush=True)
    improved = sum(r["final_qe"] < r["initial_qe"] for r in records)
    report += ["", "## Interpretation and limits", "",
               f"Final QE is below initialization in {improved}/{len(records)} runs. "
               "This measures improved prototype coverage; it does not prove correct clusters or convergence.", "",
               "TE uses four-neighbour adjacency (diagonals do not count). Lower is better. "
               "A one-node map has undefined TE, written as NaN. Inspect the curves and grid "
               "figures alongside the numbers: a low QE can coexist with a folded map.", "",
               "Stability is Pearson correlation of pairwise Manhattan distances between the "
               "first 200 observations' BMUs across seeds. Rotation and reflection of a map "
               "preserve these distances. Values near 1 indicate similar relative layouts, "
               "not identical node assignments. Constant pair distances give NaN. "
               "Error variability and distance correlation measure different kinds of stability.", "",
               "Separated clusters probe clear groups; overlapping clusters probe ambiguous "
               "boundaries; moons probe nonlinear structure; noisy clusters probe outliers. "
               "Labels are used only to colour figures and never enter training. Noise has label -1.", "",
               "Each dataset is independently min-max scaled by the supplied generator. "
               "QE magnitudes across datasets therefore have different scaling contexts. "
               "These four 2D cases and three default seeds are a baseline, not evidence about "
               "high-dimensional company data. No parameter selection or K-means/PCA comparison "
               "is performed (T12). More seeds and high-dimensional cases would strengthen validation.", "",
               "See runs.csv for individual errors and occupancy; stability.csv for seed pairs; "
               "each run's CSV for error curves, NPZ for arrays, and first-seed PNGs for learned grids."]
    write_csv(output / "runs.csv", records)
    write_csv(output / "stability.csv", stability_records)
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/validation"))
    parser.add_argument("--samples", type=positive_int, default=600)
    parser.add_argument("--epochs", type=positive_int, default=40)
    parser.add_argument("--rows", type=positive_int, default=8)
    parser.add_argument("--cols", type=positive_int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 6767])
    parser.add_argument("--data-seed", type=int, default=6767)
    args = parser.parse_args()
    if args.samples < 6 or args.data_seed < 0 or any(s < 0 for s in args.seeds):
        parser.error("samples must be at least 6; seeds must be nonnegative")
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        parser.error("provide at least two distinct model seeds")
    run_validation(args.output, args.samples, args.epochs, args.rows, args.cols,
                   tuple(args.seeds), args.data_seed)


if __name__ == "__main__":
    main()
