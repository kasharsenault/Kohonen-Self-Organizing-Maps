"""T12: reproducible SOM sensitivity study and K-means/PCA comparisons.

Run with ``python -m ksom.comparison`` (requires the comparison extra).
All metrics describe fixed data in sample; no tuning/test split is used.
"""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from threadpoolctl import threadpool_limits

from .datasets import generate_datasets
from .demo import positive_int
from .som import SOM
from .validation import write_csv


@dataclass(frozen=True)
class Setting:
    name: str
    rows: int = 8
    cols: int = 8
    epochs: int = 40
    learning_rate: float = 0.5
    final_learning_rate: float = 0.05
    sigma: float = 4.0
    final_sigma: float = 0.5


def parameter_settings(epochs=40):
    """One-factor-at-a-time contrasts; not an exhaustive optimization search."""
    baseline = Setting("baseline", epochs=epochs)
    return [baseline,
            replace(baseline, name="grid4", rows=4, cols=4),
            replace(baseline, name="grid12", rows=12, cols=12),
            replace(baseline, name="low_rate", learning_rate=0.1),
            replace(baseline, name="narrow_start", sigma=1.0),
            replace(baseline, name="wide_finish", final_sigma=1.0),
            replace(baseline, name="short_training", epochs=max(1, epochs // 2)),
            replace(baseline, name="long_training", epochs=epochs * 2)]


def prototype_errors(data, prototypes):
    """Return mean nearest Euclidean distance and mean nearest squared distance."""
    squared = ((data[:, None, :] - prototypes[None, :, :]) ** 2).sum(axis=-1)
    nearest = squared.min(axis=1)
    return float(np.sqrt(nearest).mean()), float(nearest.mean())


def summarize(records):
    summaries = []
    for key in dict.fromkeys((r["dataset"], r["method"], r["setting"]) for r in records):
        group = [r for r in records if (r["dataset"], r["method"], r["setting"]) == key]
        row = dict(zip(("dataset", "method", "setting"), key))
        row["runs"] = len(group)
        for metric in ("qe", "mse", "te", "trustworthiness", "occupied_nodes",
                       "explained_variance", "reconstruction_mse"):
            values = [r[metric] for r in group if r[metric] is not None]
            row[metric + "_mean"] = float(np.mean(values)) if values else None
            row[metric + "_std"] = float(np.std(values)) if values else None
        summaries.append(row)
    return summaries


def _record(dataset, method, setting, seed=None, **metrics):
    row = dict(dataset=dataset, method=method, setting=setting, seed=seed)
    row.update({key: None for key in (
        "nodes", "epochs", "learning_rate", "final_learning_rate", "sigma",
        "final_sigma", "qe", "mse", "te", "trustworthiness", "occupied_nodes",
        "explained_variance", "reconstruction_mse")})
    row.update(metrics)
    return row


def run_comparison(samples=300, epochs=40, seeds=(7, 42, 6767), data_seed=6767,
                   financial_data=None):
    if samples < 6 or epochs < 1:
        raise ValueError("samples must be at least 6 and epochs must be positive")
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("provide at least two distinct model seeds")
    if data_seed < 0 or any(s < 0 for s in seeds):
        raise ValueError("seeds must be nonnegative")
    settings = parameter_settings(epochs)
    if financial_data is None:
        datasets = generate_datasets(samples, data_seed)
    else:
        with Path(financial_data).open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream)
            header = next(reader, [])
            if len(header) < 3 or header[0] != "company_id":
                raise ValueError("Expected a company_id column and at least two features")
            data = np.array([row[1:] for row in reader], dtype=float)
        if (data.ndim != 2 or data.shape[1] != len(header) - 1 or len(data) < 6
                or not np.isfinite(data).all()):
            raise ValueError("Financial data must contain at least six rows of finite features")
        datasets = {"sp500": (data, None)}
    records = []
    # Limit BLAS/OpenMP overhead and make the execution policy explicit.
    with threadpool_limits(limits=1):
        for name, (data, _) in datasets.items():
            neighbours = min(10, (len(data) - 1) // 2)
            for setting in settings:
                params = asdict(setting)
                for key in ("name", "rows", "cols"):
                    params.pop(key)
                for seed in seeds:
                    model = SOM(setting.rows, setting.cols, data.shape[1], seed=seed)
                    model.fit(data, seed=seed, **params)
                    bmus = model.transform(data)
                    qe, mse = prototype_errors(data, model.weights.reshape(-1, data.shape[1]))
                    records.append(_record(name, "SOM", setting.name, seed,
                        nodes=setting.rows * setting.cols, **params, qe=qe, mse=mse,
                        te=model.topographic_error(data),
                        trustworthiness=trustworthiness(data, bmus, n_neighbors=neighbours),
                        occupied_nodes=len(np.unique(bmus, axis=0))))
            for nodes in sorted({s.rows * s.cols for s in settings}):
                # K-means cannot use more centroids than observations.
                if nodes > len(data):
                    continue
                for seed in seeds:
                    model = KMeans(n_clusters=nodes, n_init=10, max_iter=300,
                                   algorithm="lloyd", random_state=seed).fit(data)
                    qe, mse = prototype_errors(data, model.cluster_centers_)
                    records.append(_record(name, "K-means", f"k{nodes}", seed,
                        nodes=nodes, qe=qe, mse=mse,
                        occupied_nodes=len(np.unique(model.labels_))))
            pca = PCA(n_components=2, svd_solver="full").fit(data)
            embedding = pca.transform(data)
            reconstruction = pca.inverse_transform(embedding)
            records.append(_record(name, "PCA", "2_components",
                trustworthiness=trustworthiness(data, embedding, n_neighbors=neighbours),
                explained_variance=float(pca.explained_variance_ratio_.sum()),
                reconstruction_mse=float(np.mean((data - reconstruction) ** 2))))
            print(f"{name}: parameter sweep and baselines complete", flush=True)
    print_results(summarize(records))
    return records


def print_results(summaries):
    """Print in-sample results; no files are created."""
    print("\nMean +/- population SD across model seeds; all scores are in sample.")
    print("QE: mean Euclidean prototype error; MSE: mean squared prototype distance.")
    print("TE: four-neighbor topographic error. Lower errors are better.")
    print("Trustworthiness: neighborhood preservation; higher is better (maximum 1).")
    print("K-means uses matched prototype counts and 10 restarts.")
    print("PCA uses two components; on 2D inputs it retains the full space.")
    metrics = ("qe", "mse", "te", "trustworthiness", "explained_variance",
               "reconstruction_mse")
    previous = None
    for row in summaries:
        if row["dataset"] != previous:
            previous = row["dataset"]
            print(f"\n{previous}")
        values = []
        for metric in metrics:
            mean = row[metric + "_mean"]
            if mean is not None:
                std = row[metric + "_std"]
                values.append(f"{metric}={mean:.5f} +/- {std:.5f}")
        print(f"  {row['method']} / {row['setting']}: " + "; ".join(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=positive_int, default=300)
    parser.add_argument("--epochs", type=positive_int, default=40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 6767])
    parser.add_argument("--data-seed", type=int, default=6767)
    parser.add_argument("--financial-data", type=Path, help="run on a T13 scaled feature CSV instead")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples < 6 or args.data_seed < 0 or any(s < 0 for s in args.seeds):
        parser.error("samples must be at least 6; seeds must be nonnegative")
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("provide at least two distinct model seeds")
    records = run_comparison(args.samples, args.epochs, tuple(args.seeds), args.data_seed,
                             financial_data=args.financial_data)
    output = args.output or Path("output/comparison")
    if args.output is None and args.financial_data is not None:
        output = output / "sp500"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "runs.csv", records)
    write_csv(output / "summary.csv", summarize(records))


if __name__ == "__main__":
    main()
