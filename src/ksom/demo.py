"""T10: run a complete synthetic-data experiment without network access."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .datasets import generate_datasets
from .som import SOM


def _write_csv(stream, records):
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)


def save_history(path, history):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        _write_csv(stream, history)


def plot_run(model, data, labels, path, title):
    """Small integration figure; T08 can consume weights and BMUs from the NPZ."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].scatter(data[:, 0], data[:, 1], c=labels, cmap="tab10", s=10, alpha=0.5)
    weights = model.weights
    for row in weights:
        axes[0].plot(row[:, 0], row[:, 1], "k.-", linewidth=0.6, markersize=2)
    for col in weights.transpose(1, 0, 2):
        axes[0].plot(col[:, 0], col[:, 1], "k.-", linewidth=0.6, markersize=2)
    axes[0].set(title="Learned grid in feature space", xlabel="Scaled feature 1",
                ylabel="Scaled feature 2", xlim=(-0.05, 1.05), ylim=(-0.05, 1.05))
    history = model.history_
    axes[1].plot([r["epoch"] for r in history],
                 [r["quantization_error"] for r in history], label="Quantization error")
    axes[1].plot([r["epoch"] for r in history],
                 [r["topographic_error"] for r in history], label="Topographic error")
    axes[1].set(xlabel="Epoch", ylabel="Error", title="Training diagnostics")
    axes[1].legend()
    fig.suptitle(title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="separated_clusters", choices=[
        "separated_clusters", "overlapping_clusters", "nonlinear_moons", "noisy_clusters"])
    parser.add_argument("--samples", type=positive_int, default=600)
    parser.add_argument("--epochs", type=positive_int, default=40)
    parser.add_argument("--rows", type=positive_int, default=8)
    parser.add_argument("--cols", type=positive_int, default=8)
    parser.add_argument("--seed", type=int, default=6767)
    parser.add_argument("--output", type=Path, default=Path("output/demo"))
    args = parser.parse_args()
    if args.samples < 6 or args.seed < 0:
        parser.error("samples must be at least 6 and seed must be nonnegative")
    data, labels = generate_datasets(args.samples, args.seed)[args.dataset]
    model = SOM(args.rows, args.cols, data.shape[1], seed=args.seed)
    model.fit(data, epochs=args.epochs, seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "map.npz", data=data, labels=labels,
                        weights=model.weights, positions=model.positions,
                        bmus=model.transform(data), seed=args.seed, epochs=args.epochs,
                        dataset=args.dataset)
    save_history(args.output / "history.csv", model.history_)
    plot_run(model, data, labels, args.output / "demo.png", args.dataset)
    before, after = model.history_[0], model.history_[-1]
    print(f"QE: {before['quantization_error']:.6f} -> {after['quantization_error']:.6f}")
    print(f"Final TE: {after['topographic_error']:.6f}")
    print(f"Saved results to {args.output.resolve()}")


if __name__ == "__main__":
    main()
