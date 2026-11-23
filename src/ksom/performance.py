from pathlib import Path
from statistics import median
from time import perf_counter
import tracemalloc

import numpy as np
import pandas as pd

from .datasets import generate_datasets
from .som import SOM
from .validation import write_csv


class BatchedSOM(SOM):
    def _distance_batches(self, data):
        data = self._data(data)
        weights = self.weights.reshape(-1, self.input_dim)
        for start in range(0, len(data), 64):
            yield np.linalg.norm(weights - data[start:start + 64, None, :], axis=-1)

    def transform(self, data):
        positions = self.positions.reshape(-1, 2)
        return np.concatenate([positions[dist.argmin(axis=1)]
                               for dist in self._distance_batches(data)])

    def quantization_error(self, data):
        return float(np.concatenate([dist.min(axis=1) for dist in self._distance_batches(data)]).mean())

    def topographic_error(self, data):
        if self.rows * self.cols == 1:
            return super().topographic_error(data)
        positions = self.positions.reshape(-1, 2)
        errors = []
        for dist in self._distance_batches(data):
            first, second = np.argsort(dist, axis=1, kind="stable")[:, :2].T
            errors.append(np.abs(positions[first] - positions[second]).sum(axis=1) != 1)
        return float(np.concatenate(errors).mean())


def run_case(model_type, data, size):
    def fit():
        return model_type(size, size, data.shape[1], seed=7).fit(data, epochs=8, seed=7)

    times = []
    for _ in range(3):
        start = perf_counter()
        model = fit()
        times.append(perf_counter() - start)
    tracemalloc.start()
    try:
        fit()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return model, median(times), peak


def main():
    synthetic, _ = generate_datasets(300)["separated_clusters"]
    financial = pd.read_csv("data/sp500_X_scaled.csv", index_col="company_id").to_numpy()
    records = []
    for name, data, size in (("synthetic", synthetic, 8), ("sp500", financial, 12),
                             ("sp500", financial, 24)):
        baseline, baseline_seconds, baseline_peak = run_case(SOM, data, size)
        batched, batched_seconds, batched_peak = run_case(BatchedSOM, data, size)
        np.testing.assert_array_equal(batched.weights, baseline.weights)
        np.testing.assert_array_equal(batched.transform(data), baseline.transform(data))
        for actual, expected in zip(batched.history_, baseline.history_):
            np.testing.assert_allclose(list(actual.values()), list(expected.values()), rtol=1e-12)
        records.append({"dataset": name, "samples": len(data), "features": data.shape[1],
                        "nodes": size ** 2, "baseline_seconds": baseline_seconds,
                        "batched_seconds": batched_seconds, "speedup": baseline_seconds / batched_seconds,
                        "baseline_peak_bytes": baseline_peak, "batched_peak_bytes": batched_peak,
                        "qe": batched.history_[-1]["quantization_error"],
                        "te": batched.history_[-1]["topographic_error"]})
        print(name, size, f"speedup {baseline_seconds / batched_seconds:.2f}×", flush=True)
    output = Path("output/performance")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "benchmark.csv", records)


if __name__ == "__main__":
    main()
