"""Tac100: BMU selection (T04), online updates (T06), and training (T07)."""

import numpy as np

from .map import SOMMap
from .neighbourhood import gaussian_neighbourhood


def _positive_integer(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _positive(name, value, maximum=None):
    if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}")


def exponential_decay(start, end, step, total_steps):
    """Interpolate positive endpoints; a one-update run uses the start value."""
    _positive("start", start)
    _positive("end", end)
    _positive_integer("total_steps", total_steps)
    if isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, np.integer)):
        raise TypeError("step must be an integer")
    if not 0 <= step < total_steps:
        raise ValueError("step must be within the training schedule")
    return _decay_value(np.log(start), np.log(end), step, total_steps)


def _decay_value(log_start, log_end, step, total_steps):
    """Evaluate a validated schedule without changing its arithmetic order."""
    progress = step / max(total_steps - 1, 1)
    return float(np.exp((1 - progress) * log_start + progress * log_end))


class SOM(SOMMap):
    """Rectangular, non-wrapping SOM; weights retain shape (rows, cols, features)."""

    def _data(self, data):
        data = np.asarray(data, dtype=float)
        if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] != self.input_dim:
            raise ValueError(f"data must have shape (n_samples, {self.input_dim})")
        if not np.isfinite(data).all():
            raise ValueError("data must contain only finite values")
        return data

    def _sample(self, sample):
        sample = np.asarray(sample, dtype=float)
        if sample.shape != (self.input_dim,) or not np.isfinite(sample).all():
            raise ValueError(f"sample must be a finite vector of length {self.input_dim}")
        return sample

    def distances(self, sample):
        """Euclidean feature-space distance to every node, shape (rows, cols)."""
        return np.linalg.norm(self.weights - self._sample(sample), axis=-1)

    def bmu(self, sample):
        """Return (row, col); exact ties choose the first node in row-major order."""
        flat_index = int(np.argmin(self.distances(sample)))
        return tuple(int(v) for v in np.unravel_index(flat_index, (self.rows, self.cols)))

    def transform(self, data):
        """Return BMU grid coordinates for each observation, shape (n_samples, 2)."""
        return np.asarray([self.bmu(x) for x in self._data(data)], dtype=int)

    def update(self, sample, learning_rate, sigma):
        """Select a winner, update every node simultaneously, and return the winner."""
        sample = self._sample(sample)
        _positive("learning_rate", learning_rate, maximum=1)
        _positive("sigma", sigma)
        winner = self.bmu(sample)
        flat_index = np.ravel_multi_index(winner, (self.rows, self.cols))
        influence = gaussian_neighbourhood(
            flat_index, self.positions.reshape(-1, 2), sigma
        ).reshape(self.rows, self.cols)
        self.weights += learning_rate * influence[..., None] * (sample - self.weights)
        return winner

    def quantization_error(self, data):
        """Mean Euclidean distance to the closest prototype (unsquared)."""
        return float(np.mean([self.distances(x).min() for x in self._data(data)]))

    def topographic_error(self, data):
        """Fraction whose first two BMUs are not four-neighbours; NaN for one node."""
        data = self._data(data)
        if self.rows * self.cols < 2:
            return float("nan")
        errors = []
        positions = self.positions.reshape(-1, 2)
        for sample in data:
            winners = np.argsort(self.distances(sample).ravel(), kind="stable")[:2]
            errors.append(np.abs(positions[winners[0]] - positions[winners[1]]).sum() != 1)
        return float(np.mean(errors))

    def fit(self, data, epochs=40, learning_rate=0.5, final_learning_rate=0.05,
            sigma=None, final_sigma=0.5, seed=6767, shuffle=True):
        """Train in place with one visit per sample per epoch; return self.

        Each call starts a new schedule from the current weights. Use the same
        initialization seed AND fit seed to reproduce a complete experiment.
        History records full-data errors before training and after every epoch.
        """
        data = self._data(data)
        _positive_integer("epochs", epochs)
        sigma = max(self.rows, self.cols) / 2 if sigma is None else sigma
        for name, value in (("learning_rate", learning_rate),
                            ("final_learning_rate", final_learning_rate)):
            _positive(name, value, maximum=1)
        _positive("sigma", sigma)
        _positive("final_sigma", final_sigma)
        if final_learning_rate > learning_rate or final_sigma > sigma:
            raise ValueError("final learning rate and sigma must not exceed their starts")
        rng = np.random.default_rng(seed)
        total_steps = epochs * len(data)
        rate_logs = (np.log(learning_rate), np.log(final_learning_rate))
        radius_logs = (np.log(sigma), np.log(final_sigma))
        self.history_ = [{"epoch": 0, "learning_rate": float(learning_rate),
                          "sigma": float(sigma),
                          "quantization_error": self.quantization_error(data),
                          "topographic_error": self.topographic_error(data)}]
        step = 0
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(data)) if shuffle else np.arange(len(data))
            for index in order:
                alpha = _decay_value(*rate_logs, step, total_steps)
                radius = _decay_value(*radius_logs, step, total_steps)
                self.update(data[index], alpha, radius)
                step += 1
            self.history_.append({"epoch": epoch, "learning_rate": alpha,
                                  "sigma": radius,
                                  "quantization_error": self.quantization_error(data),
                                  "topographic_error": self.topographic_error(data)})
        return self
